"""Training loop."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..models.encoder import EncoderConfig, FlowEncoder
from .data import ConditionBalancedSampler, FlowDataset, RandomBatchSampler, collate
from .losses import supcon_loss_with_queue, alignment_uniformity, class_prototypes, supcon_loss, vrex_penalty


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fit_normaliser(ds: FlowDataset, n: int = 400) -> dict:
    """Statistics from the TRAIN split only, over measured context values only."""
    rng = np.random.default_rng(0)
    ks = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    toks, ctxs, msks = [], [], []
    for k in ks:
        i = int(ds.idx[k])
        dt, d, s = ds.raw(i)
        from .data import tokens_from_raw
        toks.append(tokens_from_raw(dt, d, s))
        ctxs.append(ds.z["context"][i])
        msks.append(ds.z["mask"][i])
    tok = np.concatenate(toks, 0)
    ctx, msk = np.stack(ctxs), np.stack(msks)
    stat_stats = {}
    if getattr(ds, "stats", None) is not None:
        st = np.stack([ds.stats[int(ds.idx[k])] for k in ks])
        stat_stats = {"stat_mean": st.mean(0),
                      "stat_std": st.std(0) + 1e-6}
    cnt = msk.sum(0) + 1e-6
    cm = (ctx * msk).sum(0) / cnt
    cs = np.sqrt((((ctx - cm) ** 2) * msk).sum(0) / cnt) + 1e-6
    return {"tok_mean": tok.mean(0), "tok_std": tok.std(0) + 1e-6,
            "ctx_mean": cm.astype(np.float32), "ctx_std": cs.astype(np.float32),
            **stat_stats}


def param_groups(model, lr: float, lr_ssm: float, wd: float):
    """S4 practice: the pole and timescale parameters get no weight decay and a
    lower learning rate.  They parameterise a dynamical system, and decaying them
    toward zero means decaying every time constant toward infinity."""
    ssm_names = ("log_neg_re", "im", "log_dt_scale")
    ssm, rest = [], []
    for n, p in model.named_parameters():
        (ssm if any(n.endswith(s) for s in ssm_names) else rest).append(p)
    return [{"params": ssm, "lr": lr_ssm, "weight_decay": 0.0},
            {"params": rest, "lr": lr, "weight_decay": wd}]


@torch.no_grad()
def embed_all(model, ds, device, batch=64, max_len=512):
    """max_len is vestigial -- the dataset already truncates. Kept for callers."""
    model.eval()
    dl = DataLoader(ds, batch_size=batch, collate_fn=collate, shuffle=False)
    Z, Y, C, I = [], [], [], []
    for b in dl:
        st = b["stats"].to(device) if b["stats"].shape[-1] > 0 else None
        z = model.encode(b["tokens"].to(device), b["dt"].to(device),
                         b["lengths"].to(device), b["context"].to(device),
                         b["mask"].to(device), st)
        Z.append(z.cpu()); Y.append(b["y"]); C.append(b["cid"]); I.append(b["index"])
    return (torch.cat(Z), torch.cat(Y), torch.cat(C), torch.cat(I))


def proto_accuracy(z, y, protos):
    return (protos[None] * z[:, None]).sum(-1).argmax(1).eq(y).float().mean().item()


def train(npz_path, split, cfg: EncoderConfig, out_dir, epochs=12, batches_per_epoch=120,
          lr=3e-3, lr_ssm=1e-3, wd=0.01, temperature=0.1, ce_weight=0.3, vrex_weight=0.0,
          augment_strength=1.0, enabled_augs=None, max_len=512, device="auto",
          n_apps=6, n_conds=5, seed=0, classes=None, verbose=True, balanced_sampler=True,
          eval_subsample=20000,
          # -- optional components; all default OFF so prior runs reproduce --
          queue_size=0, momentum=0.999, cb_beta=0.0, label_smoothing=0.0,
          aux_weight=0.0, aux_labels=None, grl_max_lambda=0.0, domain_labels=None,
          init_from=None, ema_decay=0.0, uncertainty_weighting=False,
          teacher=None, distill_weight=0.0, distill_T=4.0, moe_aux_weight=0.01):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = pick_device(device)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    base = FlowDataset(npz_path, split.train, max_len=max_len, classes=classes)
    norm = fit_normaliser(base)
    tr = FlowDataset(npz_path, split.train, max_len=max_len, augment_strength=augment_strength,
                     enabled_augs=enabled_augs, normaliser=norm, seed=seed, classes=classes)

    # Per-epoch prototypes and validation are computed on a fixed random subset.
    # On a 4k-flow simulated corpus embedding the whole training split each epoch
    # was free; at 362k flows it costs more than the training step itself. The
    # subset is drawn ONCE so the per-epoch numbers stay comparable across
    # epochs, and class prototypes are averages -- 20k flows estimates them to
    # far better precision than the training noise they are compared against.
    _rng = np.random.default_rng(seed)
    _tr_idx = split.train
    if eval_subsample and _tr_idx.size > eval_subsample:
        _tr_idx = _rng.choice(_tr_idx, eval_subsample, replace=False)
    _va_idx = split.val
    if eval_subsample and _va_idx.size > eval_subsample:
        _va_idx = _rng.choice(_va_idx, eval_subsample, replace=False)
    tr_clean = FlowDataset(npz_path, _tr_idx, max_len=max_len, normaliser=norm,
                           classes=classes)
    va = FlowDataset(npz_path, _va_idx, max_len=max_len, normaliser=norm, classes=classes)

    model = FlowEncoder(cfg).to(dev)

    # Transfer the self-supervised trunk (scripts/pretrain_mpm.py). Loaded
    # non-strictly and reported, because a silent no-op here would look exactly
    # like "pretraining didn't help" -- the most expensive kind of silent bug.
    if init_from:
        ck = torch.load(init_from, map_location=dev, weights_only=False)
        got = model.load_state_dict(ck["trunk"], strict=False)
        loaded = len(ck["trunk"]) - len(got.unexpected_keys)
        if loaded == 0:
            raise RuntimeError(f"init_from={init_from} matched no parameters")
        if verbose:
            print(f"  initialised {loaded}/{len(ck['trunk'])} trunk tensors "
                  f"from {init_from}")

    extra_params = []
    uw = None
    if uncertainty_weighting:
        from ..models.heads import UncertaintyWeighting
        n_tasks = 2 + (1 if aux_weight > 0 else 0) + (1 if grl_max_lambda > 0 else 0)
        uw = UncertaintyWeighting(n_tasks).to(dev)
        extra_params = list(uw.parameters())
        if verbose:
            print(f"  learned loss weighting over {n_tasks} tasks")

    opt = torch.optim.AdamW(param_groups(model, lr, lr_ssm, wd)
                            + ([{"params": extra_params, "lr": lr, "weight_decay": 0.0}]
                               if extra_params else []))

    # Polyak/EMA weights. Standard, nearly free, and it matters here because the
    # condition-balanced sampler makes each batch a small, structured subset --
    # so the iterate bounces. Averaging the trajectory is a better estimate of
    # where it settled than whichever point the last step landed on.
    ema = None
    if ema_decay > 0:
        import copy
        ema = copy.deepcopy(model).to(dev)
        for q in ema.parameters():
            q.requires_grad_(False)

    if teacher is not None:
        teacher = teacher.to(dev).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    # OneCycleLR divides by (warmup_end - warmup_start); with very few total
    # steps that span rounds to zero and raises ZeroDivisionError. Guarding here
    # rather than forbidding small runs, because tiny configs are exactly what
    # smoke tests and the ablation harness use to check wiring.
    # max_lr must have one entry per param group, and optional components add
    # groups (uncertainty weighting adds its log-variance parameters). Derive it
    # from the optimiser rather than hard-coding two entries.
    max_lrs = [g.get("lr", lr) for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lrs,
        total_steps=max(epochs * batches_per_epoch, 8), pct_start=0.25)

    if balanced_sampler:
        # the causal assumption: positives differ only in condition, negatives
        # only in application (flowprism.train.data.ConditionBalancedSampler)
        sampler = ConditionBalancedSampler(tr, n_apps=n_apps, n_conds=n_conds,
                                           n_batches=batches_per_epoch, seed=seed)
    else:
        # ablation: batches drawn uniformly at random, ignoring condition.  Any
        # invariance that survives this is coming from the architecture (FiLM),
        # not from how pairs were chosen -- which is exactly what this control
        # isolates.
        sampler = RandomBatchSampler(tr, batch_size=n_apps * n_conds,
                                     n_batches=batches_per_epoch, seed=seed)
    # ---- optional machinery ------------------------------------------------
    queue = mom_model = None
    if queue_size > 0:
        from .losses import supcon_loss_with_queue, MomentumQueue
        queue = MomentumQueue(cfg.d_proj, queue_size, device=dev)
        import copy
        mom_model = copy.deepcopy(model).to(dev)
        for q in mom_model.parameters():
            q.requires_grad_(False)

    cls_w = None
    if cb_beta > 0:
        from .losses import supcon_loss_with_queue, class_balanced_weights
        counts = np.bincount(np.asarray([tr.label(int(i)) for i in tr.idx]),
                             minlength=cfg.n_classes)
        cls_w = class_balanced_weights(counts, beta=cb_beta, device=dev)
        if verbose:
            print(f"  class-balanced CE: beta={cb_beta}, weight range "
                  f"[{cls_w.min():.3f}, {cls_w.max():.3f}]")

    aux_t = (torch.as_tensor(aux_labels, dtype=torch.long, device=dev)
             if aux_labels is not None else None)
    dom_t = (torch.as_tensor(domain_labels, dtype=torch.long, device=dev)
             if domain_labels is not None else None)

    total_steps = max(epochs * batches_per_epoch, 1)
    step = 0
    history, best, t0 = [], -1.0, time.time()
    for ep in range(epochs):
        model.train()
        dl = DataLoader(tr, batch_sampler=sampler, collate_fn=collate)
        agg = {"loss": 0.0, "sup": 0.0, "ce": 0.0, "vrex": 0.0,
               "aux": 0.0, "dom": 0.0, "n": 0}
        for b in dl:
            tok, dt = b["tokens"].to(dev), b["dt"].to(dev)
            ln, ctx = b["lengths"].to(dev), b["context"].to(dev)
            msk, y, cid = b["mask"].to(dev), b["y"].to(dev), b["cid"].to(dev)
            st = b["stats"].to(dev) if b["stats"].shape[-1] > 0 else None
            _z, p, logits = model(tok, dt, ln, ctx, msk, st, y)

            # GRL strength ramps 0 -> grl_max_lambda (Ganin's schedule). Starting
            # at full strength makes the encoder fight a discriminator that has
            # not learned anything yet, which just injects noise into early
            # training; the ramp lets the discriminator become worth defeating.
            step += 1
            if grl_max_lambda > 0:
                prog = step / total_steps
                model.cfg.grl_lambda = float(
                    grl_max_lambda * (2.0 / (1.0 + math.exp(-10.0 * prog)) - 1.0))

            if cfg.head_type == "arcface":
                # Margin ramps in: at initialisation nearly every angle is wrong,
                # and a full margin then produces enormous, unstable gradients.
                model.classifier.set_margin_progress(step / total_steps)

            sup = (supcon_loss_with_queue(p, y, queue, temperature)
                   if queue is not None else supcon_loss(p, y, temperature))
            ce_all = F.cross_entropy(logits, y, reduction="none",
                                     weight=cls_w, label_smoothing=label_smoothing)
            loss = sup + ce_weight * ce_all.mean()

            extras = getattr(model, "_extras", {}) or {}
            aux_l = torch.zeros((), device=dev)
            if aux_t is not None and "aux" in extras:
                aux_l = F.cross_entropy(extras["aux"], aux_t[b["index"].to(dev)])
                loss = loss + aux_weight * aux_l
            dom_l = torch.zeros((), device=dev)
            if dom_t is not None and "domain" in extras:
                # The discriminator minimises this; the reversed gradient means
                # the ENCODER maximises it. A domain loss that stays near
                # log(n_domains) is the success signal: the discriminator cannot
                # do better than guessing.
                dom_l = F.cross_entropy(extras["domain"], dom_t[b["index"].to(dev)])
                loss = loss + dom_l
            vr = torch.zeros((), device=dev)
            if vrex_weight > 0:
                envs = [ce_all[cid == c] for c in cid.unique()]
                vr = vrex_penalty([e for e in envs if e.numel() > 0])
                loss = loss + vrex_weight * vr

            if "moe_aux" in extras:
                # Without this the router collapses onto one expert; MoE then
                # silently degrades into a dense layer that costs more.
                loss = loss + moe_aux_weight * extras["moe_aux"]

            if teacher is not None and distill_weight > 0:
                from ..models.heads import distillation_loss
                with torch.no_grad():
                    _, _, t_logits = teacher(tok, dt, ln, ctx, msk, st, y)
                loss = loss + distill_weight * distillation_loss(logits, t_logits, distill_T)

            if uw is not None:
                # Replace the hand-set combination with the learned one. The
                # terms are re-listed rather than reusing `loss` so the learned
                # weights apply to the individual objectives, not to a sum.
                terms = [sup, ce_all.mean()]
                if aux_t is not None and "aux" in extras:
                    terms.append(aux_l)
                if dom_t is not None and "domain" in extras:
                    terms.append(dom_l)
                loss = uw(terms)
                if "moe_aux" in extras:
                    loss = loss + moe_aux_weight * extras["moe_aux"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg["loss"] += float(loss); agg["sup"] += float(sup)
            agg["ce"] += float(ce_all.mean()); agg["vrex"] += float(vr)
            agg["aux"] += float(aux_l); agg["dom"] += float(dom_l); agg["n"] += 1

            if ema is not None:
                with torch.no_grad():
                    for pm, pe in zip(model.parameters(), ema.parameters()):
                        pe.mul_(ema_decay).add_(pm.detach(), alpha=1.0 - ema_decay)
                    for bm, be in zip(model.buffers(), ema.buffers()):
                        be.copy_(bm)

            if queue is not None:
                with torch.no_grad():
                    for pm, pq in zip(model.parameters(), mom_model.parameters()):
                        pq.mul_(momentum).add_(pm.detach(), alpha=1.0 - momentum)
                    _, pm_proj, _ = mom_model(tok, dt, ln, ctx, msk, st)
                    queue.push(pm_proj, y)

        eval_model = ema if ema is not None else model
        zt, yt, _, _ = embed_all(eval_model, tr_clean, dev)
        zv, yv, _, _ = embed_all(eval_model, va, dev)
        protos = class_prototypes(zt, yt, cfg.n_classes)
        acc = proto_accuracy(zv, yv, protos)
        align, unif = alignment_uniformity(zv, yv)
        n = max(agg["n"], 1)
        row = {"epoch": ep, "loss": agg["loss"] / n, "supcon": agg["sup"] / n,
               "ce": agg["ce"] / n, "vrex": agg["vrex"] / n,
               "aux": agg["aux"] / n, "domain": agg["dom"] / n,
               "val_proto_acc": acc, "align": align, "uniformity": unif,
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if verbose:
            print(f"  ep{ep:02d} loss={row['loss']:.3f} sup={row['supcon']:.3f} "
                  f"ce={row['ce']:.3f} | val kNN-proto acc={acc:.3f} "
                  f"align={align:.3f} unif={unif:.3f} [{row['seconds']:.0f}s]")
        if uw is not None:
            row["task_weights"] = uw.weights()
        if acc > best:
            best = acc
            # Save the weights that were ACTUALLY evaluated. With EMA on, `acc`
            # came from the averaged weights, so saving the live ones would
            # produce a checkpoint that does not reproduce the reported number.
            torch.save({"model": eval_model.state_dict(), "cfg": cfg.to_dict(),
                        "normaliser": norm, "classes": tr.classes,
                        "protos": protos.cpu(), "epoch": ep, "val_acc": acc,
                        "ema": ema is not None},
                       out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    if uw is not None and verbose:
        print(f"  learned task weights (higher = more trusted): "
              f"{[round(w, 3) for w in uw.weights()]}")
    return (ema if ema is not None else model), norm, history, best
