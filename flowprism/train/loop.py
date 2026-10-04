"""Training loop.

What happens in one step, all on the device:
  sample a batch of flow ids (class x hour balanced, fixed size)
  -> gather padded packets -> channel augmentation -> optional prefix cut
  -> tokens + context recomputed from exactly those packets -> normalise
  -> compiled model -> SupCon(projection) + CE(logits) -> AdamW -> EMA update

Optimisation choices, each one small and each one defensible:
  * torch.compile.  The SSM layer is a chain of elementwise complex ops over a
    (batch, length, channels, state) tensor -- memory-bound, not FLOP-bound.
    Kernel fusion cuts that traffic: 155 -> 16.5 ms per layer on MPS, and the
    whole step 1.34 s (eager, CPU) -> 0.09 s (compiled, MPS).  Numerically
    identical to eager to ~1e-7 (checked before adopting it).
  * Parameter groups.  S4 practice: the SSM's pole and timescale parameters get
    no weight decay and a lower learning rate -- decaying log(-Re A) toward 0
    decays every time constant toward 1 s, which is not regularisation.
  * OneCycle schedule with warm-up; gradient clipping at 1.0.
  * EMA of weights (Polyak averaging).  The balanced sampler makes every batch a
    small structured subset, so the iterate bounces; the average of the
    trajectory is a better estimate of where it settled.  Evaluation and the
    saved checkpoint both use the EMA weights -- saving the live weights would
    produce a checkpoint that does not reproduce the reported number.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.packed import Featurizer, PackedFlows, fit_normaliser
from ..data.splits import Split
from ..eval.inference import predict
from ..eval.metrics import accuracy, macro_f1
from ..features.extract import CONTEXT_WINDOW
from ..models.encoder import EncoderConfig, FlowEncoder
from . import augment as A
from .losses import alignment_uniformity, class_prototypes, supcon_loss
from .samplers import BalancedBatches, ShuffledBatches


@dataclass
class TrainConfig:
    epochs: int = 12
    steps_per_epoch: int = 800
    lr: float = 3e-3
    lr_ssm: float = 1e-3
    weight_decay: float = 0.01
    temperature: float = 0.1
    ce_weight: float = 1.0
    sampler: str = "balanced"          # "balanced" | "shuffled"
    classes_per_batch: int = 17
    per_class: int = 15
    augment_strength: float = 1.0      # 0 = no channel augmentation
    augs: tuple = A.AUG_NAMES
    prefix_ks: tuple = ()              # e.g. (4, 8, 16): train on streaming prefixes
    prefix_prob: float = 0.5
    ctx_window: int | None = CONTEXT_WINDOW
    ema_decay: float = 0.999           # 0 = off
    compile: bool = True
    # Cap on TorchInductor's fusion size (0 = default).  Needed for one config:
    # with --measured-dt 0 at L=32 the whole discretisation depends only on
    # parameters, Inductor fuses it into one Metal kernel with more buffer
    # arguments than Metal allows (31), and compilation fails.  16 fixes it.
    max_fusion: int = 0
    device: str = "auto"
    seed: int = 0
    eval_flows: int = 20_000
    eval_batch: int = 512
    extra: dict = field(default_factory=dict)


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def param_groups(model, lr, lr_ssm, wd):
    ssm_names = ("log_neg_re", "im", "log_dt_scale")
    ssm, rest = [], []
    for n, p in model.named_parameters():
        (ssm if n.split(".")[-1] in ssm_names else rest).append(p)
    return [{"params": ssm, "lr": lr_ssm, "weight_decay": 0.0},
            {"params": rest, "lr": lr, "weight_decay": wd}]


def load_run(run_dir, device="cpu"):
    """(model, featurizer, checkpoint dict) from a run directory's best.pt."""
    ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = FlowEncoder(EncoderConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, Featurizer(ck["norm"], device), ck


def train(data: PackedFlows, split: Split, cfg: EncoderConfig, tc: TrainConfig, out_dir,
          verbose: bool = True) -> dict:
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    dev = pick_device(tc.device)
    if tc.max_fusion:
        import torch._inductor.config as inductor_config
        inductor_config.max_fusion_size = tc.max_fusion
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    norm = fit_normaliser(data, split.train, tc.ctx_window, seed=tc.seed)
    feat = Featurizer(norm, dev)
    model = FlowEncoder(cfg).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False) if tc.ema_decay > 0 else None
    eval_model = ema if ema is not None else model
    run_model = torch.compile(model) if tc.compile else model
    run_eval = torch.compile(eval_model) if tc.compile else eval_model

    opt = torch.optim.AdamW(param_groups(model, tc.lr, tc.lr_ssm, tc.weight_decay))
    total = tc.epochs * tc.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=max(total, 8),
        pct_start=0.1)

    if tc.sampler == "balanced":
        sampler = BalancedBatches(data.y, data.group, split.train, tc.classes_per_batch,
                                  tc.per_class, seed=tc.seed)
    else:
        sampler = ShuffledBatches(split.train, tc.classes_per_batch * tc.per_class, seed=tc.seed)

    rng = np.random.default_rng(tc.seed + 1)
    va_idx = split.val if split.val.size <= tc.eval_flows else \
        np.sort(rng.choice(split.val, tc.eval_flows, replace=False))
    tr_idx = split.train if split.train.size <= tc.eval_flows else \
        np.sort(rng.choice(split.train, tc.eval_flows, replace=False))
    prefix_k = (torch.tensor(tc.prefix_ks, device=dev) if tc.prefix_ks else None)
    n_cls = len(data.classes)

    if verbose:
        print(f"  device={dev} compile={tc.compile} params={model.n_params():,} "
              f"batch={sampler.batch_size} steps={total:,} "
              f"({total * sampler.batch_size / max(split.train.size, 1):.1f} passes over train)")

    history, best, t0 = [], -1.0, time.time()
    for ep in range(tc.epochs):
        model.train()
        agg = {"loss": 0.0, "sup": 0.0, "ce": 0.0}
        t_ep = time.time()
        for _ in range(tc.steps_per_epoch):
            b = data.fetch(sampler.sample(), dev)
            dt, d, s, ln = b["dt"], b["direction"], b["size"], b["lengths"]
            if tc.augment_strength > 0:
                dt, d, s, ln = A.augment(dt, d, s, ln, tc.augment_strength, tc.augs)
            if prefix_k is not None:
                cut = torch.rand(ln.shape[0], device=dev) < tc.prefix_prob
                k = prefix_k[torch.randint(len(tc.prefix_ks), ln.shape, device=dev)]
                k = torch.where(cut, k, torch.full_like(k, data.max_len))
                dt, d, s, ln = A.prefix(dt, d, s, ln, k)
            x = feat(dt, d, s, ln, b.get("stats"))
            _, proj, logits = run_model(x["tokens"], x["dt"], x["lengths"], x["ctx"],
                                        x["mask"], x["stats"])
            sup = supcon_loss(proj, b["y"], tc.temperature)
            ce = F.cross_entropy(logits, b["y"])
            loss = sup + tc.ce_weight * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    ep_, mp_ = list(ema.parameters()), list(model.parameters())
                    torch._foreach_mul_(ep_, tc.ema_decay)
                    torch._foreach_add_(ep_, mp_, alpha=1.0 - tc.ema_decay)
            agg["loss"] += loss.item(); agg["sup"] += sup.item(); agg["ce"] += ce.item()
        train_s = time.time() - t_ep

        # -- validation with the weights that would be saved ----------------
        pv = predict(run_eval, data, va_idx, feat, dev, tc.eval_batch)
        pt = predict(run_eval, data, tr_idx, feat, dev, tc.eval_batch)
        pred = pv["logits"].argmax(1)
        protos = class_prototypes(torch.from_numpy(pt["z"]), torch.from_numpy(pt["y"]), n_cls)
        proto_pred = (torch.from_numpy(pv["z"]) @ protos.T).argmax(1).numpy()
        align, unif = alignment_uniformity(torch.from_numpy(pv["z"][:4000]),
                                           torch.from_numpy(pv["y"][:4000]))
        n = tc.steps_per_epoch
        row = {"epoch": ep, "loss": agg["loss"] / n, "supcon": agg["sup"] / n, "ce": agg["ce"] / n,
               "val_acc": accuracy(pv["y"], pred), "val_macro_f1": macro_f1(pv["y"], pred),
               "val_proto_acc": accuracy(pv["y"], proto_pred), "align": align,
               "uniformity": unif, "train_s": round(train_s, 1),
               "steps_per_s": round(n / train_s, 2), "elapsed_s": round(time.time() - t0, 1)}
        history.append(row)
        if verbose:
            print(f"  ep{ep:02d} loss={row['loss']:.3f} sup={row['supcon']:.3f} ce={row['ce']:.3f}"
                  f" | val acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f}"
                  f" proto={row['val_proto_acc']:.4f} | {row['steps_per_s']:.1f} it/s"
                  f" [{row['elapsed_s']:.0f}s]", flush=True)
        if row["val_acc"] > best:
            best = row["val_acc"]
            torch.save({"model": eval_model.state_dict(), "cfg": cfg.to_dict(),
                        "train_cfg": asdict(tc), "norm": norm, "classes": data.classes,
                        "protos": protos, "epoch": ep, "val_acc": best,
                        "train_counts": data.class_counts(split.train),
                        "data": data.path}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_acc": best, "history": history, "train_seconds": round(time.time() - t0, 1),
            "n_params": model.n_params()}
