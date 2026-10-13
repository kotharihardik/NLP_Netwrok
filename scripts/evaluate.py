"""Everything reported about a trained model, from one checkpoint.

    python scripts/evaluate.py --run artifacts/runs/cesnet/main --all
    python scripts/evaluate.py --run artifacts/runs/mirage/main --all

Sections (each also available as its own flag):
  core          accuracy + bootstrap CI, macro-F1, per-class, prior-correction
                sweep, prototype and k-NN on the embedding, geometry KPIs
  calibration   ECE before/after temperature scaling
  conformal     LAC / APS / class-conditional sets at 90% target coverage,
                plus the QoS promotion rule (CESNET categories)
  probe         what a linear probe can still recover from frozen embeddings:
                capture hour, device (MIRAGE), destination ASN (CESNET), and
                the class itself as a positive control
  counterfactual  accuracy after destroying timing / sizes / order / direction
  robustness    accuracy vs jitter, burst loss, bottleneck rate, delay
  prefix        accuracy vs number of packets seen (early decision)
  deploy        params, state bytes vs KV cache, CPU latency, INT8 size/latency
  openset       (runs trained with --hold-out) unknown detection + few-shot
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import build_split  # noqa: E402

from flowprism.data.packed import PackedFlows  # noqa: E402
from flowprism.data.splits import hold_out_classes  # noqa: E402
from flowprism.eval import calibration as cal  # noqa: E402
from flowprism.eval import conformal as cp  # noqa: E402
from flowprism.eval import openset as osr  # noqa: E402
from flowprism.eval.fewshot import enrollment_curve  # noqa: E402
from flowprism.eval.inference import predict  # noqa: E402
from flowprism.eval.metrics import (accuracy, best_tau, knn_predict, log_prior, macro_f1,  # noqa: E402
                                    per_class, prior_correction, softmax, tau_sweep)
from flowprism.eval.probe import probe_accuracy  # noqa: E402
from flowprism.eval.robustness import COUNTERFACTUALS, PERTURBATIONS, counterfactual, perturbation, prefix  # noqa: E402
from flowprism.eval.significance import bootstrap_ci  # noqa: E402
from flowprism.serve.quantize import latency_ms, quantize_int8, state_dict_bytes  # noqa: E402
from flowprism.train.loop import load_run, pick_device  # noqa: E402
from flowprism.train.losses import alignment_uniformity, class_prototypes  # noqa: E402

# Latency-sensitive CESNET categories -- what a QoS scheduler exists to protect.
INTERACTIVE = {"Videoconferencing", "Games", "Instant messaging"}


def head_metrics(logits, y, n_classes):
    pred = logits.argmax(1)
    return {"acc": bootstrap_ci(y, pred), "macro_f1": bootstrap_ci(y, pred, "macro_f1", n_boot=300)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--all", action="store_true")
    for f in ("calibration", "conformal", "probe", "counterfactual", "robustness", "prefix",
              "deploy", "openset"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--bank", type=int, default=50_000, help="train embeddings for k-NN/prototypes")
    ap.add_argument("--sub", type=int, default=40_000, help="test flows for the costlier sections")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    on = lambda k: a.all or getattr(a, k)

    run = Path(a.run)
    summ = json.loads((run / "summary.json").read_text())
    args = summ["args"]
    dev = pick_device(a.device)
    model_eager, feat, ck = load_run(run, dev)
    if ck.get("train_cfg", {}).get("max_fusion"):
        import torch._inductor.config as inductor_config
        inductor_config.max_fusion_size = ck["train_cfg"]["max_fusion"]
    model = model_eager if (a.no_compile or not args.get("compile", 1)) else torch.compile(model_eager)
    data = PackedFlows(args["data"], max_len=args["max_len"], label_field=args["label_field"],
                       use_stats=bool(args["stats"]))
    split = build_split(data, args["split"], args["gap_min"], args.get("split_seed", args["seed"]))
    held = [data.classes.index(c) for c in summ.get("held_out", [])]
    if held:
        split = hold_out_classes(split, data.y, held)
    C = len(data.classes)
    known = np.array([c for c in range(C) if c not in held])
    rng = np.random.default_rng(0)
    rep = {"run": str(run), "split": split.summary(), "classes": data.classes}
    print(f"[{run}] {split.summary()}")

    # ---------------------------------------------------------------- core
    pv = predict(model, data, split.val, feat, dev)
    pt = predict(model, data, split.test, feat, dev)
    bank_idx = np.sort(rng.choice(split.train, min(a.bank, split.train.size), replace=False))
    pb = predict(model, data, bank_idx, feat, dev)
    y, yv = pt["y"], pv["y"]
    rep["head"] = head_metrics(pt["logits"], y, C)
    rep["per_class"] = per_class(y, pt["logits"].argmax(1), data.classes)
    lp = log_prior(ck["train_counts"])
    sweep_v = tau_sweep(pv["logits"], yv, lp)
    t_acc, t_f1 = best_tau(sweep_v, "acc"), best_tau(sweep_v, "macro_f1")
    rep["prior_correction"] = {
        "val_sweep": sweep_v, "tau_for_acc": t_acc, "tau_for_macro_f1": t_f1,
        "test": {f"tau={t:g}": {"acc": accuracy(y, prior_correction(pt["logits"], lp, t).argmax(1)),
                                "macro_f1": macro_f1(y, prior_correction(pt["logits"], lp, t).argmax(1))}
                 for t in sorted({0.0, t_acc, t_f1, 1.0})}}
    protos = class_prototypes(torch.from_numpy(pb["z"]), torch.from_numpy(pb["y"]), C).numpy()
    proto_pred = (pt["z"] @ protos.T).argmax(1)
    knn_pred = knn_predict(pb["z"], pb["y"], pt["z"], k=10, n_classes=C)
    rep["embedding"] = {"prototype_acc": accuracy(y, proto_pred), "prototype_macro_f1": macro_f1(y, proto_pred),
                        "knn10_acc": accuracy(y, knn_pred), "knn10_macro_f1": macro_f1(y, knn_pred)}
    # every "first N" below is over a RANDOM permutation: corpus order is capture
    # order, so a prefix of the test set is one time period with a skewed class mix
    r20 = rng.permutation(y.size)[:20000]
    zs, ys = pt["z"][r20], y[r20]
    intra = np.mean([float((zs[ys == c] @ protos[c]).mean()) for c in np.unique(ys)])
    pm = protos[np.unique(ys)]
    inter = float((pm @ pm.T)[~np.eye(len(pm), dtype=bool)].mean())
    al, un = alignment_uniformity(torch.from_numpy(zs[:5000]), torch.from_numpy(ys[:5000]))
    rep["geometry"] = {"intra_class_cos": float(intra), "inter_class_cos": inter,
                       "alignment": al, "uniformity": un}
    h = rep["head"]
    print(f"  head acc {h['acc']['value']:.4f} [{h['acc']['lo']:.4f},{h['acc']['hi']:.4f}]"
          f"  macro-F1 {h['macro_f1']['value']:.4f} | proto {rep['embedding']['prototype_acc']:.4f}"
          f"  kNN {rep['embedding']['knn10_acc']:.4f}")
    print(f"  prior correction: tau*acc={t_acc:g} tau*F1={t_f1:g} -> "
          + ", ".join(f"{k}: acc {v['acc']:.4f} F1 {v['macro_f1']:.4f}"
                      for k, v in rep["prior_correction"]["test"].items()))

    sub = np.sort(rng.choice(np.arange(split.test.size), min(a.sub, split.test.size), replace=False))
    sub_idx = split.test[sub]

    # --------------------------------------------------------- calibration
    T = cal.fit_temperature(pv["logits"], yv)
    probs_v, probs_t = softmax(pv["logits"], T), softmax(pt["logits"], T)
    if on("calibration"):
        rep["calibration"] = {"temperature": T, "ece_raw": cal.ece(softmax(pt["logits"]), y),
                              "ece_scaled": cal.ece(probs_t, y),
                              "reliability": cal.reliability(probs_t, y)}
        print(f"  calibration: T={T:.3f} ECE {rep['calibration']['ece_raw']:.4f} -> "
              f"{rep['calibration']['ece_scaled']:.4f}")

    # ----------------------------------------------------------- conformal
    if on("conformal"):
        pvk, yvk = probs_v, yv
        conf = {}
        for alpha in (0.1, 0.05):
            q_lac, q_aps = cp.lac_calibrate(pvk, yvk, alpha), cp.aps_calibrate(pvk, yvk, alpha)
            q_mon = cp.mondrian_calibrate(pvk, yvk, alpha)
            conf[f"alpha={alpha}"] = {
                "lac": cp.evaluate_sets(cp.lac_sets(probs_t, q_lac), y, data.classes),
                "aps": cp.evaluate_sets(cp.aps_sets(probs_t, q_aps), y, data.classes),
                "classwise": cp.evaluate_sets(cp.mondrian_sets(probs_t, q_mon), y, data.classes)}
        rep["conformal"] = conf
        c = conf["alpha=0.1"]
        print("  conformal @90%: " + ", ".join(
            f"{k} cov {v['coverage']:.3f} size {v['mean_size']:.2f} worst-class {v['worst_class_coverage']:.3f}"
            for k, v in c.items()))
        prio = np.array([name in INTERACTIVE for name in data.classes])
        if prio.any():
            q = cp.lac_calibrate(pvk, yvk, 0.1)
            rep["qos_rule"] = {"conformal_lac_90": cp.qos_rule(cp.lac_sets(probs_t, q), y, prio),
                               "argmax": cp.argmax_qos_rule(probs_t, y, prio),
                               "argmax_p>=0.9": cp.argmax_qos_rule(probs_t, y, prio, 0.9)}
            print("  QoS promotion: " + ", ".join(
                f"{k} prec {v['precision']:.3f} rec {v['recall']:.3f} wrong/1000 {v['wrongly_promoted_per_1000']:.1f}"
                for k, v in rep["qos_rule"].items()))

    # --------------------------------------------------------------- probe
    if on("probe"):
        m = data.meta
        probe = {}
        if "device" in m and np.unique(m["device"]).size > 1:
            # val (training device, unseen flows) + test (other device): both never trained on
            vi = rng.choice(np.arange(split.val.size), min(10_000, split.val.size), replace=False)
            ti = rng.choice(np.arange(split.test.size), min(10_000, split.test.size), replace=False)
            Z = np.r_[pv["z"][vi], pt["z"][ti]]
            idx = np.r_[split.val[vi], split.test[ti]]
            probe["device"] = probe_accuracy(Z, m["device"][idx])
            probe["hour"] = probe_accuracy(Z, m["hour"][idx])
            probe["class_control"] = probe_accuracy(Z, data.y[idx])
        else:
            Z, idx = pt["z"][r20], split.test[r20]
            probe["hour"] = probe_accuracy(Z, m["hour"][idx])
            if "asn" in m:
                # destination network: NOT a nuisance here (AS15169 *is* Google), so a
                # high score is expected -- reported to show the probe can find real signal
                asn = m["asn"][idx]
                vals, cnt = np.unique(asn, return_counts=True)
                top = vals[np.argsort(-cnt)[:20]]
                probe["asn_top20"] = probe_accuracy(Z, np.where(np.isin(asn, top), asn, -1))
            probe["class_control"] = probe_accuracy(Z, data.y[idx])
        rep["probe"] = probe
        print("  probe: " + ", ".join(f"{k} {v['accuracy']:.3f} (base {v['chance']:.3f}, "
                                      f"{v['above_chance']:+.3f})" for k, v in probe.items()))

    # ------------------------------------------------------ counterfactual
    y_sub = data.y[sub_idx]
    base_sub = accuracy(y_sub, pt["logits"][sub].argmax(1))
    if on("counterfactual"):
        cf = {"none": base_sub}
        for kind in COUNTERFACTUALS:
            torch.manual_seed(0)
            p = predict(model, data, sub_idx, feat, dev, transform=counterfactual(kind),
                        with_embeddings=False)
            cf[kind] = accuracy(y_sub, p["logits"].argmax(1))
        rep["counterfactual"] = cf
        print("  counterfactual: " + ", ".join(f"{k} {v:.3f}" for k, v in cf.items()))

    # ---------------------------------------------------------- robustness
    if on("robustness"):
        rob = {}
        for kind, levels in PERTURBATIONS.items():
            rob[kind] = {}
            for lv in levels:
                torch.manual_seed(0)
                p = predict(model, data, sub_idx, feat, dev, transform=perturbation(kind, lv),
                            with_embeddings=False)
                rob[kind][str(lv)] = accuracy(y_sub, p["logits"].argmax(1))
        rep["robustness"] = rob
        for kind, row in rob.items():
            print(f"  robustness {kind:7s}: " + " ".join(f"{k}:{v:.3f}" for k, v in row.items()))

    # -------------------------------------------------------------- prefix
    if on("prefix"):
        pre = {}
        for k in (2, 4, 8, 16, data.max_len):
            p = predict(model, data, sub_idx, feat, dev, transform=prefix(k), with_embeddings=False)
            pre[str(k)] = accuracy(y_sub, p["logits"].argmax(1))
        rep["prefix"] = pre
        print("  accuracy vs packets seen: " + " ".join(f"{k}:{v:.3f}" for k, v in pre.items()))

    # -------------------------------------------------------------- deploy
    if on("deploy"):
        cpu_model, cpu_feat, _ = load_run(run, "cpu")
        b = data.fetch(split.test[:1], "cpu")
        x = cpu_feat(b["dt"], b["direction"], b["size"], b["lengths"], b.get("stats"))
        inp = (x["tokens"], x["dt"], x["lengths"], x["ctx"], x["mask"], x["stats"])
        q = quantize_int8(cpu_model)
        agree_idx = np.sort(rng.choice(sub_idx, min(5000, sub_idx.size), replace=False))
        pf = predict(cpu_model, data, agree_idx, cpu_feat, "cpu", with_embeddings=False)
        pq = predict(q, data, agree_idx, cpu_feat, "cpu", with_embeddings=False)
        cfgm = cpu_model.cfg
        rep["deploy"] = {
            "params": cpu_model.n_params(),
            "fp32_bytes": state_dict_bytes(cpu_model), "int8_bytes": state_dict_bytes(q),
            "cpu_latency_ms_batch1_fp32": latency_ms(cpu_model, inp),
            "cpu_latency_ms_batch1_int8": latency_ms(q, inp),
            "int8_argmax_agreement": float((pf["logits"].argmax(1) == pq["logits"].argmax(1)).mean()),
            "int8_acc": accuracy(data.y[agree_idx], pq["logits"].argmax(1)),
            "fp32_acc": accuracy(data.y[agree_idx], pf["logits"].argmax(1)),
            "state_bytes_per_flow": cpu_model.state_bytes() if cfgm.mixer == "ssm" else None,
            "kv_cache_bytes_at": {L: cpu_model.kv_cache_bytes(L) for L in (32, 512, 4096)},
        }
        d = rep["deploy"]
        print(f"  deploy: {d['params']:,} params, {d['fp32_bytes']/1e6:.2f} MB -> int8 "
              f"{d['int8_bytes']/1e6:.2f} MB, latency {d['cpu_latency_ms_batch1_fp32']:.2f} -> "
              f"{d['cpu_latency_ms_batch1_int8']:.2f} ms, agreement {d['int8_argmax_agreement']:.4f}")

    # ------------------------------------------------------------- openset
    if on("openset") and split.novel.size:
        pn = predict(model, data, split.novel, feat, dev)
        kl, nl = pt["logits"][:, known], pn["logits"][:, known]
        kp = protos[known]
        scores = {"msp": (osr.score_msp(kl, T), osr.score_msp(nl, T)),
                  "energy": (osr.score_energy(kl, T), osr.score_energy(nl, T)),
                  "max_cos": (osr.score_max_cos(pt["z"], kp), osr.score_max_cos(pn["z"], kp)),
                  "knn": (osr.score_knn(pt["z"][r20], pb["z"]), osr.score_knn(pn["z"], pb["z"]))}
        rep["openset"] = {k: osr.openset_report(*v) for k, v in scores.items()}
        remap = {c: i for i, c in enumerate(known)}
        yk = np.array([remap[c] for c in y])
        rep["fewshot"] = {data.classes[c]: enrollment_curve(pn["z"][pn["y"] == c], pt["z"][r20],
                                                            yk[r20], kp, ks=(1, 5, 10, 20, 50))
                          for c in held}
        print("  open-set AUROC: " + ", ".join(f"{k} {v['auroc']:.3f}" for k, v in rep["openset"].items()))
        for c, curve in rep["fewshot"].items():
            print(f"  few-shot {c}: " + " ".join(f"k={k}: novel {v['novel_acc']:.3f}/known {v['known_acc']:.3f}"
                                                  for k, v in curve.items()))

    # merge: running one section must not erase the others already computed
    path = run / "evaluation.json"
    if path.exists():
        rep = {**json.loads(path.read_text()), **rep}
    path.write_text(json.dumps(rep, indent=2, default=float))
    print(f"  wrote {run / 'evaluation.json'}")


if __name__ == "__main__":
    main()
