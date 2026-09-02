"""Build the corpus: simulate -> pcap -> flowd -> features -> one npz.

The pcap hop is not decoration.  Everything downstream reads pcap, so routing
generated traffic through the same file format the live capture path uses means
`flowd` is exercised end to end on every build and there is no separate
"synthetic data" code path that could drift from the real one.

Storage is the raw event stream (dt, direction, size) plus the context vector,
not the derived tokens.  Tokens are cheap to recompute and the raw form is
9 bytes a packet, which is what keeps a 2500-flow corpus under 60 MB -- and it
means a change to the token definition does not require regenerating anything.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..features.extract import N_CONTEXT, extract
from ..flowd.fast import assemble_fast
from .apps import APP_BY_NAME, APPS, QOS_OF
from .conditions import Condition, condition_grid
from .engine import simulate
from .pcapio import FiveTuple, write_pcap


@dataclass
class BuildSpec:
    seeds: int = 16
    duration_s: float = 60.0
    max_packets: int = 4096
    apps: tuple[str, ...] = tuple(a.name for a in APPS)
    keep_pcap_samples: int = 24
    out_dir: str = "artifacts/data"


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _one(app_name: str, cond: Condition, seed: int, spec: BuildSpec, tmp: Path,
         keep_path: Path | None):
    app = APP_BY_NAME[app_name]()
    # duration varies per flow so the corpus has realistic length spread rather
    # than 2500 flows that all happen to be exactly 60 seconds long
    rng = np.random.default_rng(seed)
    dur = float(rng.uniform(0.4, 1.0)) * spec.duration_s
    tr = simulate(app, cond, seed, duration_s=dur, max_packets=spec.max_packets)
    if len(tr) < 4:
        return None
    pcap = tmp / f"{app_name}_{cond.name}_{seed}.pcap"
    write_pcap(pcap, tr.t, tr.direction, tr.size,
               FiveTuple(src_port=40000 + (seed * 31 + cond.cid) % 20000))
    recs = assemble_fast(pcap, max_packets=spec.max_packets)
    if keep_path is not None:
        shutil.copy(pcap, keep_path)
    pcap.unlink()
    if not recs:
        return None
    rec = max(recs, key=lambda r: r.n_packets)
    f = extract(rec)
    return {
        "dt": f.dt.astype(np.float32),
        "direction": rec.direction.astype(np.int8),
        "size": rec.size.astype(np.int32),
        "context": f.context.astype(np.float32),
        "mask": f.context_mask.astype(np.float32),
        "app": app_name,
        "qos": QOS_OF[app_name],
        "cid": cond.cid,
        "seed": seed,
        "n_packets": rec.n_packets,
        "duration": rec.duration,
        "true_rtt": cond.rtt_ms, "true_jit": cond.jitter_ms,
        "true_loss": cond.loss_pct, "true_bw": cond.bw_mbps,
        "rtt_lvl": cond.rtt_lvl, "jit_lvl": cond.jitter_lvl,
        "loss_lvl": cond.loss_lvl, "bw_lvl": cond.bw_lvl,
        "drop_frac": tr.n_dropped / max(1, tr.n_offered),
    }


def build(spec: BuildSpec = BuildSpec(), verbose: bool = True) -> Path:
    grid = condition_grid()
    out = Path(spec.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_dir = out / "pcap_sample"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir()

    jobs = [(a, c, s) for a in spec.apps for c in grid for s in range(spec.seeds)]
    keep_every = max(1, len(jobs) // max(1, spec.keep_pcap_samples))

    rows, t0 = [], time.time()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i, (a, c, s) in enumerate(jobs):
            keep = sample_dir / f"{a}_{c.name}_s{s}.pcap" if i % keep_every == 0 else None
            r = _one(a, c, 1000 * s + c.cid, spec, tmp, keep)
            if r is not None:
                rows.append(r)
            if verbose and (i + 1) % 250 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(jobs)} flows  {el:5.1f}s  "
                      f"({(i+1)/el:.0f}/s, eta {(len(jobs)-i-1)/((i+1)/el):.0f}s)")

    # ragged sequences flattened with an offset index -- one array, no padding
    offs = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, r in enumerate(rows):
        offs[i + 1] = offs[i] + r["dt"].size
    packed = {
        "offsets": offs,
        "dt": np.concatenate([r["dt"] for r in rows]),
        "direction": np.concatenate([r["direction"] for r in rows]),
        "size": np.concatenate([r["size"] for r in rows]),
        "context": np.stack([r["context"] for r in rows]),
        "mask": np.stack([r["mask"] for r in rows]),
        "app": np.array([r["app"] for r in rows]),
        "qos": np.array([r["qos"] for r in rows]),
    }
    for k in ("cid", "seed", "n_packets", "rtt_lvl", "jit_lvl", "loss_lvl", "bw_lvl"):
        packed[k] = np.array([r[k] for r in rows], dtype=np.int32)
    for k in ("duration", "true_rtt", "true_jit", "true_loss", "true_bw", "drop_frac"):
        packed[k] = np.array([r[k] for r in rows], dtype=np.float32)

    path = out / "flows.npz"
    np.savez_compressed(path, **packed)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": _git_rev(),
        "spec": spec.__dict__,
        "n_flows": len(rows),
        "n_packets": int(offs[-1]),
        "n_context": N_CONTEXT,
        "conditions": [c.as_dict() for c in grid],
        "apps": sorted({r["app"] for r in rows}),
        "build_seconds": round(time.time() - t0, 1),
        "bytes": path.stat().st_size,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"\n{len(rows)} flows, {offs[-1]:,} packets -> {path} "
              f"({path.stat().st_size/1e6:.1f} MB) in {manifest['build_seconds']}s")
    return path
