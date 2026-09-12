"""Differential test harness: reference vs vectorised assembler on one capture."""
import sys, time
import numpy as np
from flowprism.sim.apps import APPS
from flowprism.sim.conditions import condition_grid
from flowprism.sim.engine import simulate
from flowprism.sim.pcapio import FiveTuple, write_pcap_multi
from flowprism.flowd.reference import assemble_reference
from flowprism.flowd.fast import assemble_fast

FIELDS = ["a_ip","a_port","b_ip","b_port","proto","t0","n_pkt","n_bytes","n_up","n_down",
          "b_up","b_down","dur","trunc","reason","dt","dir","size"]

def build(path, n_apps=8, seed=0, duration=45.0, max_packets=1500):
    g, rng, flows = condition_grid(), np.random.default_rng(seed), []
    for i, A in enumerate(APPS[:n_apps]):
        tr = simulate(A(), g[i % 16], seed=seed * 100 + i, duration_s=duration,
                      max_packets=max_packets)
        flows.append((tr.t, tr.direction, tr.size,
                      FiveTuple(src_port=51000 + i), float(rng.uniform(0, 20))))
    return write_pcap_multi(path, flows), sum(len(f[0]) for f in flows)

def main():
    path = "/tmp/fp_difftest.pcap"
    nbytes, npkt = build(path, seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    t0 = time.perf_counter(); ref = assemble_reference(path); t_ref = time.perf_counter() - t0
    t0 = time.perf_counter(); fst = assemble_fast(path);      t_fast = time.perf_counter() - t0
    ref.sort(key=lambda r: (r.t0, r.a_ip, r.a_port))
    print(f"capture: {npkt} packets, {nbytes/1024:.0f} KB")
    print(f"reference : {len(ref):3d} flows  {t_ref*1e3:7.1f} ms  {npkt/t_ref/1e3:8.1f}k pkt/s")
    print(f"vectorised: {len(fst):3d} flows  {t_fast*1e3:7.1f} ms  {npkt/t_fast/1e3:8.1f}k pkt/s"
          f"   speedup {t_ref/t_fast:.1f}x")
    if len(ref) != len(fst):
        print(f"MISMATCH: flow counts differ"); return 1
    bad = 0
    for a, b in zip(ref, fst):
        if a.signature() != b.signature():
            bad += 1
            if bad == 1:
                for fa, fb, nm in zip(a.signature(), b.signature(), FIELDS):
                    if fa != fb:
                        print(f"  DIFF {nm}: {str(fa)[:70]}  vs  {str(fb)[:70]}")
    print(f"records identical: {bad == 0}  ({len(ref)-bad}/{len(ref)})")
    return 1 if bad else 0

if __name__ == "__main__":
    raise SystemExit(main())
