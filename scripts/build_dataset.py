import argparse
from flowprism.sim.dataset import BuildSpec, build

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=16)
ap.add_argument("--duration", type=float, default=60.0)
ap.add_argument("--max-packets", type=int, default=4096)
ap.add_argument("--out", default="artifacts/data")
a = ap.parse_args()
build(BuildSpec(seeds=a.seeds, duration_s=a.duration,
                max_packets=a.max_packets, out_dir=a.out))
