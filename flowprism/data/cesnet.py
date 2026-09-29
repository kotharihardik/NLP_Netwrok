"""Loader for CESNET-QUIC22 -- real ISP backbone QUIC traffic.

Source: CESNET-QUIC22 (Luxemburk et al., 2023), one month of QUIC flows from
the CESNET2 backbone (500 institutions, ~0.5M users).  This project uses two
day files, 31 Oct and 1 Nov 2022: 7.13M flows, sampled to 1.62M.

What the real data gives that a simulator cannot:
  - genuinely confusable classes (ten Google services on the same CDN),
  - a real long tail (26.6% "Other services" down to 0.2% Videoconferencing),
  - real temporal drift across 48 hours,
  - label noise -- labels come from SNI, the plaintext server name.

The SNI caveat, stated rather than hidden: training to predict an SNI-derived
label from packet timing and then calling it a DPI replacement is partly
circular, because the ground truth *is* the DPI signal.  That is why MIRAGE
(labels from the phone's socket table) is the second corpus -- see
docs/adr/0001.

Format notes, verified against the data rather than assumed:
  - `PPI` = [[inter-packet times ms], [directions +-1], [payload sizes]],
    up to 30 packets, not zero-padded;
  - gaps are integer milliseconds, so ~47% of them are exactly 0 -- the
    exporter's clock resolution, not back-to-back packets;
  - CESNET direction +1 = client->server; this project uses +1 = server->client,
    so the sign is flipped on load;
  - a few gaps are negative (-1 ms): an exporter artefact, clamped to 0.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass

import numpy as np

from ..features.extract import extract
from .record import FlowRecord


def iter_csv_rows(path: str, max_rows: int | None = None):
    """Rows of a day file, plain `.csv` or `.csv.gz` (read without extracting)."""
    import gzip
    p = str(path)
    opener = (lambda: open(p, "rt", encoding="utf-8", errors="replace")) if p.endswith(".csv") \
        else (lambda: gzip.open(p, "rt", encoding="utf-8", errors="replace"))
    with opener() as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if max_rows is not None and i >= max_rows:
                break
            yield row


def row_to_record(row: dict) -> FlowRecord | None:
    """One CSV row -> FlowRecord.  Addresses and ports are read by nobody:
    the record type has no field for them (see data/record.py)."""
    try:
        ppi = ast.literal_eval(row["PPI"])
    except Exception:
        return None
    if not ppi or len(ppi) != 3 or not ppi[0]:
        return None
    ipt_ms, direction, size = ppi
    n = min(len(ipt_ms), len(direction), len(size))
    if n < 2:
        return None

    # negative gaps (-1 ms) are an exporter artefact: clamp, or log1p(dt) is -inf
    dt = np.maximum(np.asarray(ipt_ms[:n], dtype=np.float32), 0.0) / 1000.0
    # CESNET: +1 = client->server.  This project: +1 = server->client (down).
    d = -np.asarray(direction[:n], dtype=np.int8)
    sz = np.asarray(size[:n], dtype=np.int32)

    try:
        dur = float(row.get("DURATION") or 0.0)
    except Exception:
        dur = float(dt.sum())
    return FlowRecord(
        dt=dt, direction=d, size=sz,
        n_packets=int(row.get("PACKETS") or 0) + int(row.get("PACKETS_REV") or 0),
        n_bytes=int(row.get("BYTES") or 0) + int(row.get("BYTES_REV") or 0),
        n_up=int(row.get("PACKETS") or 0), n_down=int(row.get("PACKETS_REV") or 0),
        bytes_up=int(row.get("BYTES") or 0), bytes_down=int(row.get("BYTES_REV") or 0),
        duration=dur, truncated=int(row.get("PPI_LEN") or n) >= 30)


def _t_first(row: dict) -> float:
    """TIME_FIRST as epoch seconds, for temporal splits."""
    import datetime as _dt
    t = row.get("TIME_FIRST", "")
    try:
        return _dt.datetime.fromisoformat(t).timestamp()
    except Exception:
        return 0.0


def _hour_of(row: dict) -> int:
    t = row.get("TIME_FIRST", "")
    try:
        return int(t.split("T")[1].split(":")[0])
    except Exception:
        return -1


# ------------------------------------------------------------------ corpus
# Two labels per flow: CATEGORY (17 coarse traffic types -- the default task,
# and the one a QoS system cares about) and APP (102 services, stored as
# `app_fine`).  PHIST_* adds four 8-bin histograms (client/server packet
# sizes and inter-arrival times over the WHOLE flow) -> the statistics stream.
# Those describe the finished flow, which is why a model that uses them is a
# flow-end classifier, and why they bypass FiLM: FiLM conditions information
# *out* of the representation, which is the opposite of what these are for.
CESNET_CSV = "flows-20221031.csv.gz"
N_STATS = 42  # 32 histogram bins + 10 derived scalars


def _parse_hist(s: str) -> np.ndarray:
    try:
        v = ast.literal_eval(s)
        a = np.asarray(v, dtype=np.float32)
        return a if a.size == 8 else np.zeros(8, dtype=np.float32)
    except Exception:
        return np.zeros(8, dtype=np.float32)


def row_to_stats(row: dict, rec: FlowRecord) -> np.ndarray:
    """42 aggregate features: 4x8 histogram bins + 10 derived scalars.

    Histograms are log1p'd and L1-normalised per histogram, so a flow's *shape*
    is what survives rather than its raw volume -- volume is already carried by
    the scalars, and leaving it in both places lets the model key on byte counts
    that shift between capture points.
    """
    hs = [_parse_hist(row.get(k, "")) for k in
          ("PHIST_SRC_SIZES", "PHIST_DST_SIZES", "PHIST_SRC_IPT", "PHIST_DST_IPT")]
    hs = [h / max(float(h.sum()), 1.0) for h in hs]

    def f(key, default=0.0):
        try:
            return float(row.get(key) or default)
        except Exception:
            return default

    pk, pkr = f("PACKETS"), f("PACKETS_REV")
    by, byr = f("BYTES"), f("BYTES_REV")
    dur = max(f("DURATION"), 1e-6)
    tot_p, tot_b = pk + pkr, by + byr
    scal = np.array([
        np.log1p(dur),
        np.log1p(tot_p),
        np.log1p(tot_b),
        np.log1p(tot_b / max(tot_p, 1.0)),        # mean packet size
        np.log1p(tot_p / dur),                     # packet rate
        np.log1p(tot_b / dur),                     # byte rate
        pk / max(tot_p, 1.0),                      # directional asymmetry
        by / max(tot_b, 1.0),
        f("PPI_ROUNDTRIPS") / 30.0,
        float(len(rec)) / 30.0,
    ], dtype=np.float32)
    return np.nan_to_num(np.concatenate(hs + [scal]), nan=0.0,
                         posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class CesnetBuildSpec:
    csv_path: str | tuple = CESNET_CSV        # one path, or several days
    out_path: str = "artifacts/real/flows_cesnet.npz"
    stats_path: str | tuple = "stats-20221031 (1).json"
    max_flows: int = 600_000       # CPU training budget, not a data limit
    max_per_app: int = 8_000       # ~527k flows; stops google-services swamping everything
    min_packets: int = 4
    drop_categories: tuple = ("default",)
    seed: int = 0


def build_cesnet_corpus(spec: CesnetBuildSpec = CesnetBuildSpec(), verbose: bool = True):
    """Build one npz carrying BOTH labels, the packet sequence, and the statistics.

    `app` holds the CATEGORY label, because that is what the training scripts
    read and what the problem statement targets; the finer 102-way APP label is
    stored alongside as `app_fine` and is selected with --label-field app_fine.
    """
    import collections
    import os

    csvs = [spec.csv_path] if isinstance(spec.csv_path, str) else list(spec.csv_path)
    stats_files = ([spec.stats_path] if isinstance(spec.stats_path, str)
                   else list(spec.stats_path))
    for c in csvs:
        if not os.path.exists(c):
            raise RuntimeError(f"CSV not found: {c}")
    if verbose:
        for c in csvs:
            print(f"  source: {c} ({os.path.getsize(c)/1e9:.2f} GB)")

    # Per-app acceptance probability, so the kept flows are spread UNIFORMLY
    # across the whole file instead of being the first N that qualify.
    #
    # This is not a nicety. The CSV is ordered by capture time, so a
    # "first N under a per-app cap" rule fills popular apps early and leaves the
    # tail of the corpus dominated by rare ones. A temporal split on that corpus
    # then trains and tests on different class mixes -- measured on the first
    # build: Search 2.9% -> 0.0%, Games 1.5% -> 8.2%. That is a distribution
    # shift manufactured by the sampler, not drift in the traffic, and it makes
    # the temporal number meaningless.
    #
    # The published stats sidecar gives each app's exact count in this file, so
    # the quota can be turned into a probability in one pass.
    keep_p: dict[str, float] = {}
    try:
        import json as _json
        counts: dict[str, int] = {}
        for sf in stats_files:
            _st = _json.load(open(sf))
            for a, v in _st.get("apps", {}).items():
                counts[a] = counts.get(a, 0) + int(v.get("saved", 0))
        total = sum(counts.values()) or 1
        # Flat per-app cap, applied as a probability so the survivors are
        # spread evenly over the capture window rather than clustered at its
        # start. Rare apps are kept whole; dominant ones are thinned to the cap.
        for a, c in counts.items():
            if c > 0:
                keep_p[a] = min(1.0, spec.max_per_app / c)
        if verbose:
            print(f"  uniform sampling across {len(csvs)} day(s) using "
                  f"{len(stats_files)} stats sidecar(s) "
                  f"({len(keep_p)} apps, {total:,} flows)")
    except Exception as exc:
        if verbose:
            print(f"  [no stats sidecar ({exc}); falling back to a per-app cap, "
                  "which biases a temporal split -- prefer the sidecar]")

    rng = np.random.default_rng(spec.seed)
    dts, dirs, szs, ctxs, msks, sts = [], [], [], [], [], []
    cats, apps, hours, asns, npkts, durs, snis, tfs = [], [], [], [], [], [], [], []
    per_app = collections.Counter()
    seen = kept = 0

    for _csv in csvs:
      for row in iter_csv_rows(_csv):
        seen += 1
        if verbose and seen % 500_000 == 0:
            print(f"    ...{seen:,} rows scanned, {kept:,} kept")
        cat = (row.get("CATEGORY") or "").strip()
        app = (row.get("APP") or "").strip()
        if not cat or not app or cat in spec.drop_categories:
            continue
        if keep_p:
            if rng.random() > keep_p.get(app, 0.0):
                continue
        elif per_app[app] >= spec.max_per_app or kept >= spec.max_flows:
            continue
        rec = row_to_record(row)
        if rec is None or len(rec) < spec.min_packets:
            continue
        f = extract(rec)
        per_app[app] += 1
        dts.append(f.dt); dirs.append(rec.direction); szs.append(rec.size)
        ctxs.append(f.context); msks.append(f.context_mask)
        sts.append(row_to_stats(row, rec))
        cats.append(cat); apps.append(app)
        hours.append(_hour_of(row))
        try:
            asns.append(int(row.get("DST_ASN") or 0))
        except Exception:
            asns.append(0)
        npkts.append(rec.n_packets); durs.append(rec.duration)
        snis.append(row.get("QUIC_SNI", "")); tfs.append(_t_first(row))
        kept += 1

    if kept == 0:
        raise RuntimeError("no flows kept")
    if verbose:
        print(f"scanned {seen:,} rows, kept {kept:,} flows, "
              f"{len(set(cats))} categories, {len(set(apps))} apps")

    offs = np.zeros(len(dts) + 1, dtype=np.int64)
    for i, d in enumerate(dts):
        offs[i + 1] = offs[i] + d.size
    uniq_asn = {a: i for i, a in enumerate(sorted(set(asns)))}

    packed = {
        "offsets": offs,
        "dt": np.concatenate(dts).astype(np.float32),
        "direction": np.concatenate(dirs).astype(np.int8),
        "size": np.concatenate(szs).astype(np.int32),
        "context": np.stack(ctxs).astype(np.float32),
        "mask": np.stack(msks).astype(np.float32),
        "stats": np.stack(sts).astype(np.float32),
        "app": np.array(cats),            # CATEGORY = the default task
        "app_fine": np.array(apps),       # 102-way APP = the harder task
        "qos": np.array(["unknown"] * kept),
        "cid": np.asarray(hours, dtype=np.int32),
        "seed": np.asarray([uniq_asn[a] for a in asns], dtype=np.int32),
        "n_packets": np.asarray(npkts, dtype=np.int32),
        "duration": np.asarray(durs, dtype=np.float32),
        "hour": np.asarray(hours, dtype=np.int32),
        "asn": np.asarray(asns, dtype=np.int64),
        "sni": np.array(snis),
        "t_first": np.asarray(tfs, dtype=np.float64),
    }
    os.makedirs(os.path.dirname(spec.out_path), exist_ok=True)
    np.savez_compressed(spec.out_path, **packed)
    if verbose:
        print(f"{kept:,} flows, {offs[-1]:,} packets -> {spec.out_path} "
              f"({os.path.getsize(spec.out_path)/1e6:.0f} MB)")
    return spec.out_path
