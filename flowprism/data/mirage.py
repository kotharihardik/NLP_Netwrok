"""Loader for MIRAGE-2019 -- real human-generated mobile app traffic.

Source: MIRAGE-2019 (Aceto et al., 2019), University of Napoli Federico II:
280 volunteers using 40 Android apps.  The Kaggle distribution used here has
two handsets (Xiaomi Mi5, Nexus 7).  Top 20 apps by flow count are kept:
112,471 flows.

Why it is the second corpus, next to CESNET-QUIC22:
  1. **Labels are not circular.**  They come from the phone's own
     socket-to-process table, not from anything visible on the wire -- unlike
     CESNET's SNI-derived labels, where the ground truth *is* the DPI signal.
  2. **Timing is continuous.**  Float seconds at microsecond resolution (0.1%
     of gaps are zero, vs 46.6% on CESNET's millisecond clock).  The SSM
     discretises by the measured gap, so this is where the timing claims are
     tested: robustness curves, streaming, early exit.
  3. **A real domain variable.**  The same apps captured on two different
     phones -- radio, TCP stack and capture clock all differ -- so "train on
     one phone, test on the other" is a genuine generalisation test.

What it costs: it is small (112k flows), mobile-only, and the per-packet
arrays stop at 32 packets.

Format notes, verified by reading the archive:
  - one JSON per capture, keyed by biflow "sip,sport,dip,dport,proto";
  - `packet_data.iat` is seconds and iat[0] = 0;
  - `packet_data.packet_dir` 0 = upstream (client->server), 1 = downstream;
  - `packet_data.L4_payload_bytes` is payload only, so pure ACKs show as 0;
  - the Kaggle zip nests <device>/<device>/<file>.json, the university tarball
    <root>/<device>/<file>.json -- the device is found by pattern, not position.
  - read straight out of the archive: 1.5 GB compressed is 5.1 GB of JSON.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
from dataclasses import dataclass

import numpy as np

from ..features.extract import extract
from .record import FlowRecord

ARCHIVE = "artifacts/real/mirage-2019.zip"
MAX_PPI = 32  # the archive's own cap on the per-packet arrays

# "1511950266_com.facebook.katana_MIRAGE-2019.json" -> epoch, package name
_NAME_RE = re.compile(r"(\d{9,11})_([A-Za-z0-9_.]+?)_MIRAGE")

# Capture devices are directories named "<Model>_<MAC with _ separators>", e.g.
# "Nexus7_bc_ee_7b_a4_09_47". Matched explicitly rather than by path position,
# because the two distributions of this dataset nest differently: the official
# tarball is <root>/<device>/<file>, while the Kaggle zip is <device>/<device>/
# <file>. Pattern-matching the component survives both.
_DEVICE_RE = re.compile(r"^[A-Za-z0-9]+(_[0-9a-fA-F]{2}){6}$")


def _device_of(path: str) -> str:
    for part in path.split("/"):
        if _DEVICE_RE.match(part):
            return part
    parts = path.split("/")
    return parts[-2] if len(parts) >= 2 else "unknown"


def iter_biflows(archive: str = ARCHIVE, max_files: int | None = None):
    """Stream (device, capture_epoch, biflow_key, record_dict) out of the archive.

    Both distributions of this dataset are accepted, because they are not the
    same file: Kaggle ships a `.zip`, the university ships a `.tar.gz`. Either
    way the archive is read one capture at a time and never extracted -- 1.5 GB
    compressed expands to 5.1 GB of JSON, which there is not disk room for.

    Tar truncation is caught rather than raised, so a partially downloaded
    tarball still yields every complete capture that has arrived.
    """
    if archive.endswith(".zip"):
        yield from _iter_zip(archive, max_files)
    else:
        yield from _iter_tar(archive, max_files)


def _parse_capture(name: str, blob: bytes):
    """(device, epoch, doc) for one capture file, or None if unusable."""
    m = _NAME_RE.search(os.path.basename(name))
    if m is None:
        return None
    try:
        doc = json.loads(blob)
    except Exception:
        return None               # a handful of captures are malformed; skip
    return _device_of(name), float(m.group(1)), doc


def _iter_zip(archive: str, max_files: int | None):
    import zipfile
    n_files = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".json"):
                continue
            parsed = _parse_capture(info.filename, zf.read(info))
            if parsed is None:
                continue
            device, epoch, doc = parsed
            for key, rec in doc.items():
                yield device, epoch, key, rec
            n_files += 1
            if max_files is not None and n_files >= max_files:
                return


def _iter_tar(archive: str, max_files: int | None):
    n_files = 0
    try:
        with tarfile.open(archive, "r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                parsed = _parse_capture(member.name, fh.read())
                if parsed is None:
                    continue
                device, epoch, doc = parsed
                for key, rec in doc.items():
                    yield device, epoch, key, rec
                n_files += 1
                if max_files is not None and n_files >= max_files:
                    return
    except (tarfile.ReadError, EOFError, OSError) as exc:
        # Expected when a download is still in flight -- report, don't crash.
        print(f"  [archive ends early after {n_files} captures: {type(exc).__name__}]")


def biflow_to_record(key: str, rec: dict) -> FlowRecord | None:
    """One biflow -> FlowRecord, the same type the CESNET loader produces, so
    both corpora go through byte-identical feature code."""
    pd = rec.get("packet_data") or {}
    dirs = pd.get("packet_dir") or []
    iat = pd.get("iat") or []
    sizes = pd.get("L4_payload_bytes") or []
    n = min(len(dirs), len(iat), len(sizes))
    if n < 2:
        return None

    # Already seconds. Clamp defensively -- the CESNET path found genuine
    # negative gaps in real capture data, and log1p(dt) on a negative is -inf.
    dt = np.maximum(np.asarray(iat[:n], dtype=np.float32), 0.0)
    # MIRAGE: 0 = upstream (client->server), 1 = downstream.
    # This project: +1 = server->client (down).
    d = np.where(np.asarray(dirs[:n]) == 1, 1, -1).astype(np.int8)
    sz = np.asarray(sizes[:n], dtype=np.int32)

    meta = rec.get("flow_metadata") or {}
    up = int((d < 0).sum())
    return FlowRecord(
        dt=dt, direction=d, size=sz,
        n_packets=int(meta.get("BF_num_packets") or n),
        n_bytes=int(meta.get("BF_IP_packet_bytes") or int(sz.sum())),
        n_up=int(meta.get("UF_num_packets") or up),
        n_down=int(meta.get("DF_num_packets") or (n - up)),
        bytes_up=int(meta.get("UF_IP_packet_bytes") or 0),
        bytes_down=int(meta.get("DF_IP_packet_bytes") or 0),
        duration=float(meta.get("BF_duration") or dt.sum()),
        truncated=n >= MAX_PPI)


@dataclass
class MirageBuildSpec:
    archive: str = ARCHIVE
    out_path: str = "artifacts/real/flows_mirage.npz"
    top_k_classes: int = 20     # keep the K most frequent apps; rest dropped
    min_packets: int = 4
    max_files: int | None = None


def build_mirage_corpus(spec: MirageBuildSpec = MirageBuildSpec(), verbose: bool = True):
    """Build the npz that `flowprism.data.packed.PackedFlows` reads.

    Two nuisance variables are stored with every flow:
      `hour`    hour of day of the capture -- real but uncontrolled (network
                load varies across the day); the balanced sampler pairs
                positives across it.
      `device`  the capture phone (radio, TCP stack, capture clock all
                differ) -- the domain the device split holds out and the
                domain probe tries to recover.
    """
    import collections
    import datetime as _dt

    if not os.path.exists(spec.archive):
        raise RuntimeError(
            f"archive not found: {spec.archive}\n"
            "See artifacts/real/DOWNLOAD_INSTRUCTIONS.md -- it is a ~1.5 GB "
            "download from Kaggle or traffic.comics.unina.it."
        )
    if verbose:
        print(f"  source: {spec.archive} ({os.path.getsize(spec.archive)/1e6:.0f} MB)")

    # Single pass, staging the *extracted* arrays rather than FlowRecord
    # objects. 1.5 GB compressed is 5.1 GB of JSON and several hundred thousand
    # biflows; holding a Python object per flow runs this machine out of RAM,
    # whereas the five small arrays per flow that actually get saved do not.
    # Top-K selection therefore happens at the end, on the staged arrays.
    dts, dirs, szs, ctxs, msks = [], [], [], [], []
    labels, hours, devs, npkts, durs, tfs = [], [], [], [], [], []
    counts = collections.Counter()
    seen = 0
    for device, epoch, key, rec in iter_biflows(spec.archive, spec.max_files):
        seen += 1
        if verbose and seen % 200_000 == 0:
            print(f"    ...{seen:,} biflows scanned, {len(dts):,} usable")
        label = ((rec.get("flow_metadata") or {}).get("BF_label") or "").strip()
        if not label:
            continue
        r = biflow_to_record(key, rec)
        if r is None or len(r) < spec.min_packets:
            continue
        f = extract(r)
        counts[label] += 1
        dts.append(f.dt)
        dirs.append(r.direction)
        szs.append(r.size)
        ctxs.append(f.context)
        msks.append(f.context_mask)
        labels.append(label)
        hours.append(_dt.datetime.fromtimestamp(epoch).hour)
        devs.append(device)
        npkts.append(r.n_packets)
        durs.append(r.duration)
        tfs.append(epoch)

    if not dts:
        raise RuntimeError("no usable biflows -- is the archive empty or truncated?")
    keep = {a for a, _ in counts.most_common(spec.top_k_classes)}
    if verbose:
        print(f"scanned {seen:,} biflows, {len(dts):,} usable, {len(counts)} apps; "
              f"keeping top {len(keep)}")

    sel = [i for i, a in enumerate(labels) if a in keep]
    if not sel:
        raise RuntimeError("every flow was filtered out -- check min_packets")
    dts = [dts[i] for i in sel]
    dirs = [dirs[i] for i in sel]
    szs = [szs[i] for i in sel]
    ctxs = [ctxs[i] for i in sel]
    msks = [msks[i] for i in sel]
    apps = [labels[i] for i in sel]
    hours = [hours[i] for i in sel]
    devs = [devs[i] for i in sel]
    npkts = [npkts[i] for i in sel]
    durs = [durs[i] for i in sel]
    tfs = [tfs[i] for i in sel]
    kept = len(apps)

    offs = np.zeros(len(dts) + 1, dtype=np.int64)
    for i, d in enumerate(dts):
        offs[i + 1] = offs[i] + d.size
    dev_ids = {d: i for i, d in enumerate(sorted(set(devs)))}

    packed = {
        "offsets": offs,
        "dt": np.concatenate(dts).astype(np.float32),
        "direction": np.concatenate(dirs).astype(np.int8),
        "size": np.concatenate(szs).astype(np.int32),
        "context": np.stack(ctxs).astype(np.float32),
        "mask": np.stack(msks).astype(np.float32),
        "app": np.array(apps),
        "qos": np.array(["unknown"] * kept),
        "cid": np.asarray(hours, dtype=np.int32),                          # hour of day
        "seed": np.asarray([dev_ids[d] for d in devs], dtype=np.int32),    # capture device
        "n_packets": np.asarray(npkts, dtype=np.int32),
        "duration": np.asarray(durs, dtype=np.float32),
        "hour": np.asarray(hours, dtype=np.int32),
        "device": np.array(devs),
        "t_first": np.asarray(tfs, dtype=np.float64),
    }
    os.makedirs(os.path.dirname(spec.out_path), exist_ok=True)
    np.savez_compressed(spec.out_path, **packed)
    if verbose:
        print(f"{kept} flows, {offs[-1]:,} packets, {len(dev_ids)} devices -> "
              f"{spec.out_path} ({os.path.getsize(spec.out_path)/1e6:.1f} MB)")
    return spec.out_path
