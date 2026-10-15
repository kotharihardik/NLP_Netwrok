# Real data — what to download and where it goes

Nothing here is committed (see `.gitignore`); everything is rebuilt from
these downloads.

## MIRAGE-2019 (~1.55 GB)

Kaggle: `https://www.kaggle.com/datasets/programmerrdai/mirage-2019`
(the university tarball also works; the loader accepts both layouts).

Save as `artifacts/real/mirage-2019.zip`. **Do not extract it**: 1.5 GB
compressed is 5.1 GB of JSON, and the loader streams captures straight out of
the archive.

```bash
python -c "from flowprism.data.mirage import build_mirage_corpus; build_mirage_corpus()"
# -> artifacts/real/flows_mirage.npz  (112,471 flows, ~15 MB, ~6 min)
```

## CESNET-QUIC22 — two day files (~0.95 GB gzipped)

From the CESNET-QUIC22 release (Zenodo record 10728760, also mirrored on
Kaggle), week `W-2022-44`:

- `flows-20221031.csv.gz` and `stats-20221031.json`
- `flows-20221101.csv.gz` and `stats-20221101.json`

The `stats-*.json` sidecars give each service's exact flow count. The builder
uses them to sample every service uniformly across the whole day rather than
"first N rows" (which would skew a temporal split — see ADR 0001).

```bash
python -c "from flowprism.data.cesnet import build_cesnet_corpus, CesnetBuildSpec; \
build_cesnet_corpus(CesnetBuildSpec(csv_path=('flows-20221031.csv.gz','flows-20221101.csv.gz'), \
  stats_path=('stats-20221031 (1).json','stats-20221101.json'), max_per_app=30000, \
  out_path='artifacts/real/flows_cesnet_2day.npz'))"
# -> artifacts/real/flows_cesnet_2day.npz  (1,623,777 flows, ~288 MB, ~25 min)
```

## Considered and rejected

| dataset | why not |
|---|---|
| ISCX VPN-nonVPN 2016 | ~99% unencrypted: defeats the premise |
| UC Davis QUIC | 6.4k flows / 5 classes: too small to add anything |
| Single-Flow Time Series (Zenodo 8035724) | pre-aggregated statistics only, no packet sequence for a sequence model |
| full CESNET-QUIC22 (21 GB) | one monolithic zip; two days already give 7.1M flows |
