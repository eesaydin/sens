# Data

No data is committed to this repository. Every input comes from a third-party
provider with its own terms, and several of them do not grant unrestricted
redistribution. The pipelines download what they need and record a SHA-256
ledger for every file, so a local copy can be checked against the hashes in the
published manifests and reports.

## Sources

| Source | Used for | Downloaded by | Terms |
|---|---|---|---|
| [AFAD event catalog](https://deprem.afad.gov.tr/event-catalog) (`apiv2/event/filter`) | Primary earthquake catalog, 2004 onwards | `main.py fetch-eval-catalog`, `prepare-v3 --refresh-afad` | AFAD terms of use |
| [EFSM20](https://seismofaults.eu/efsm20data) | Fault sections, strike/dip/rake | `prepare-v3` | CC BY 4.0 |
| [IPGP Marmara faults](https://www.ipgp.fr/~delorme/marmara.php) (Armijo et al.) | Local fault-trace directions | `prepare-v3` | Source attribution; redistribution not granted |
| [GFZ Marmara catalog](https://doi.org/10.5880/GFZ.4.2.2023.002) (Becker et al., 2023) | Location cross-checks | `prepare-v3` | CC BY 4.0 |
| [Nevada Geodetic Laboratory](https://geodesy.unr.edu/) (Blewitt et al.) | GNSS daily time series (`.tenv3`) | `prepare-v3` | Source attribution |
| Kandilli Observatory, via a community API | Legacy line only (`main.py crawl`) | `main.py crawl` | Kandilli terms |
| [EMSC](https://www.seismicportal.eu/) / [USGS](https://earthquake.usgs.gov/fdsnws/event/1/) FDSN | One-off check of the T0 forecast window | `curl`, see `reports/t0_evaluation_2026-10-31/` | Public FDSN services |

> **AFAD availability.** In October 2026 the public AFAD API returned only the
> last ~10 days for historical queries. If `fetch-eval-catalog` returns empty
> pages for older periods, request the catalog through AFAD's event-catalog page
> and save it in the layout below.

## Expected layout

```text
data/
├── raw/
│   ├── afad_historical_2004_2025/   # fetch-eval-catalog --start 2004-01-01 --end 2026-01-01
│   ├── afad_evaluation_2026/        # fetch-eval-catalog --start 2026-01-01 --end 2026-09-01
│   ├── fault_v3/                    # prepare-v3: EFSM20, IPGP, GFZ, NGL GNSS + sources.json ledger
│   └── yearly/                      # legacy only: Kandilli yearly CSVs (main.py crawl)
└── processed/
    ├── fault_v3_utc/                # prepare-v3 snapshot used for the 2015–2026 training folds
    ├── fault_v3_20260906_final/     # snapshot used by the final run and by src.tidal
    ├── blast_flags/                 # python -m src.cleaning.blasts
    └── marmara_master.csv           # legacy only: main.py merge-data
```

Each `prepare-v3` output directory is immutable. Write a refreshed snapshot to a
new directory. Every snapshot checks its file hashes before it is loaded.
Historical availability is reconstructed: the snapshots did not exist during the
past evaluation years.

## Rebuilding from scratch

```bash
python main.py fetch-eval-catalog --start 2004-01-01 --end 2026-01-01 --output data/raw/afad_historical_2004_2025
python main.py fetch-eval-catalog --start 2026-01-01 --end 2026-09-01 --output data/raw/afad_evaluation_2026
python main.py prepare-v3 --output data/processed/fault_v3_utc
python -m src.cleaning.blasts
```

A freshly downloaded catalog can differ from the one used in the reports,
because AFAD revises events after publication. Compare its hashes with the
manifests to see whether you have the same input.
