"""Build an immutable, hash-checked data snapshot from the downloaded sources."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, digest, inside, utc, write_json
from .data import asof_catalog, import_afad
from .geometry import FaultGeometry, ipgp_features, xy
from .sources import fetch_sources, snapshot_legacy
from .state import read_gnss


def prepare(output=None, offline=False, refresh_afad=False):
    out = Path(output or ROOT / "data/processed/fault_v3")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Prepared data are immutable; choose a new --output")
    source = ROOT / "data/raw/fault_v3"
    if not offline:
        fetch_sources(source)
    elif not (source / "sources.json").exists():
        raise ValueError("No cached source inventory")
    archive = ROOT / "models/fault_v3/legacy_archive"
    snapshot_legacy(archive)
    extra = []
    if refresh_afad:
        from .sources import fetch_recent_afad

        extra = [fetch_recent_afad()]
    revisions, coverage = import_afad(extra)
    revisions.to_csv(out / "revisions.csv.gz", index=False)
    write_json(out / "coverage.json", coverage)
    end = max(utc(q["end"]) for q in coverage)
    events = asof_catalog(revisions, end)
    events.to_csv(out / "catalog.csv.gz", index=False)
    efsm = json.loads((source / "efsm.json").read_text())
    write_json(out / "efsm.json", efsm)
    geometry = FaultGeometry(efsm)
    geometry.export(out / "sections.geojson")
    ipgp, geometry_qc = ipgp_features(source, geometry)
    write_json(out / "ipgp.geojson", ipgp)
    gnss = read_gnss(source)
    gnss.to_csv(out / "gnss.csv.gz", index=False)
    # GFZ is only used to cross-check AFAD locations; it is not merged into the catalog.
    gfz = pd.read_csv(source / "gfz.csv", comment="#")
    gfz.columns = [c.strip() for c in gfz.columns]
    timecol = next(c for c in gfz if c.lower() in ["origin", "time"])
    gfz["time"] = pd.to_datetime(gfz[timecol], format="mixed", utc=True)
    matching = []
    times = events.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9
    for _, row in gfz.iterrows():
        sec = row.time.value / 1e9
        ix = np.arange(np.searchsorted(times, sec - 10), np.searchsorted(times, sec + 10))
        if not len(ix):
            continue
        dist = np.linalg.norm(
            xy(events.iloc[ix].longitude, events.iloc[ix].latitude)
            - xy([row.longitude], [row.latitude]),
            axis=1,
        )
        ok = ix[dist <= 20]
        if len(ok) == 1:
            j = ok[0]
            matching.append(
                {
                    "afad_id": events.iloc[j].event_id,
                    "gfz_time": str(row.time),
                    "distance_km": float(dist[ix == j][0]),
                    "magnitude_difference": float(events.iloc[j].magnitude - row.magnitude),
                    "status": "unique candidate within 10s/20km; not merged",
                }
            )
    pd.DataFrame(matching).to_csv(out / "gfz_matches.csv", index=False)
    f = events[inside(events)]
    f.groupby(f.time.dt.year).agg(
        events=("magnitude", "size"), m4=("magnitude", lambda s: int((s >= 4).sum()))
    ).to_csv(out / "yearly_counts.csv")
    known = events[(events.time == utc("2025-04-23 09:49:10")) & events.magnitude.eq(6.2)]
    if len(known) != 1:
        raise ValueError("AFAD UTC anchor check failed")
    shutil.copy2(ROOT / "configs/fault_v3.json", out / "protocol.json")
    manifest = {
        "schema": "fault-v3.0",
        "status": "prepared",
        "coverage_end_exclusive": str(end),
        "catalog_events": len(events),
        "region_events": len(f),
        "region_m4": int(f.magnitude.ge(4).sum()),
        "geometry_qc": geometry_qc,
        "gfz_matches": len(matching),
        "gnss_stations": int(gnss.site.nunique()) if len(gnss) else 0,
        "availability": "Historical catalogs/GNSS are reconstructed snapshots, not archived historical availability.",
        "legacy_archive": str(archive),
        "source_ledger": json.loads((source / "sources.json").read_text()),
    }
    manifest["hashes"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False)[:1400], flush=True)
    return out


def load_prepared(folder):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    for name, expected in meta["hashes"].items():
        if digest(folder / name) != expected:
            raise ValueError("Prepared data checksum mismatch: " + name)
    events = pd.read_csv(folder / "revisions.csv.gz", dtype={"event_id": str}, low_memory=False)
    for c in ["time", "received_at"]:
        events[c] = pd.to_datetime(events[c], format="mixed", utc=True)
    gnss = pd.read_csv(folder / "gnss.csv.gz")
    for c in ["time", "received_at"]:
        gnss[c] = pd.to_datetime(gnss[c], format="mixed", utc=True)
    geometry = FaultGeometry(json.loads((folder / "efsm.json").read_text()))
    from shapely.geometry import shape

    from .geometry import project

    ipgp = json.loads((folder / "ipgp.geojson").read_text())
    for feature in ipgp["features"]:
        g = shape(feature["geometry"])
        geometry.detailed_lines.extend(
            [project(line) for line in (g.geoms if hasattr(g, "geoms") else [g])]
        )
    return events, gnss, geometry, meta
