"""Immutable downloads and source provenance; AFAD raw revisions are retained."""

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .common import ROOT, digest, write_json

URLS = {
    "efsm.json": "https://services.seismofaults.eu/EFSM20/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=EFSM20:efsm20_cf_top&outputFormat=application/json&srsName=EPSG:4326&bbox=26.0,39.8,30.2,41.6,EPSG:4326",
    "ipgp.zip": "https://www.ipgp.fr/~delorme/files/marmara_shp.zip",
    "gfz.csv": "https://datapub.gfz-potsdam.de/download/10.5880.GFZ.4.2.2023.002-Bcvweub/2023-002_Becker-et-al_Marmara_Sea_catalog_2006_2020.csv",
    "gnss_holdings.txt": "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt",
}


def fetch_sources(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ledger_path = folder / "sources.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}

    def fetch(name, url, required=True):
        path = folder / name
        if name in ledger and ledger[name].get("status") == "complete":
            if not path.exists() or digest(path) != ledger[name]["sha256"]:
                raise ValueError("Source checksum mismatch: " + name)
            return
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
            ledger[name] = {
                "status": "complete",
                "url": url,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "sha256": digest(path),
                "bytes": len(response.content),
            }
        except requests.RequestException as error:
            ledger[name] = {"status": "unavailable", "url": url, "error": str(error)}
            if required:
                raise
        finally:
            write_json(ledger_path, ledger)

    for name, url in URLS.items():
        fetch(name, url)
    # Extract only the expected shapefile members instead of trusting archive paths.
    with zipfile.ZipFile(folder / "ipgp.zip") as z:
        for suffix in ["shp", "shx", "dbf", "prj"]:
            name = "faults_latlon." + suffix
            (folder / name).write_bytes(z.read("shpfiles/" + name))
        (folder / "ipgp_readme.txt").write_bytes(z.read("readme.txt"))
    lines = (folder / "gnss_holdings.txt").read_text().splitlines()
    rows = [line.split(maxsplit=11) for line in lines[1:] if line.strip()]
    holdings = pd.DataFrame(
        [row + [""] * (12 - len(row)) for row in rows], columns=lines[0].split()
    )
    for col in ["Lat(deg)", "Long(deg)"]:
        holdings[col] = pd.to_numeric(holdings[col])
    stations = holdings[
        holdings["Lat(deg)"].between(39.8, 41.6) & holdings["Long(deg)"].between(26, 30.2)
    ]
    stations.to_csv(folder / "gnss_stations.csv", index=False)
    for station in stations.Sta:
        fetch(
            station + ".tenv3",
            f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{station}.tenv3",
            False,
        )
    return ledger


def snapshot_legacy(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    files = [p for p in (ROOT / "models").rglob("*") if p.is_file() and "fault_v3" not in p.parts]
    files += [p for p in (ROOT / "reports/model_upgrade_2026-09-06").rglob("*") if p.is_file()]
    for source in files:
        rel = source.relative_to(ROOT)
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        if digest(target) != digest(source):
            raise ValueError("Legacy snapshot mismatch: " + str(rel))
        manifest[str(rel)] = digest(source)
    write_json(folder / "hashes.json", manifest)
    return manifest


def fetch_recent_afad(start="2026-09-01"):
    """Snapshot the available API responses through a past minute, never future coverage."""
    from .common import utc

    end = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=1)
    start = utc(start)
    if end <= start:
        raise ValueError("No completed recent interval")
    folder = (
        ROOT
        / "data/raw/fault_v3"
        / (
            "afad_"
            + end.strftime("%Y%m%dT%H%MZ")
            + "_"
            + datetime.now(timezone.utc).strftime("%S%f")
        )
    )
    if folder.exists():
        if (folder / "manifest.json").exists() and json.loads(
            (folder / "manifest.json").read_text()
        ).get("status") == "complete":
            return folder
        raise ValueError("Existing AFAD snapshot is incomplete; retry with a new completed minute")
    folder.mkdir(parents=True)
    ledger = []

    def window(a, b):
        w, s, e, n = (25, 39, 31.5, 42)
        params = {
            "start": a.strftime("%Y-%m-%d %H:%M:%S"),
            "end": b.strftime("%Y-%m-%d %H:%M:%S"),
            "minlat": s,
            "maxlat": n,
            "minlon": w,
            "maxlon": e,
            "limit": 5000,
        }
        response = requests.get(
            "https://deprem.afad.gov.tr/apiv2/event/filter", params=params, timeout=45
        )
        response.raise_for_status()
        records = response.json()
        if not isinstance(records, list):
            raise ValueError("Invalid AFAD response")
        if len(records) >= 5000:
            if (b - a).total_seconds() <= 2:
                raise ValueError("Unresolvable response cap")
            mid = a + (b - a) / 2
            window(a, mid)
            window(mid, b)
            return
        # The API end time is inclusive; filter the half-open window locally.
        records = [r for r in records if a <= utc(r["date"]) < b]
        name = f"raw_{len(ledger):04d}.json"
        write_json(folder / name, records)
        ledger.append(
            {"start": str(a), "end_exclusive": str(b), "raw_file": name, "records": len(records)}
        )

    try:
        a = start
        while a < end:
            b = min(a + pd.Timedelta(days=7), end)
            window(a, b)
            a = b
        write_json(
            folder / "manifest.json",
            {
                "status": "complete",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "queries": ledger,
            },
        )
    except Exception as error:
        write_json(
            folder / "manifest.json", {"status": "failed", "error": str(error), "queries": ledger}
        )
        raise
    return folder
