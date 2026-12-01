"""Download the AFAD catalog month by month, splitting windows that hit the 5000-row cap."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .data import validate_catalog

URL = "https://deprem.afad.gov.tr/apiv2/event/filter"


def fetch_catalog(start, end_exclusive, output, resume=False):
    start, end = pd.Timestamp(start), pd.Timestamp(end_exclusive)
    if start >= end:
        raise ValueError("Empty date range")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    ledger = []
    records = []
    if resume and (output / "manifest.json").exists():
        prior = json.loads((output / "manifest.json").read_text())
        ledger = prior.get("completed_queries", prior.get("queries", []))
        for query in ledger:
            records.extend(json.loads((output / query["raw_file"]).read_text()))

    def request_window(a, b, session):
        cursor = a
        for cached in sorted(ledger, key=lambda q: q["start"]):
            left, right = pd.Timestamp(cached["start"]), pd.Timestamp(cached["end_exclusive"])
            if left == cursor and right <= b:
                cursor = right
        if cursor == b:
            return
        params = {
            "start": a.strftime("%Y-%m-%d %H:%M:%S"),
            "end": (b - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S"),
            "minlat": 39,
            "maxlat": 42,
            "minlon": 25,
            "maxlon": 31.5,
            "limit": 5000,
        }
        for attempt in range(3):
            try:
                response = session.get(URL, params=params, timeout=25)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, list):
                    raise ValueError("AFAD response is not an event list")
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        if len(data) >= 5000:
            if (b - a).total_seconds() < 2:
                raise ValueError("Response cap cannot be resolved")
            middle = a + pd.Timedelta(seconds=int((b - a).total_seconds() / 2))
            request_window(a, middle, session)
            request_window(middle, b, session)
            return
        raw_path = output / f"raw_{len(ledger):03d}.json"
        raw_path.write_text(json.dumps(data, ensure_ascii=False))
        ledger.append(
            {
                "start": str(a),
                "end_exclusive": str(b),
                "records": len(data),
                "raw_file": raw_path.name,
            }
        )
        records.extend(data)
        print(f"AFAD complete response {a.date()} to {b.date()}: {len(data)} records", flush=True)

    try:
        with requests.Session() as session:
            a = start
            while a < end:
                b = min(a + pd.offsets.MonthBegin(1), end)
                request_window(a, b, session)
                a = b
        if not records:
            raise ValueError("No events in requested catalog")
        frame = pd.DataFrame(records)
        if "eventID" in frame:
            frame = frame.drop_duplicates("eventID", keep="last")
        frame = validate_catalog(frame)
        if not ((frame.date >= start) & (frame.date < end)).all():
            raise ValueError("Provider returned records outside the requested dates")
        frame["source"] = "AFAD"
        frame.to_csv(output / "catalog.csv", index=False)
        manifest = {
            "status": "complete",
            "source": URL,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "start": str(start),
            "end_exclusive": str(end),
            "records": len(frame),
            "queries": ledger,
            "completeness": "All requested windows returned valid uncapped HTTP 200 lists. Does not independently establish seismological catalog completeness.",
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return output / "catalog.csv"
    except Exception as exc:
        (output / "manifest.json").write_text(
            json.dumps(
                {"status": "failed", "error": str(exc), "completed_queries": ledger}, indent=2
            )
        )
        raise
