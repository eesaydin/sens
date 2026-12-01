import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests
from tqdm import tqdm

from ...config import (
    API_BATCH_LIMIT,
    API_DELAY_SECONDS,
    API_TIMEOUT,
    KANDILLI_ARCHIVE_URL,
    MASTER_DATASET_PATH,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
)

# Identify the client honestly; the community API rate-limits heavy use.
DEFAULT_HEADERS = {
    "User-Agent": "sens-research/2.0 (+https://github.com/eesaydin/sens)",
    "Accept": "application/json",
}


def fetch_daily_quakes(
    date_str: str,
    min_lat: float = MIN_LAT,
    max_lat: float = MAX_LAT,
    min_lon: float = MIN_LON,
    max_lon: float = MAX_LON,
    timeout: int = API_TIMEOUT,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Fetches earthquake records for a single day from the Kandilli Observatory archive API.
    Enforces safe pagination (limit=100) and filters events within the specified bounding box.
    """
    daily_quakes: List[Dict[str, Any]] = []
    skip = 0
    total_raw_count = 0

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    while True:
        params = {"date": date_str, "date_end": date_str, "limit": API_BATCH_LIMIT, "skip": skip}

        try:
            response = session.get(KANDILLI_ARCHIVE_URL, params=params, timeout=timeout)

            if response.status_code == 200:
                payload = response.json()
                if not payload.get("status") or not payload.get("result"):
                    break

                results = payload["result"]
                batch_count = len(results)
                total_raw_count += batch_count

                for event in results:
                    try:
                        geojson = event.get("geojson")
                        if not geojson or "coordinates" not in geojson:
                            continue

                        lon = float(geojson["coordinates"][0])
                        lat = float(geojson["coordinates"][1])

                        if (min_lat <= lat <= max_lat) and (min_lon <= lon <= max_lon):
                            daily_quakes.append(
                                {
                                    "date": event.get("date_time"),
                                    "latitude": lat,
                                    "longitude": lon,
                                    "depth": float(event.get("depth", 0.0)),
                                    "magnitude": float(event.get("mag", 0.0)),
                                    "location": event.get("title", ""),
                                }
                            )
                    except (KeyError, ValueError, TypeError):
                        continue

                if batch_count < API_BATCH_LIMIT:
                    break

                skip += API_BATCH_LIMIT
                time.sleep(API_DELAY_SECONDS)

            elif response.status_code == 429:
                time.sleep(5.0)
            elif response.status_code == 403:
                # Rate-limited or blocked by the API host; give up on this day.
                break
            else:
                time.sleep(1.0)
                break

        except Exception:
            time.sleep(1.0)
            break

    return daily_quakes, total_raw_count


def fetch_date_range_quakes(
    start_date: datetime,
    end_date: datetime,
    min_lat: float = MIN_LAT,
    max_lat: float = MAX_LAT,
    min_lon: float = MIN_LON,
    max_lon: float = MAX_LON,
    show_progress: bool = True,
    fallback_to_local: bool = True,
) -> pd.DataFrame:
    """
    Retrieves all regional earthquake events between start_date and end_date.
    If the remote API is rate-limited (e.g. Cloudflare 403) or offline and fallback_to_local
    is True, automatically loads the most recent matching sequence from the local master catalog.
    """
    if MASTER_DATASET_PATH.exists():
        try:
            local_df = pd.read_csv(MASTER_DATASET_PATH)
            local_df["date"] = pd.to_datetime(local_df["date"])
            local_min = local_df["date"].min()
            local_max = local_df["date"].max()

            if start_date >= local_min and end_date <= local_max + timedelta(days=1):
                mask = (
                    (local_df["date"] >= start_date)
                    & (local_df["date"] <= end_date + timedelta(days=1))
                    & (local_df["latitude"] >= min_lat)
                    & (local_df["latitude"] <= max_lat)
                    & (local_df["longitude"] >= min_lon)
                    & (local_df["longitude"] <= max_lon)
                )
                filtered = local_df[mask].sort_values("date").reset_index(drop=True)
                if not filtered.empty:
                    return filtered
        except Exception:
            pass

    # For dates outside local catalog (e.g., live 2026 events), query AFAD API first
    afad_url = "https://deprem.afad.gov.tr/apiv2/event/filter"
    afad_params = {
        "start": f"{start_date.strftime('%Y-%m-%d')} 00:00:00",
        "end": f"{end_date.strftime('%Y-%m-%d')} 23:59:59",
        "minlat": min_lat,
        "maxlat": max_lat,
        "minlon": min_lon,
        "maxlon": max_lon,
        "limit": 5000,
    }
    try:
        r = requests.get(afad_url, params=afad_params, timeout=20)
        data = r.json()
        if data:
            df = pd.DataFrame(data)
            df["date"] = pd.to_datetime(df["date"])
            df["magnitude"] = pd.to_numeric(df["magnitude"], errors="coerce").fillna(0.0)
            df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
            df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
            df["depth"] = pd.to_numeric(df["depth"], errors="coerce").fillna(0.0)
            return df.sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    # Fallback to day-by-day crawler if AFAD is unreachable
    total_days = (end_date - start_date).days
    all_events: List[Dict[str, Any]] = []
    current = start_date
    iterator = range(total_days + 1)
    if show_progress:
        iterator = tqdm(iterator, desc="Retrieving seismic data", unit="day")

    for _ in iterator:
        day_str = current.strftime("%Y-%m-%d")
        daily_events, _ = fetch_daily_quakes(
            day_str, min_lat=min_lat, max_lat=max_lat, min_lon=min_lon, max_lon=max_lon
        )
        all_events.extend(daily_events)
        current += timedelta(days=1)
        time.sleep(API_DELAY_SECONDS)

    if not all_events:
        return pd.DataFrame(
            columns=["date", "latitude", "longitude", "depth", "magnitude", "location"]
        )

    df = pd.DataFrame(all_events)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df
