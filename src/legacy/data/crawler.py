import time
from datetime import datetime, timedelta

import pandas as pd
from tqdm import tqdm

from ...config import API_DELAY_SECONDS, DATA_RAW_DIR
from ..api.kandilli import fetch_daily_quakes


def crawl_historical_data(start_year: int = 2004, end_year: int = 2026):
    """
    Crawls annual seismic data from Kandilli API and saves them into data/raw/yearly/marmara_{year}.csv.
    """
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    start_date = datetime(start_year, 1, 1)
    end_date = datetime(end_year, 1, 1)
    total_days = (end_date - start_date).days

    print(f"Starting Historical Seismic Crawler ({start_year} - {end_year})")
    print(f"Total days to scan: {total_days}")

    current_year_events = []
    active_year = start_year
    current = start_date

    with tqdm(total=total_days, desc="Scanning", unit="day") as pbar:
        while current < end_date:
            day_str = current.strftime("%Y-%m-%d")
            quakes, raw_total = fetch_daily_quakes(day_str)
            current_year_events.extend(quakes)

            if len(quakes) > 20:
                pbar.write(f"{day_str}: National {raw_total} -> Marmara {len(quakes)} collected.")

            next_day = current + timedelta(days=1)

            if next_day.year != active_year or next_day >= end_date:
                if current_year_events:
                    df_year = pd.DataFrame(current_year_events)
                    df_year["date"] = pd.to_datetime(df_year["date"])
                    df_year = df_year.sort_values("date").reset_index(drop=True)

                    filename = DATA_RAW_DIR / f"marmara_{active_year}.csv"
                    df_year.to_csv(filename, index=False)
                    pbar.write(f"Saved {active_year}: {len(df_year)} events -> {filename}")

                current_year_events = []
                active_year = next_day.year

            current = next_day
            pbar.update(1)
            time.sleep(API_DELAY_SECONDS)

    print("\nHistorical crawl completed successfully!")


if __name__ == "__main__":
    crawl_historical_data(2004, 2026)
