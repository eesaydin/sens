import glob

import pandas as pd

from ...config import DATA_PROCESSED_DIR, DATA_RAW_DIR, MASTER_DATASET_PATH


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes Turkish column names from raw Kandilli CSVs to standard English.
    """
    rename_map = {
        "tarih": "date",
        "enlem": "latitude",
        "boylam": "longitude",
        "derinlik": "depth",
        "buyukluk": "magnitude",
        "yer": "location",
    }
    return df.rename(columns=rename_map)


def merge_annual_datasets() -> pd.DataFrame:
    """
    Reads all annual CSV files from data/raw/yearly/, standardizes column names,
    sorts chronologically, removes duplicates, and saves to marmara_master.csv.
    """
    print(f"Merging annual dataset files from: {DATA_RAW_DIR}")
    annual_files = sorted(glob.glob(str(DATA_RAW_DIR / "*.csv")))

    if not annual_files:
        raise FileNotFoundError(f"No CSV files found in: {DATA_RAW_DIR}")

    print(f"Found {len(annual_files)} annual files.")

    dataframes = []
    for filepath in annual_files:
        df_year = pd.read_csv(filepath)
        df_year = standardize_columns(df_year)
        dataframes.append(df_year)

    full_df = pd.concat(dataframes, ignore_index=True)
    full_df["date"] = pd.to_datetime(full_df["date"])
    full_df = full_df.sort_values("date").reset_index(drop=True)

    # Deduplication
    initial_count = len(full_df)
    full_df = full_df.drop_duplicates(subset=["date", "latitude", "longitude", "magnitude"])
    print(f"Removed {initial_count - len(full_df)} duplicate records.")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(MASTER_DATASET_PATH, index=False)

    print("=" * 45)
    print(f"MASTER DATASET CREATED: {MASTER_DATASET_PATH}")
    print(f"Total Earthquake Count: {len(full_df)}")
    print(f"Date Range: {full_df['date'].min()} to {full_df['date'].max()}")
    print("=" * 45)

    return full_df


if __name__ == "__main__":
    merge_annual_datasets()
