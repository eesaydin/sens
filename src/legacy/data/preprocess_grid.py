from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ...config import (
    DATA_PROCESSED_DIR,
    FORECAST_HORIZON,
    GRID_MAX_LAT,
    GRID_MAX_LON,
    GRID_MIN_LAT,
    GRID_MIN_LON,
    GRID_STEP,
    GRID_TARGET_MAGNITUDE,
    LOOKBACK_WINDOW,
    MASTER_DATASET_PATH,
    X_GRID_PATH,
    Y_GRID_PATH,
)
from .merger import standardize_columns


def preprocess_grid_dataset(
    dataset_path: Path = MASTER_DATASET_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Discretizes the Marmara region into a 2D spatial grid (lat/lon bins) over daily timesteps.
    Constructs a spatio-temporal tensor (Samples, 30 days, n_lat, n_lon, 3 channels)
    and target risk maps (M >= 3.5 in the next 7 days).
    """
    print(f"Building ConvLSTM Spatio-Temporal Grid Dataset from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Master dataset not found: {dataset_path}")

    df = standardize_columns(pd.read_csv(dataset_path))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    start_date = df["date"].min().floor("D")
    end_date = df["date"].max().floor("D")
    all_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(all_dates)

    print(f"Timeline: {start_date.date()} to {end_date.date()} ({n_days} days)")

    # Spatial Binning
    lat_bins = np.arange(GRID_MIN_LAT, GRID_MAX_LAT + GRID_STEP, GRID_STEP)
    lon_bins = np.arange(GRID_MIN_LON, GRID_MAX_LON + GRID_STEP, GRID_STEP)

    n_lat = len(lat_bins) - 1
    n_lon = len(lon_bins) - 1
    print(f"Grid Dimensions: {n_lat} x {n_lon}")

    # Initialize 4D Tensor: (Days x Lat x Lon x 3 Channels)
    tensor = np.zeros((n_days, n_lat, n_lon, 3), dtype=np.float32)

    df["day_index"] = (df["date"] - start_date).dt.days
    df["lat_idx"] = pd.cut(df["latitude"], bins=lat_bins, labels=False, include_lowest=True)
    df["lon_idx"] = pd.cut(df["longitude"], bins=lon_bins, labels=False, include_lowest=True)

    df_grid = df.dropna(subset=["lat_idx", "lon_idx"]).copy()
    df_grid["lat_idx"] = df_grid["lat_idx"].astype(int)
    df_grid["lon_idx"] = df_grid["lon_idx"].astype(int)
    df_grid["energy"] = np.power(10, 4.8 + 1.5 * df_grid["magnitude"])

    grouped = df_grid.groupby(["day_index", "lat_idx", "lon_idx"])
    agg_df = grouped.agg({"magnitude": ["count", "max"], "energy": "sum"})
    agg_df.columns = ["count", "max_mag", "total_energy"]
    agg_df = agg_df.reset_index()

    for row in tqdm(agg_df.itertuples(), total=len(agg_df), desc="Populating spatial grid"):
        d, lat, lon = row.day_index, row.lat_idx, row.lon_idx
        if d >= n_days:
            continue
        tensor[d, lat, lon, 0] = row.count
        tensor[d, lat, lon, 1] = row.max_mag
        tensor[d, lat, lon, 2] = row.total_energy

    # Target Generation: Maximum magnitude in cell over next 7 days >= GRID_TARGET_MAGNITUDE
    print("Computing forward prediction targets...")
    targets = np.zeros((n_days, n_lat, n_lon, 1), dtype=np.float32)
    mag_channel = tensor[:, :, :, 1]

    for t in tqdm(range(n_days - FORECAST_HORIZON), desc="Forward target labeling"):
        future_window = mag_channel[t + 1 : t + 1 + FORECAST_HORIZON, :, :]
        future_max = np.max(future_window, axis=0)
        targets[t, :, :, 0] = (future_max >= GRID_TARGET_MAGNITUDE).astype(np.float32)

    # Sliding Window Extraction
    valid_indices = range(LOOKBACK_WINDOW, n_days - FORECAST_HORIZON)
    print(f"Constructing temporal sliding windows ({len(valid_indices)} samples)...")

    X_list, y_list = [], []
    for i in tqdm(valid_indices, desc="Sliding window"):
        X_list.append(tensor[i - LOOKBACK_WINDOW : i])
        y_list.append(targets[i])

    X_grid = np.array(X_list, dtype=np.float32)
    y_grid = np.array(y_list, dtype=np.float32)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(X_GRID_PATH, X_grid)
    np.save(Y_GRID_PATH, y_grid)

    print(
        f"Files saved:\n - {X_GRID_PATH} (Shape: {X_grid.shape})\n - {Y_GRID_PATH} (Shape: {y_grid.shape})"
    )
    return X_grid, y_grid


if __name__ == "__main__":
    preprocess_grid_dataset()
