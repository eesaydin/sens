from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from ...config import (
    DATA_PROCESSED_DIR,
    FORECAST_HORIZON,
    LOOKBACK_WINDOW,
    LSTM_FEATURE_COLUMNS,
    LSTM_SCALER_PATH,
    LSTM_TARGET_MAGNITUDE,
    MASTER_DATASET_PATH,
    MODELS_DIR,
    X_LSTM_PATH,
    Y_LSTM_PATH,
)
from .merger import standardize_columns


def compute_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw earthquake events into daily aggregated seismic features:
    - Micro (<2.0), Small (2.0-3.0), Mid (3.0+) event counts
    - Daily maximum magnitude
    - Cumulative seismic energy release: E = 10^(4.8 + 1.5 * M)
    - Spatial dispersion standard deviation (latitude & longitude)
    """
    df = standardize_columns(df.copy())
    df["date"] = pd.to_datetime(df["date"])
    df["energy"] = 10 ** (4.8 + 1.5 * df["magnitude"])
    df = df.set_index("date")

    daily = pd.DataFrame()
    daily["count_micro"] = df[df["magnitude"] < 2.0].resample("D").size()
    daily["count_small"] = (
        df[(df["magnitude"] >= 2.0) & (df["magnitude"] < 3.0)].resample("D").size()
    )
    daily["count_mid"] = df[df["magnitude"] >= 3.0].resample("D").size()
    daily["max_mag"] = df["magnitude"].resample("D").max().fillna(0.0)
    daily["total_energy"] = df["energy"].resample("D").sum().fillna(0.0)
    daily["lat_std"] = df["latitude"].resample("D").std().fillna(-1.0)
    daily["lon_std"] = df["longitude"].resample("D").std().fillna(-1.0)

    daily = daily.fillna(0.0)
    return daily


def preprocess_lstm_dataset(
    dataset_path: Path = MASTER_DATASET_PATH,
) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Loads the master dataset, computes 7-feature daily time-series, creates sliding windows,
    normalizes features, and persists X_lstm.npy, y_lstm.npy, and lstm_scaler.pkl.
    """
    print(f"Preparing 7-feature LSTM dataset from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Master dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    daily = compute_daily_features(df)

    # Future target label: Will any M >= 4.0 earthquake occur in the next 7 days?
    forward_indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=FORECAST_HORIZON)
    daily["future_max"] = daily["max_mag"].rolling(window=forward_indexer).max()
    daily["target"] = (daily["future_max"] >= LSTM_TARGET_MAGNITUDE).astype(int)
    daily = daily.dropna()

    print(f"Total Days Analyzed: {len(daily)}")
    print(
        f"Positive Target Days (M{LSTM_TARGET_MAGNITUDE}+): {daily['target'].sum()} ({daily['target'].mean()*100:.2f}%)"
    )

    # MinMax Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(daily[LSTM_FEATURE_COLUMNS].values)
    y_raw = daily["target"].values

    # Sliding Window Sequence Construction
    X, y = [], []
    for i in range(LOOKBACK_WINDOW, len(X_scaled)):
        X.append(X_scaled[i - LOOKBACK_WINDOW : i])
        y.append(y_raw[i])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(X_LSTM_PATH, X)
    np.save(Y_LSTM_PATH, y)
    joblib.dump(scaler, LSTM_SCALER_PATH)

    print(
        f"Files successfully written:\n - {X_LSTM_PATH} (Shape: {X.shape})\n - {Y_LSTM_PATH} (Shape: {y.shape})\n - {LSTM_SCALER_PATH}"
    )
    return X, y, scaler


if __name__ == "__main__":
    preprocess_lstm_dataset()
