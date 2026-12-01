import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from ...config import (
    CONVLSTM_V5_MODEL_PATH,
    FOCUS_GRID_STEP,
    FOCUS_MAX_LAT,
    FOCUS_MAX_LON,
    FOCUS_MIN_LAT,
    FOCUS_MIN_LON,
)
from ..api.kandilli import fetch_date_range_quakes
from ..inference.predict_grid import focal_loss, normalize_grid_features

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def run_hindcast_simulation(
    target_event_date: datetime = datetime(2025, 4, 23), threshold: float = 0.40
):
    """
    Backtesting / Hindcasting simulation for a known historical seismic event.
    Simulates running the model the evening prior to evaluate whether an alarm was triggered.
    """
    analysis_date = target_event_date - timedelta(days=1)

    print("EXECUTING HISTORICAL BACKTEST SIMULATION...")
    print(f"Simulation Date: {analysis_date.strftime('%Y-%m-%d')}")
    print(f"Target Event Date: {target_event_date.strftime('%Y-%m-%d')}")

    if not CONVLSTM_V5_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {CONVLSTM_V5_MODEL_PATH}")

    model = load_model(CONVLSTM_V5_MODEL_PATH, custom_objects={"loss_fn": focal_loss})
    print("ConvLSTM V5 model loaded.")

    start_date = analysis_date - timedelta(days=35)
    print(
        f"Fetching historical window: {start_date.strftime('%Y-%m-%d')} to {analysis_date.strftime('%Y-%m-%d')}"
    )

    df = fetch_date_range_quakes(start_date, analysis_date, show_progress=True)
    if df.empty:
        raise ValueError("Could not retrieve seismic data for the backtest window.")

    print(f"Retrieved {len(df)} seismic records.")

    lat_bins = np.arange(FOCUS_MIN_LAT, FOCUS_MAX_LAT + FOCUS_GRID_STEP, FOCUS_GRID_STEP)
    lon_bins = np.arange(FOCUS_MIN_LON, FOCUS_MAX_LON + FOCUS_GRID_STEP, FOCUS_GRID_STEP)

    n_lat = len(lat_bins) - 1
    n_lon = len(lon_bins) - 1
    n_days = 30
    n_features = 3

    df["date"] = pd.to_datetime(df["date"])
    df["energy"] = 10 ** (4.8 + 1.5 * df["magnitude"])

    window_end = pd.Timestamp(analysis_date).normalize()
    window_start = window_end - timedelta(days=n_days - 1)

    daily_input = np.zeros((1, n_days, n_lat, n_lon, n_features), dtype=np.float32)

    for d in range(n_days):
        day_start = window_start + timedelta(days=d)
        day_end = day_start + timedelta(days=1)
        daily_events = df[(df["date"] >= day_start) & (df["date"] < day_end)]

        if len(daily_events) > 0:
            counts, _, _ = np.histogram2d(
                daily_events["latitude"], daily_events["longitude"], bins=[lat_bins, lon_bins]
            )
            daily_input[0, d, :, :, 0] = counts

            for _, event in daily_events.iterrows():
                lat_idx = int((event["latitude"] - FOCUS_MIN_LAT) / FOCUS_GRID_STEP)
                lon_idx = int((event["longitude"] - FOCUS_MIN_LON) / FOCUS_GRID_STEP)

                if 0 <= lat_idx < n_lat and 0 <= lon_idx < n_lon:
                    if event["magnitude"] > daily_input[0, d, lat_idx, lon_idx, 1]:
                        daily_input[0, d, lat_idx, lon_idx, 1] = event["magnitude"]
                    daily_input[0, d, lat_idx, lon_idx, 2] += event["energy"]

    norm_input = normalize_grid_features(daily_input)
    heatmap = model.predict(norm_input, verbose=0)[0, :, :, 0]

    max_risk = float(np.max(heatmap))
    avg_risk = float(np.mean(heatmap))
    is_alert = max_risk > threshold

    print("\n" + "=" * 52)
    print("BACKTEST SIMULATION RESULTS")
    print("=" * 52)
    print(f"Target Earthquake Date     : {target_event_date.strftime('%Y-%m-%d')}")
    print(f"Simulated Max Probability   : {max_risk * 100:.2f}%")
    print(f"Regional Average Risk       : {avg_risk * 100:.4f}%")
    print(f"Threshold Used              : {threshold * 100:.0f}%")
    print("-" * 52)

    if is_alert:
        print("SUCCESS: Model successfully flagged this historical sequence ahead of time!")
    else:
        print("MISSED: Model probability remained below the alert threshold.")
    print("=" * 52 + "\n")

    return {"max_risk": max_risk, "avg_risk": avg_risk, "is_alert": is_alert}


def run_forward_validation(
    prediction_date: datetime,
    forecast_days: int = 7,
    lookback_days: int = 30,
    lstm_threshold: float = 0.60,
    conv_threshold: float = 0.40,
):
    """
    Validates model performance on a specified reference date:
    1. Fetches seismic data for the preceding lookback period.
    2. Runs predictions for both regional LSTM (M >= 4.0) and spatial ConvLSTM (M >= 3.5).
    3. Fetches ground-truth earthquake data from the immediate following forecast window.
    4. Compares predictions with actual events and computes classification metrics.
    """
    import joblib

    from ...config import (
        LSTM_FEATURE_COLUMNS,
        LSTM_MODEL_PATH,
        LSTM_SCALER_PATH,
    )

    pred_str = prediction_date.strftime("%Y-%m-%d")
    input_start_date = prediction_date - timedelta(days=lookback_days)
    target_end_date = prediction_date + timedelta(days=forecast_days)
    input_start_str = input_start_date.strftime("%Y-%m-%d")
    target_end_str = target_end_date.strftime("%Y-%m-%d")

    print("\n" + "=" * 65)
    print("OUT-OF-SAMPLE HISTORICAL VALIDATION")
    print("=" * 65)
    print(f"Prediction Reference Date : {pred_str}")
    print(f"Input Lookback Window     : {input_start_str} to {pred_str} ({lookback_days} days)")
    print(f"Ground Truth Window       : {pred_str} to {target_end_str} ({forecast_days} days)\n")

    def _fetch_window(s_str: str, e_str: str) -> pd.DataFrame:
        s_dt = datetime.strptime(s_str, "%Y-%m-%d")
        e_dt = datetime.strptime(e_str, "%Y-%m-%d")
        return fetch_date_range_quakes(s_dt, e_dt)

    print("Step 1: Retrieving input lookback seismicity...")
    input_df = _fetch_window(input_start_str, pred_str)
    print(f"   -> Found {len(input_df)} earthquakes in the lookback window.")

    if input_df.empty:
        raise ValueError("Could not retrieve input seismic data.")

    # 1. 1D LSTM Prediction
    input_df["energy"] = 10 ** (4.8 + 1.5 * input_df["magnitude"])
    input_indexed = input_df.set_index("date")

    daily = pd.DataFrame()
    daily["count_micro"] = input_indexed[input_indexed["magnitude"] < 2.0].resample("D").size()
    daily["count_small"] = (
        input_indexed[(input_indexed["magnitude"] >= 2.0) & (input_indexed["magnitude"] < 3.0)]
        .resample("D")
        .size()
    )
    daily["count_mid"] = input_indexed[input_indexed["magnitude"] >= 3.0].resample("D").size()
    daily["max_mag"] = input_indexed["magnitude"].resample("D").max().fillna(0.0)
    daily["total_energy"] = input_indexed["energy"].resample("D").sum().fillna(0.0)
    daily["lat_std"] = input_indexed["latitude"].resample("D").std().fillna(-1.0)
    daily["lon_std"] = input_indexed["longitude"].resample("D").std().fillna(-1.0)
    daily = daily.fillna(0.0)

    recent_30 = daily.tail(30)
    if len(recent_30) < 30:
        zeros = pd.DataFrame(0.0, index=range(30 - len(recent_30)), columns=LSTM_FEATURE_COLUMNS)
        seq_values = np.concatenate([zeros.values, recent_30[LSTM_FEATURE_COLUMNS].values])
    else:
        seq_values = recent_30[LSTM_FEATURE_COLUMNS].values

    scaler = joblib.load(LSTM_SCALER_PATH)
    lstm_model = load_model(LSTM_MODEL_PATH)
    scaled_seq = scaler.transform(seq_values)
    lstm_input = np.expand_dims(scaled_seq, axis=0)
    lstm_prob = float(lstm_model.predict(lstm_input, verbose=0)[0][0])
    lstm_alert = lstm_prob >= lstm_threshold

    # 2. 2D ConvLSTM Prediction
    lat_bins = np.arange(FOCUS_MIN_LAT, FOCUS_MAX_LAT + FOCUS_GRID_STEP, FOCUS_GRID_STEP)
    lon_bins = np.arange(FOCUS_MIN_LON, FOCUS_MAX_LON + FOCUS_GRID_STEP, FOCUS_GRID_STEP)
    n_lat = len(lat_bins) - 1
    n_lon = len(lon_bins) - 1

    grid_input = np.zeros((1, 30, n_lat, n_lon, 3), dtype=np.float32)
    start_dt = prediction_date - timedelta(days=30)

    for d in range(30):
        d_start = start_dt + timedelta(days=d)
        d_end = d_start + timedelta(days=1)
        sub = input_df[(input_df["date"] >= d_start) & (input_df["date"] < d_end)]
        if len(sub) > 0:
            counts, _, _ = np.histogram2d(
                sub["latitude"], sub["longitude"], bins=[lat_bins, lon_bins]
            )
            grid_input[0, d, :, :, 0] = counts
            for _, eq in sub.iterrows():
                l_idx = int((eq["latitude"] - FOCUS_MIN_LAT) / FOCUS_GRID_STEP)
                lo_idx = int((eq["longitude"] - FOCUS_MIN_LON) / FOCUS_GRID_STEP)
                if 0 <= l_idx < n_lat and 0 <= lo_idx < n_lon:
                    if eq["magnitude"] > grid_input[0, d, l_idx, lo_idx, 1]:
                        grid_input[0, d, l_idx, lo_idx, 1] = eq["magnitude"]
                    grid_input[0, d, l_idx, lo_idx, 2] += eq["energy"]

    conv_model = load_model(CONVLSTM_V5_MODEL_PATH, custom_objects={"loss_fn": focal_loss})
    norm_grid = normalize_grid_features(grid_input)
    grid_pred = conv_model.predict(norm_grid, verbose=0)[0, :, :, 0]
    max_grid_prob = float(np.max(grid_pred))
    conv_alert = max_grid_prob >= conv_threshold

    # 3. Ground Truth Verification
    print(f"\nStep 2: Retrieving ground truth seismicity for {pred_str} to {target_end_str}...")
    actual_df = _fetch_window(pred_str, target_end_str)

    total_actual = len(actual_df)
    max_actual_mag = float(actual_df["magnitude"].max()) if total_actual > 0 else 0.0
    actual_m4 = actual_df[actual_df["magnitude"] >= 4.0]
    actual_m35 = actual_df[actual_df["magnitude"] >= 3.5]
    had_m4 = len(actual_m4) > 0
    had_m35 = len(actual_m35) > 0

    def _outcome(pred_alert: bool, actual_occured: bool) -> str:
        if pred_alert and actual_occured:
            return "TRUE POSITIVE (Correct Alarm Triggered)"
        elif not pred_alert and not actual_occured:
            return "TRUE NEGATIVE (Correct Quiet Assessment)"
        elif pred_alert and not actual_occured:
            return "FALSE POSITIVE (False Alarm)"
        else:
            return "FALSE NEGATIVE (Missed Event)"

    print("\n" + "=" * 65)
    print("MODEL PREDICTION VS GROUND TRUTH SCORECARD")
    print("=" * 65)
    print(f"Prediction Reference Date  : {pred_str}")
    print(f"Evaluation Window Tested   : {pred_str} to {target_end_str}")
    print("-" * 65)
    print("1. REGIONAL 1D LSTM (Target: M >= 4.0)")
    print(
        f"   - Predicted Risk           : {lstm_prob * 100:.2f}% (Threshold: {lstm_threshold * 100:.0f}%)"
    )
    print(
        f"   - Model Decision           : {'ALARM (M >= 4.0 Expected)' if lstm_alert else 'NORMAL (M < 4.0 Expected)'}"
    )
    print(
        f"   - Ground Truth (M >= 4.0)  : {'YES (Earthquake Occurred)' if had_m4 else 'NO (No M4+ Event)'}"
    )
    print(f"   - Outcome                  : {_outcome(lstm_alert, had_m4)}")
    print("-" * 65)
    print("2. SPATIAL 2D CONVLSTM (Target: M >= 3.5)")
    print(
        f"   - Peak Cell Probability    : {max_grid_prob * 100:.2f}% (Threshold: {conv_threshold * 100:.0f}%)"
    )
    print(
        f"   - Model Decision           : {'ALARM (M >= 3.5 Expected)' if conv_alert else 'NORMAL (M < 3.5 Expected)'}"
    )
    print(
        f"   - Ground Truth (M >= 3.5)  : {'YES (M3.5+ Occurred)' if had_m35 else 'NO (No M3.5+ Event)'}"
    )
    print(f"   - Outcome                  : {_outcome(conv_alert, had_m35)}")
    print("-" * 65)
    print("ACTUAL GROUND TRUTH SEISMICITY IN THAT WINDOW:")
    print(f"   - Total Events Recorded    : {total_actual}")
    print(f"   - Maximum Observed Mag     : M{max_actual_mag:.2f}")
    print(f"   - Events with M >= 4.0     : {len(actual_m4)}")
    print(f"   - Events with M >= 3.5     : {len(actual_m35)}")
    if total_actual > 0:
        top_events = actual_df.sort_values("magnitude", ascending=False).head(3)
        print("   - Largest Events:")
        for _, q in top_events.iterrows():
            loc = q.get("location", "Marmara")
            depth = q.get("depth", 0.0)
            print(
                f"     * {q['date'].strftime('%Y-%m-%d %H:%M')} | M{q['magnitude']:.1f} | {loc} ({depth} km)"
            )
    print("=" * 65 + "\n")

    return {
        "lstm_prob": lstm_prob,
        "lstm_alert": lstm_alert,
        "had_m4": had_m4,
        "max_grid_prob": max_grid_prob,
        "conv_alert": conv_alert,
        "had_m35": had_m35,
        "total_actual": total_actual,
        "max_actual_mag": max_actual_mag,
    }


if __name__ == "__main__":
    run_hindcast_simulation()
