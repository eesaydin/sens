"""Shared paths and region bounds. The legacy line also reads its model settings from here."""

from pathlib import Path

# --- Project Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw" / "yearly"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
MASTER_DATASET_PATH = DATA_PROCESSED_DIR / "marmara_master.csv"

# Pre-processed Numpy Arrays
X_LSTM_PATH = DATA_PROCESSED_DIR / "X_lstm.npy"
Y_LSTM_PATH = DATA_PROCESSED_DIR / "y_lstm.npy"
X_GRID_PATH = DATA_PROCESSED_DIR / "X_grid.npy"
Y_GRID_PATH = DATA_PROCESSED_DIR / "y_grid.npy"

# Model Checkpoints & Scalers
MODELS_DIR = BASE_DIR / "models"
LSTM_MODEL_PATH = MODELS_DIR / "lstm_model.keras"
LSTM_SCALER_PATH = MODELS_DIR / "lstm_scaler.pkl"
CONVLSTM_MODEL_PATH = MODELS_DIR / "convlstm_model.keras"
CONVLSTM_V5_MODEL_PATH = MODELS_DIR / "convlstm_v5.keras"

# Output Reports & Visualizations
REPORTS_DIR = BASE_DIR / "reports"
HEATMAP_HTML_PATH = REPORTS_DIR / "risk_map.html"

# --- Geographic Bounding Box (Expanded Marmara Region) ---
MIN_LAT = 39.0
MAX_LAT = 42.0
MIN_LON = 25.0
MAX_LON = 31.5

# Spatial Grid Configuration (for ConvLSTM Spatio-Temporal Models)
GRID_MIN_LAT = 39.0
GRID_MAX_LAT = 42.0
GRID_MIN_LON = 26.0
GRID_MAX_LON = 32.0
GRID_STEP = 0.2

# Focused Epicenter Grid (for V5 Spatial Model)
FOCUS_MIN_LAT = 40.0
FOCUS_MAX_LAT = 41.5
FOCUS_MIN_LON = 26.0
FOCUS_MAX_LON = 29.0
FOCUS_GRID_STEP = 0.1

# --- Modeling & Forecasting Parameters ---
LOOKBACK_WINDOW = 30  # Sequence length (30 preceding days)
FORECAST_HORIZON = 7  # Prediction window (next 7 days)
LSTM_TARGET_MAGNITUDE = 4.0  # Regional event threshold (M >= 4.0)
GRID_TARGET_MAGNITUDE = 3.5  # Cell event threshold (M >= 3.5)
DEFAULT_RISK_THRESHOLD = 0.60

LSTM_FEATURE_COLUMNS = [
    "count_micro",
    "count_small",
    "count_mid",
    "max_mag",
    "total_energy",
    "lat_std",
    "lon_std",
]

# --- Kandilli Observatory API Settings ---
KANDILLI_ARCHIVE_URL = "https://api.orhanaydogdu.com.tr/deprem/kandilli/archive"
KANDILLI_LIVE_URL = "https://api.orhanaydogdu.com.tr/deprem/kandilli/live"
API_BATCH_LIMIT = 100  # Maximum reliable batch size supported by API
API_TIMEOUT = 15
API_DELAY_SECONDS = 0.2
