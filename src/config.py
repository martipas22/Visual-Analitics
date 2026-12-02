"""Paths and settings shared by all the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

DATASET_CSV = PROCESSED_DIR / "player_seasons.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "predictions.csv"   # also the Tableau data source
SHAP_CSV = PROCESSED_DIR / "shap_values.csv"          # test season only
METRICS_JSON = MODELS_DIR / "metrics.json"
MODEL_FILE = MODELS_DIR / "model.joblib"

TOP5_LEAGUES = {
    "GB1": "Premier League",
    "ES1": "LaLiga",
    "IT1": "Serie A",
    "L1": "Bundesliga",
    "FR1": "Ligue 1",
}
FIRST_SEASON = 2015      # 2015 means 2015/16
MIN_MINUTES = 90

NUMERIC_FEATURES = [
    "age",
    "height_in_cm",
    "games",
    "minutes",
    "minutes_share",
    "goals",
    "assists",
    "goals_per90",
    "assists_per90",
    "yellow_cards",
    "red_cards",
    "club_prev_mean_value_m",
]
CATEGORICAL_FEATURES = ["position", "sub_position", "foot", "league"]
OPTIONAL_FEATURES = ["prev_value_m"]   # only used with --with-prev-value
TARGET = "market_value_m"              # millions of euros

RANDOM_STATE = 42
