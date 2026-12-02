"""Paths and settings shared by every script in the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# Files produced by the pipeline
DATASET_CSV = PROCESSED_DIR / "player_seasons.csv"      # one row per player and season
PREDICTIONS_CSV = PROCESSED_DIR / "predictions.csv"     # dataset + out-of-sample predictions (Tableau input)
SHAP_CSV = PROCESSED_DIR / "shap_values.csv"            # SHAP value per row and feature (test season)
METRICS_JSON = MODELS_DIR / "metrics.json"
MODEL_FILE = MODELS_DIR / "model.joblib"

# Scope of the study: the five big European leagues
TOP5_LEAGUES = {
    "GB1": "Premier League",
    "ES1": "LaLiga",
    "IT1": "Serie A",
    "L1": "Bundesliga",
    "FR1": "Ligue 1",
}
FIRST_SEASON = 2015      # season 2015 = 2015/16
MIN_MINUTES = 90         # drop players who barely played

# Features used by the model. prev_value_m is optional (see README, "Design decisions").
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
OPTIONAL_FEATURES = ["prev_value_m"]
TARGET = "market_value_m"   # market value in millions of euros

RANDOM_STATE = 42
