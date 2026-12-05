"""Paths and settings shared by all the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

DATASET_CSV = PROCESSED_DIR / "player_seasons.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "predictions.csv"   # read by the app
SHAP_CSV = PROCESSED_DIR / "shap_values.csv"          # test season only
METRICS_JSON = MODELS_DIR / "metrics.json"
MODEL_FILE = MODELS_DIR / "model.joblib"

# Public copy of the Kaggle dataset "Football Data from Transfermarkt" (dcaribou)
RAW_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{name}.csv.gz"
RAW_TABLES = ["players", "player_valuations", "appearances", "games", "clubs"]

TOP5_LEAGUES = {
    "GB1": "Premier League",
    "ES1": "LaLiga",
    "IT1": "Serie A",
    "L1": "Bundesliga",
    "FR1": "Ligue 1",
}
FIRST_SEASON = 2015      # 2015 means 2015/16
MIN_MINUTES = 90         # league minutes in the season
VERDICT_THRESHOLD = 30   # % gap between predicted and real value to call a player under/overvalued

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
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "market_value_m"              # millions of euros

FEATURE_LABELS = {
    "age": "Age", "height_in_cm": "Height (cm)", "games": "League games", "minutes": "League minutes",
    "minutes_share": "Share of club minutes", "goals": "Goals", "assists": "Assists",
    "goals_per90": "Goals per 90'", "assists_per90": "Assists per 90'", "yellow_cards": "Yellow cards",
    "red_cards": "Red cards", "club_prev_mean_value_m": "Teammates' value (avg, M€)",
    "position": "Position", "sub_position": "Detailed position", "foot": "Preferred foot", "league": "League",
}

RANDOM_STATE = 42
