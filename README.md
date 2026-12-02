# What makes a footballer worth €100M?

Visual Analytics final project (UPF, 2026-27). Pau Martínez Carrión and Martí Pascual Barluenga.

We predict a player's market value, as published by Transfermarkt, from his age, position,
league, club and match stats, and explain each prediction with SHAP. The project covers the
four course components: a trained ML model, explainability (XAI), a Streamlit app and a
Tableau story.

## Questions

1. Which factors move a player's market value the most?
2. Which players are worth more or less than their stats suggest?
3. How does value change with age, and how does it differ between leagues and positions?

## How to run it

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Put the Kaggle CSVs in data/raw (see data/raw/README.md)
# 2. Build the dataset, train the models and compute SHAP values
python run_all.py
# 3. Open the app
streamlit run app/app.py
```

The delivered .zip already contains `data/processed/` and `models/`, so step 2 can be skipped
and the app opens directly.

## Project structure

```
app/app.py               Streamlit app (player lookup, bargain finder, model, market overview)
src/config.py            paths, league scope, feature lists
src/build_dataset.py     raw CSVs -> one row per player and season
src/train.py             baseline, Ridge, Random Forest and XGBoost; picks the best by MAE
src/explain.py           SHAP values and figures for the test season
notebooks/               EDA and model/XAI walkthrough used for the report
tableau/                 Tableau workbook and the CSV it reads
reports/                 report draft, final PDF and figures
docs/PLAN.md             work plan and task split (in Spanish)
```

## Method in short

- **Scope**: Premier League, LaLiga, Serie A, Bundesliga and Ligue 1, seasons 2015/16 onwards,
  players with at least 90 minutes in the season.
- **Target**: the last market value published between January and June of the season, in
  millions of euros. The model learns `log(1 + value)` because values are very skewed.
- **Features**: age, height, foot, position, league, games, minutes, share of club minutes,
  goals, assists, goals and assists per 90 minutes, cards, and the average value of the club's
  squad before the season.
- **Validation**: the last season is the test set; the model never sees it during training.
  For earlier seasons we use 5-fold GroupKFold grouped by player, so nobody is predicted by a
  model that saw him. These out-of-sample predictions are the ones we use to call a player
  over- or undervalued (more than 30% away from the prediction).
- **Metrics**: MAE (average error in millions of euros) and R² (share of the variation between
  players that the model explains), compared with a baseline that predicts the median value
  for the player's position and age group.
- **Explainability**: SHAP (SHapley Additive exPlanations) splits each prediction into the
  contribution of every feature. One-hot columns are added back together so "league" has one
  contribution, not five.

## Design decisions worth discussing

- `highest_market_value_in_eur` from `players.csv` is never used: it contains the answer.
- Last season's value (`--with-prev-value`) makes the model much more accurate, but then it
  mostly says "you are worth what you were worth last year". We report both versions.
- The club strength feature uses values from *before* the season, so no information from the
  future leaks into the prediction.

## Data source

Football Data from Transfermarkt, published by dcaribou on Kaggle and GitHub:
https://www.kaggle.com/datasets/davidcariboo/player-scores
