# What makes a footballer worth €100M?

Visual Analytics final project (UPF, 2026-27), by Pau Martínez Carrión and Martí Pascual Barluenga.
The 3-page report is `reports/report.pdf`. We present from the Streamlit app: its first tab,
**Project**, tells the whole story (problem, data, method, results, answers), and the other tabs
are the live demo.

We predict a player's market value, as published by Transfermarkt, from his age, position,
league, club and league stats, and explain each prediction with SHAP. The project combines
three course components: a **trained ML model** (XGBoost), **explainability (XAI)** with SHAP
and a **Streamlit web app**.

## Questions

1. Which factors move a player's market value the most?
2. Which players are worth more or less than their stats suggest?
3. How does value change with age, and how does it differ between leagues and positions?

## Quick start

The zip already contains the processed data and the trained model, so the app runs right away:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app/app.py
```

The app opens at http://localhost:8501. To rebuild everything from the raw data:

```powershell
python run_all.py
```

It downloads the five raw CSVs (about 60 MB, see "Data source"), builds the dataset, trains
and compares the models and computes SHAP, in about two minutes.

## How to run it (step by step)

The commands are for Windows PowerShell (or the terminal inside VS Code), run from the project
folder. On macOS or Linux only step 2 changes.

1. **Python.** You need Python 3.12 or 3.13, 64-bit. `py -0p` lists the versions installed. If
   there is none, install Python 3.12 from https://www.python.org/downloads/ and tick
   "Add python.exe to PATH".
2. **Virtual environment** (first time only): `py -3.12 -m venv .venv`, then `.venv\Scripts\activate`.
   The prompt now starts with `(.venv)`. On macOS/Linux: `python3 -m venv .venv` and
   `source .venv/bin/activate`. If PowerShell says that running scripts is disabled, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and activate again.
3. **Packages** (first time only): `pip install -r requirements.txt`. It takes a few minutes.
   The versions are pinned because the saved model needs the same scikit-learn and xgboost.
4. **Pipeline** (optional, the results are already included): `python run_all.py`.
5. **App:** `python -m streamlit run app/app.py`. Stop it with Ctrl+C.
6. **Notebooks** (optional): open `notebooks/01_eda.ipynb` and `notebooks/02_model_xai.ipynb`
   in VS Code with the `.venv` kernel, or run `python -m jupyter notebook notebooks`. They are
   saved with their outputs, so they can also be read without running them.

| Message | What to do |
|---|---|
| Running scripts is disabled / `Activate.ps1` cannot be loaded | Run the `Set-ExecutionPolicy` line from step 2 |
| `No module named ...` | The environment is not active or step 3 did not finish |
| `'streamlit' is not recognized` | Use `python -m streamlit run app/app.py` |
| `Missing data/raw/...` or `HTTP Error 403` | Download the CSVs by hand from Kaggle (see "Data source") |
| The app says "Run the pipeline first" | Run `python run_all.py` |

## Project structure

```
app/app.py               Streamlit app: project story, player lookup, bargain finder, model, market overview
src/config.py            paths, leagues, features and labels shared by all scripts
src/download_data.py     downloads the five raw CSVs into data/raw
src/build_dataset.py     raw CSVs -> one row per player and season
src/train.py             baseline, Ridge, Random Forest and XGBoost; picks the best by cross-validation
src/explain.py           SHAP values and figures for the test season
run_all.py               runs the four scripts above in order
notebooks/01_eda.ipynb   exploratory analysis and Figure 1 of the report
notebooks/02_model_xai.ipynb  model results, SHAP and Figure 2 of the report
data/processed/          dataset, predictions and SHAP values (read by the app)
models/                  trained model and metrics
reports/report.pdf       final 3-page report
reports/figures/         figures of the report and the app (made by the notebooks and src/explain.py)
```

## Method

- **Scope.** Premier League, LaLiga, Serie A, Bundesliga and Ligue 1, 2015/16 to 2025/26, players
  with at least 90 league minutes: 25,577 player-seasons from 7,369 players. Stats are summed
  over each player's league games, and his league comes from those games (not from the club's
  current league, which would count relegated clubs as top-5 clubs).
- **Target.** The last market value published between January and June of each season, in
  millions of euros. Values are very skewed, so the models learn `log(1 + value)`.
- **Features.** Age, height, foot, position, detailed position, league, games, minutes, share of
  the club's minutes, goals, assists, goals and assists per 90, cards, and club strength (average
  value of the player's teammates before the season, the player himself left out).
- **Validation.** 2025/26 is the test set. The model is chosen by 5-fold GroupKFold
  cross-validation on the earlier seasons, grouped by player; the test season is used once.
  A player is undervalued or overvalued when the prediction is more than 30% away from his value.
- **Results.** XGBoost: MAE 4.5 M€ and R² 0.78 on the test season, against 10.8 M€ for a
  baseline that predicts the median of the player's position and age group.
- **XAI.** SHAP (TreeExplainer) splits each prediction into one contribution per feature.

## Data source

Football Data from Transfermarkt, published by dcaribou on Kaggle
(https://www.kaggle.com/datasets/davidcariboo/player-scores) and GitHub
(https://github.com/dcaribou/transfermarkt-datasets). `src/download_data.py` fetches the same
files from the dataset's public copy. If that copy refuses the download, get them from Kaggle
(free account, Download button) and put `players.csv`, `player_valuations.csv`,
`appearances.csv`, `games.csv` and `clubs.csv` in `data/raw/`; `run_all.py` then skips the
download. None of this is needed to run the app: the processed data is already included. The dataset stopped
updating in July 2026 (last valuation 12 June 2026), so 2025/26 is the last complete season.
