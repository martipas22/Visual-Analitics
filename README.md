# What makes a footballer worth €100M?

Visual Analytics final project (UPF, 2026-27), by Pau Martínez Carrión and Martí Pascual Barluenga.

We predict a player's market value, as published by Transfermarkt, from his age, position,
league, club and match stats. Then we explain each prediction with SHAP, so you can see what
pushes a player's value up or down. The project has the four parts the course asks for: an ML
model, explainability (XAI), a Streamlit app and a Tableau story.

## Questions

1. Which factors move a player's market value the most?
2. Which players are worth more or less than their stats suggest?
3. How does value change with age, and how does it differ between leagues and positions?

## How to run it (step by step)

The commands are for Windows. On macOS or Linux, the only change is in step 3.

### 1. Install Python

You need Python 3.10 or newer. Check it with `python --version`. If you
don't have it, get it from https://www.python.org/downloads/ and tick "Add Python to PATH" in
the installer.

### 2. Open a terminal in the project folder

In VS Code: File > Open Folder, pick this folder,
then Terminal > New Terminal. Every command below runs from there.

### 3. Create and activate a virtual environment

This keeps the project's packages apart from
the rest of your computer.

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux the second line is `source .venv/bin/activate`. You know it worked when the
terminal line starts with `(.venv)`. If PowerShell says running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 4. Install the packages

```bash
pip install -r requirements.txt
```

### 5. Download the data

Go to https://www.kaggle.com/datasets/davidcariboo/player-scores,
click Download (you need a free Kaggle account) and unzip the CSV files into `data/raw`. You
should end up with `data/raw/players.csv`, `data/raw/appearances.csv` and so on. Skip this step
if you got the project as a .zip that already has `data/processed` and `models` inside.

### 6. Run the pipeline

It builds the dataset, trains the models and computes the SHAP values.
It takes a few minutes.

```bash
python run_all.py
```

At the end it prints the error of each model and saves everything in `data/processed`,
`models` and `reports/figures`.

### 7. Open the app

```bash
python -m streamlit run app/app.py
```

The browser opens at http://localhost:8501. To stop it, press Ctrl+C in the terminal.

### 8. Optional: the notebooks

Open `notebooks/01_eda.ipynb` and `notebooks/02_model_xai.ipynb`
in VS Code (choose the `.venv` kernel) or run `jupyter notebook notebooks`.

Next time you only need to activate the environment (step 3) and run step 7.

### If something fails

- `Missing data/raw/players.csv`: the CSVs are not in `data/raw` (step 5).
- `'streamlit' is not recognized` or `No module named ...`: the environment is not active
  (step 3) or the packages are not installed (step 4).
- The app says "Run the pipeline first": run step 6.

## Project structure

```
app/app.py               Streamlit app: player lookup, bargain finder, model, market overview
src/config.py            paths, leagues in scope, feature lists
src/build_dataset.py     raw CSVs -> one row per player and season
src/train.py             baseline, Ridge, Random Forest and XGBoost; keeps the one with lowest MAE
src/explain.py           SHAP values and figures for the test season
run_all.py               runs the three scripts above in order
notebooks/               EDA and model/XAI walkthrough, used for the report
tableau/                 Tableau workbook and how to build the story
reports/                 report outline, final PDF and figures
docs/PLAN.md             work plan and task split (in Spanish)
```

## Method

We keep the Premier League, LaLiga, Serie A, Bundesliga and Ligue 1 from 2015/16 on, and only
players with at least 90 minutes in the season.

The target is the last market value published between January and June of each season, in
millions of euros. Values are very skewed (a few players above 100 M€, most below 5 M€), so the
models learn `log(1 + value)`.

Features: age, height, foot, position, league, games, minutes, share of the club's minutes,
goals, assists, goals and assists per 90 minutes, cards, and the average value of the club's
squad before the season.

The last season is the test set and the model never sees it while training. For the earlier
seasons we use 5-fold GroupKFold grouped by player, so no player is predicted by a model that
saw him. We call a player undervalued or overvalued when his real value is more than 30% away
from these out-of-sample predictions.

We report MAE (average error in millions of euros) and R² (how much of the variation between
players the model explains, where 1 is perfect). A baseline that predicts the median value for
the player's position and age group gives the reference to beat.

For explainability we use SHAP (SHapley Additive exPlanations). It splits each prediction into
the contribution of every feature.

## Design decisions

- `highest_market_value_in_eur` from `players.csv` is left out because it contains the answer.
- Last season's value (`--with-prev-value`) makes the model much more accurate, but then it
  mostly says "you are worth what you were worth last year". We compare both versions.
- The club strength feature uses values from before the season, so nothing from the future
  leaks into the prediction.

## Data source

Football Data from Transfermarkt, published by dcaribou on Kaggle
(https://www.kaggle.com/datasets/davidcariboo/player-scores) and GitHub
(https://github.com/dcaribou/transfermarkt-datasets).
