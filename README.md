# What makes a footballer worth €100M?

Visual Analytics final project (UPF, 2026-27), by Pau Martínez Carrión and Martí Pascual Barluenga.
The full report is in `reports/report.pdf`.

We predict a player's market value, as published by Transfermarkt, from his age, position,
league, club and match stats. Then we explain each prediction with SHAP, so you can see what
pushes a player's value up or down. The project has the four parts the course asks for: an ML
model, explainability (XAI), a Streamlit app and a Tableau story.

## Questions

1. Which factors move a player's market value the most?
2. Which players are worth more or less than their stats suggest?
3. How does value change with age, and how does it differ between leagues and positions?

## How to run it (step by step)

The commands are for Windows PowerShell (or the terminal inside VS Code). Run them one at a
time from the project folder. On macOS or Linux, only step 3 changes.

### 1. Check your Python

You need Python 3.10 to 3.13, **64-bit**. List the versions installed on your computer:

```powershell
py -0p
```

Pick a line that says 3.10, 3.11, 3.12 or 3.13 and does not end in `-32`. If there is none,
install Python 3.13 from https://www.python.org/downloads/ ("Windows installer (64-bit)") and
tick "Add python.exe to PATH". A 32-bit Python will not work: it cannot install the packages
and runs out of memory with the data.

### 2. Open a terminal in the project folder

In VS Code: File > Open Folder, choose `Visual-Analitics`, then Terminal > New Terminal.
Or in PowerShell:

```powershell
cd C:\path\to\Visual-Analitics
```

### 3. Create and activate the virtual environment (first time only)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
```

Change `3.13` for the version you chose in step 1. It worked if the line now starts with
`(.venv)`. On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

If PowerShell says that running scripts is disabled, run this once, answer `S` (or `Y`) and
activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 4. Install the packages (first time only)

```powershell
pip install -r requirements.txt
```

It takes 5 to 10 minutes on Windows and can look stuck on "Installing collected packages".
Wait until you see `Successfully installed ...`.

### 5. Download the data (first time only)

Go to https://www.kaggle.com/datasets/davidcariboo/player-scores, sign in (a free account is
enough), click Download and unzip the CSV files straight into `data\raw`. Check it:

```powershell
dir data\raw
```

You should see `players.csv`, `appearances.csv`, `player_valuations.csv`, `games.csv` and
`clubs.csv`. If you got the project as a .zip that already includes `data\processed` and
`models`, skip this step and step 6.

### 6. Run the pipeline

```powershell
python run_all.py
```

It builds the dataset, trains the models and computes the SHAP values in a few minutes. At
the end it prints the error of each model and the line `Done.`

### 7. Open the app

```powershell
python -m streamlit run app/app.py
```

The app opens in the browser at http://localhost:8501. If it asks for an email the first
time, press Enter to skip it. To stop the app, press Ctrl+C in the terminal.

### Next time

You only need to open the terminal in the project folder and run:

```powershell
.venv\Scripts\activate
python -m streamlit run app/app.py
```

### Notebooks (optional)

Open `notebooks/01_eda.ipynb` and `notebooks/02_model_xai.ipynb` in VS Code and choose the
`.venv` kernel, or run `python -m jupyter notebook notebooks`.

### If something fails

| Message | What to do |
|---|---|
| `No se puede cargar el archivo ... Activate.ps1` / running scripts is disabled | Run the `Set-ExecutionPolicy` line from step 3 |
| `No module named 'numpy'` (or any other package) | The environment is not active or step 4 did not finish. Activate it and run step 4 again |
| `Python38-32` or another `-32` path in an error | You are on a 32-bit Python. Delete the `.venv` folder and redo step 3 with a 64-bit version |
| `'streamlit' is not recognized` | Use `python -m streamlit run app/app.py` |
| `Missing data/raw/players.csv` | The CSVs are not in `data\raw` (step 5) |
| The app says "Run the pipeline first" | Run step 6 |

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
reports/                 report.pdf (final report), outline and figures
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

The dataset stopped updating in July 2026: the last market values are from 12 June 2026 and
the 2026/27 season is not included. That is why 2025/26 is the test season.
