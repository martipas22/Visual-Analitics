# Raw data

The five CSVs of **Football Data from Transfermarkt** go here: `players.csv`,
`player_valuations.csv`, `appearances.csv`, `games.csv` and `clubs.csv`.

Easiest: `python src/download_data.py` (or `python run_all.py`) downloads them from the
dataset's public copy, about 60 MB compressed.

Or by hand from Kaggle (free account): https://www.kaggle.com/datasets/davidcariboo/player-scores,
click Download and unzip the CSVs here. Table documentation:
https://github.com/dcaribou/transfermarkt-datasets

The CSVs are ignored by git because `appearances.csv` alone is about 200 MB.
