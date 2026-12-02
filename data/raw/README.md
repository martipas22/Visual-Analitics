# Raw data

Download the dataset **Football Data from Transfermarkt** and unzip the CSV files in this folder.

- Kaggle: https://www.kaggle.com/datasets/davidcariboo/player-scores
- Source code and table documentation: https://github.com/dcaribou/transfermarkt-datasets

Option A, from the browser: click "Download" on the Kaggle page and unzip here.

Option B, with the Kaggle API (needs a token in `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d davidcariboo/player-scores -p data/raw --unzip
```

The pipeline needs these files: `players.csv`, `player_valuations.csv`, `appearances.csv`,
`games.csv` and `clubs.csv`. The CSVs are ignored by git because `appearances.csv` alone has
more than a million rows.
