# Tableau story

Use `data/processed/predictions.csv` as the data source (it appears after `python run_all.py`).
Each row is a player in a season, with his real value, the predicted value, the difference and
a verdict: `undervalued`, `fair` or `overvalued`. Filter `split = test` to show only the season
the model never saw.

Save the workbook here as `story.twbx`. The packaged format carries the data with it, so it opens
on any computer. If you want a link for the slides, publish it on Tableau Public.

## Story in five points

1. How the market has grown: average and total value per season, one line per league.
2. The effect of age: average value by age, one line per position. Check at which age the value
   peaks and how fast it drops after 30.
3. What each league pays: box plot of value by league in the last season.
4. What the model looks at: global SHAP importance (from `data/processed/shap_values.csv` or the
   PNG in `reports/figures`), with one line explaining what SHAP is.
5. The bargains: scatter of real vs predicted value for the test season, coloured by verdict,
   with the ten most undervalued players labelled.

Tableau Desktop is free for students: https://www.tableau.com/academic/students
Tableau Public: https://public.tableau.com
