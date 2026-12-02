# Tableau story

Data source: `data/processed/predictions.csv` (created by `python run_all.py`). It has one row per
player and season with the real value, the predicted value, the difference and the verdict
(`undervalued`, `fair`, `overvalued`). Save the workbook here as `story.twbx` (packaged, so it
carries the data with it) and publish it on Tableau Public if you want a link for the slides.

Useful fields: `season_label`, `league`, `position`, `age`, `club_name`, `market_value_m`,
`predicted_value_m`, `difference_m`, `valuation`, `split` (filter `split = test` to show only the
season the model never saw).

## Suggested story (5 points)

1. **The market keeps growing.** Line chart of the average and total value per season and league.
2. **Age matters more than anything.** Average value by age, one line per position. Check at which
   age the value peaks (we expect around 24-27) and how fast it drops after 30.
3. **Not every league pays the same.** Box plot of value by league for the last season.
4. **What the model sees.** Bar chart of global SHAP importance (import `shap_values.csv` or use the
   PNG in `reports/figures`), with a short note on what SHAP means.
5. **The bargains.** Table or scatter (real vs predicted value) for the test season, coloured by
   `valuation`, with the top 10 undervalued players highlighted.

Tableau Desktop is free for students: https://www.tableau.com/academic/students
Tableau Public: https://public.tableau.com
