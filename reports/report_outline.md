# Report outline (3 pages, PDF)

Write the final version in `reports/report.pdf`. Keep the figures small, three pages fill up quickly.

## 1. Problem statement (about 1/4 page)
Transfermarkt values are the public reference for what a player costs, but the site does not
say why a player is worth what he is worth. We want a model that predicts the value from public data and
says which factors drive it, so a scout or a fan can find players priced below what their
numbers suggest.

## 2. Dataset overview (about 1/2 page)
- Source, link, licence, how it is built (scraped weekly from Transfermarkt).
- Tables used and how they are joined (players, player_valuations, appearances, games, clubs).
- Our scope and final size: leagues, seasons, rows, players.
- Basic EDA: value distribution (very skewed, hence the log), value by age, by league.
  One or two small figures.

## 3. Business questions and objectives (about 1/4 page)
The three questions from the README, plus the objective: a model clearly better than the
position + age baseline, with explanations a non-technical user can read.

## 4. Methodology (about 1 page)
- Target and features, and why some were left out (`highest_market_value_in_eur`).
- Validation: last season as test, GroupKFold by player, out-of-sample residuals.
- Models compared and metrics table (MAE, R²) with and without last season's value.
- XAI: what SHAP is, global importance, age dependence, one waterfall example.
- Delivery: Streamlit app (what each tab does) and Tableau story (its 5 points).

## 5. Conclusions (about 1/2 page)
Answer each question with numbers from the results. Limitations: Transfermarkt values are
opinions, not real fees; no data on injuries, contracts over time or international games.
What we would add next.
