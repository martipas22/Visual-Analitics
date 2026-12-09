"""Streamlit app: What makes a footballer worth €100M?

Run from the project root:
    python -m streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402

st.set_page_config(page_title="Footballer market value", page_icon="⚽", layout="wide")

MODEL_NAMES = {"baseline_median_position_age": "Baseline (median by position and age)",
               "ridge": "Ridge regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}
VERDICT_HELP = (f"Undervalued: the model predicts at least {C.VERDICT_THRESHOLD}% more than the real value. "
                f"Overvalued: at least {C.VERDICT_THRESHOLD}% less. Fair: anything in between.")


@st.cache_data
def load():
    missing = [p for p in (C.PREDICTIONS_CSV, C.SHAP_CSV, C.METRICS_JSON) if not p.exists()]
    if missing:
        st.error("Run the pipeline first (python run_all.py). Missing: " + ", ".join(p.name for p in missing))
        st.stop()
    preds = pd.read_csv(C.PREDICTIONS_CSV)
    preds["label"] = preds["name"] + " (" + preds["club_name"].fillna("?") + ")"
    shap_df = pd.read_csv(C.SHAP_CSV)
    with open(C.METRICS_JSON) as f:
        metrics = json.load(f)
    return preds, shap_df, metrics


preds, shap_df, metrics = load()
latest = preds[preds["season"] == metrics["test_season"]]
season_label = latest["season_label"].iloc[0]

st.title("What makes a footballer worth €100M?")
st.caption(f"Transfermarkt market values, top 5 European leagues, 2015/16 to {season_label}. An XGBoost model "
           f"predicts each value from age, position, league, club and league stats, and SHAP explains each "
           f"prediction. Season shown: {season_label}, which the model never saw during training.")

tab_project, tab_player, tab_bargains, tab_model, tab_market = st.tabs(
    ["Project", "Player lookup", "Bargain finder", "How the model works", "Market overview"])

# Project: the story of the project, from the question to the answers
with tab_project:
    test_res, cv_res = metrics["test"], metrics["cv_train"]
    xgb, base = test_res[metrics["best_model"]], test_res["baseline_median_position_age"]

    st.header("1. The problem")
    st.write("Transfermarkt publishes a market value for almost every professional footballer. Clubs, agents and "
             "the press use it as the reference price, but the site does not explain how each number is reached. "
             "We want to know **how much of a player's value can be predicted from public data** (age, position, "
             "league, club and what he did on the pitch) and **which factors matter most**. A model that predicts "
             "values well can also flag players whose price does not match their numbers, which is what a scout "
             "looks for.")
    questions = ["Which factors move a player's market value the most?",
                 "Which players are worth more or less than their stats suggest?",
                 "How does value change with age, and how does it differ between leagues and positions?"]
    for col, (i, q) in zip(st.columns(3), enumerate(questions, 1)):
        with col.container(border=True):
            st.markdown(f"**Q{i}**  \n{q}")

    st.header("2. The data")
    st.write("Football Data from Transfermarkt, published on Kaggle by dcaribou "
             "([link](https://www.kaggle.com/datasets/davidcariboo/player-scores)). We join five tables: players, "
             "player_valuations, appearances, games and clubs.")
    st.markdown(
        f"- **Scope:** Premier League, LaLiga, Serie A, Bundesliga and Ligue 1, 2015/16 to {season_label}.\n"
        f"- **One row per player and season.** Stats are summed over his league games; his league and club come "
        f"from those games (the club where he played more minutes).\n"
        f"- **Filter:** at least {C.MIN_MINUTES} league minutes in the season.\n"
        f"- **Target:** the last market value published between January and June of the season, in M€.")
    by_season = preds.groupby("season")[C.TARGET].mean()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Player-seasons", f"{len(preds):,}")
    m2.metric("Players", f"{preds['player_id'].nunique():,}")
    m3.metric("Median value", f"€{preds[C.TARGET].median():.1f}M", help="Mean: "
              f"€{preds[C.TARGET].mean():.1f}M. A few stars pull the mean up, so the models learn log(1 + value).")
    m4.metric("Market growth", f"×{by_season.iloc[-1] / by_season.iloc[0]:.1f}",
              help=f"Average value €{by_season.iloc[0]:.1f}M in 2015/16 vs €{by_season.iloc[-1]:.1f}M in {season_label}")
    eda_fig = C.FIGURES_DIR / "eda_overview.png"
    if eda_fig.exists():
        st.image(str(eda_fig), caption="Left: values are very skewed (log scale). Centre: median value by age and "
                 "position (ages with fewer than 30 players hidden). Right: mean value per league and season.")
    pl = latest.groupby("league")[C.TARGET].median()
    others = pl.drop("Premier League")
    st.write(f"Values peak in the mid-twenties and fall after 30; goalkeepers peak later. The Premier League is in "
             f"another price range: its median player in {season_label} is worth €{pl['Premier League']:.0f}M, "
             f"against €{others.min():.0f}–{others.max():.0f}M in the other four leagues.")

    st.header("3. How we built it")
    steps = [("Data", "Five CSVs joined into one row per player and season."),
             ("Features", "Age, height, foot, position, league, games, minutes, share of club minutes, goals, "
                          "assists, per-90 rates, cards, and the teammates' average value before the season."),
             ("Model choice", "Baseline, Ridge, Random Forest and XGBoost on log(1 + value), compared with 5-fold "
                              "cross-validation grouped by player."),
             ("Test once", f"The best model is scored on {season_label}, a season no model saw."),
             ("Explain", "SHAP splits every prediction into one contribution per feature.")]
    for col, (i, (h, b)) in zip(st.columns(5), enumerate(steps, 1)):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{i}. {h}**  \n{b}")
    st.caption("No information from the future: the teammates' value uses values from before the season and leaves "
               "the player himself out, and the column with each player's highest value ever is excluded.")

    st.header("4. Results")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Average error (MAE)", f"€{xgb['MAE_million_eur']:.1f}M",
              f"{xgb['MAE_million_eur'] - base['MAE_million_eur']:+.1f}M vs baseline", delta_color="inverse")
    r2.metric("Baseline error", f"€{base['MAE_million_eur']:.1f}M", help="Median value of the player's position and "
              "age group in the training seasons.")
    r3.metric("Median error", f"€{(latest['predicted_value_m'] - latest[C.TARGET]).abs().median():.1f}M")
    r4.metric("R²", f"{xgb['R2']:.2f}", help="Share of the differences between players that the model explains.")
    st.write(f"{MODEL_NAMES[metrics['best_model']]} had the lowest cross-validation error "
             f"(€{cv_res[metrics['best_model']]['MAE_million_eur']:.2f}M) and was selected. The numbers above are "
             f"for {season_label}, which it never saw. Details in the *How the model works* tab.")
    xai_fig = C.FIGURES_DIR / "xai_overview.png"
    if xai_fig.exists():
        st.image(str(xai_fig), caption="Left: average impact of each feature (mean |SHAP|). Right: effect of age on "
                 "each player's prediction; the right axis shows it as a multiplier on the value.")

    st.header("5. Answers")
    imp = pd.Series({C.FEATURE_LABELS[f]: shap_df[f"shap_{f}"].abs().mean() for f in C.FEATURES}).nlargest(4)
    big = latest[(latest[C.TARGET] >= 5) & (latest["valuation"] != "fair")]
    under = big.nlargest(3, "difference_m")["name"].tolist()
    over = big.nsmallest(3, "difference_m")["name"].tolist()
    counts = latest["valuation"].value_counts()
    age_eff = (shap_df[["player_id", "shap_age"]].merge(latest[["player_id", "age"]], on="player_id")
               .assign(age=lambda d: d["age"].round()).groupby("age")["shap_age"].mean().pipe(np.exp))
    pl_ratio = preds.assign(pl=preds["league"] == "Premier League").groupby(["season", "pl"])[C.TARGET].mean().unstack()
    a1, a2, a3 = st.columns(3)
    with a1.container(border=True, height="stretch"):
        st.markdown("**Q1 · What drives value**  \n" + ", ".join(f"{k.split(' (')[0]} ({v:.2f})" for k, v in imp.items()) +
                    ". A player's value depends mostly on where he plays, how old he is and whether he starts; "
                    "goals come later.")
    with a2.container(border=True, height="stretch"):
        st.markdown(f"**Q2 · Over- and undervalued**  \nIn {season_label}: {counts['undervalued']} undervalued, "
                    f"{counts['overvalued']} overvalued, {counts['fair']:,} fair (±{C.VERDICT_THRESHOLD}% rule). "
                    f"Bargains: {', '.join(under)}, regular starters at big clubs. Overvalued: {', '.join(over)}; "
                    "young stars are priced on their future, and some stars barely played.")
    with a3.container(border=True, height="stretch"):
        st.markdown(f"**Q3 · Age, leagues, positions**  \nAge multiplies the prediction by ×{age_eff.loc[22]:.1f} "
                    f"at 22, ×{age_eff.loc[33]:.1f} at 33 and ×{age_eff.loc[35]:.2f} at 35. The Premier League pays "
                    f"{pl_ratio.iloc[0][True] / pl_ratio.iloc[0][False]:.1f}× the other leagues in 2015/16 and "
                    f"{pl_ratio.iloc[-1][True] / pl_ratio.iloc[-1][False]:.1f}× in {season_label}.")
    st.markdown("**Limitations.** Transfermarkt values are community estimates, not transfer fees. The data has no "
                "injuries, contract length or popularity, which explains much of the error for the stars.")
    st.info("Explore the results yourself: **Player lookup** explains any player's prediction, **Bargain finder** "
            "lists players priced below their numbers, **Market overview** shows age and league trends.")

# Player lookup
with tab_player:
    labels = latest.sort_values(C.TARGET, ascending=False)["label"].tolist()
    choice = st.selectbox("Search a player (type to filter)", labels)
    row = latest[latest["label"] == choice].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Real value", f"€{row[C.TARGET]:.1f}M")
    c2.metric("Predicted value", f"€{row['predicted_value_m']:.1f}M", f"{row['difference_m']:+.1f}M vs real")
    c3.metric("Verdict", row["valuation"].capitalize(), help=VERDICT_HELP)
    c4.metric("Club", row["club_name"])
    c4.caption(f"{row['league']} · {row['sub_position']} · {row['age']:.0f} years · {row['minutes']:,} league minutes")

    st.subheader("Why does the model predict this value?")
    st.write("Each bar is what one feature adds to or takes from the prediction, starting from the average "
             "player. The model works with the logarithm of the value, so a contribution multiplies the value: "
             "+0.69 doubles it (×2.0) and −0.69 halves it (×0.5).")
    srow = shap_df[shap_df["player_id"] == row["player_id"]].iloc[0]

    def shown(v):
        return f"{v:,.2f}" if isinstance(v, (float, np.floating)) else str(v)

    contrib = pd.DataFrame({
        "feature": [C.FEATURE_LABELS[f] for f in C.FEATURES],
        "player value": [shown(row[f]) for f in C.FEATURES],
        "shap": [srow[f"shap_{f}"] for f in C.FEATURES],
    })
    contrib["effect"] = np.exp(contrib["shap"]).map(lambda v: f"×{v:.2f}")
    contrib["direction"] = np.where(contrib["shap"] >= 0, "raises value", "lowers value")
    contrib["size"] = contrib["shap"].abs()
    st.altair_chart(alt.Chart(contrib).mark_bar().encode(
        x=alt.X("shap:Q", title="Contribution (log scale)"),
        y=alt.Y("feature:N", sort=alt.EncodingSortField("size", order="descending"), title=None,
                axis=alt.Axis(labelLimit=250, labelOverlap=False)),
        color=alt.Color("direction:N", title=None,
                        scale=alt.Scale(domain=["raises value", "lowers value"], range=["#2a9d8f", "#e76f51"])),
        tooltip=["feature", "player value", "effect"],
    ).properties(height=28 * len(contrib)), width="stretch")
    st.caption(f"Starting point (average player): €{np.expm1(srow['shap_base_value']):.1f}M. "
               "Hover a bar to see the player's value for that feature.")

    history = preds[preds["player_id"] == row["player_id"]].sort_values("season")
    if len(history) > 1:
        st.subheader("Value over the seasons")
        long = history.melt(id_vars="season_label", value_vars=[C.TARGET, "predicted_value_m"],
                            var_name="series", value_name="value")
        long["series"] = long["series"].map({C.TARGET: "Real", "predicted_value_m": "Predicted"})
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("season_label:N", title="Season"), y=alt.Y("value:Q", title="M€"),
            color=alt.Color("series:N", title=None)), width="stretch")
        st.caption("Earlier seasons use cross-validation predictions, made by a model that never saw this player.")

# Bargain finder
with tab_bargains:
    st.write(f"Players of {season_label} whose stats suggest a higher value than the one Transfermarkt gives them, "
             "sorted by the gap in millions of euros. Use it as a shortlist to watch, not as a verdict.")
    f1, f2, f3, f4 = st.columns(4)
    leagues = f1.multiselect("League", sorted(latest["league"].unique()))
    positions = f2.multiselect("Position", sorted(latest["position"].unique()))
    lo, hi = int(latest["age"].min()), int(np.ceil(latest["age"].max()))
    ages = f3.slider("Age", lo, hi, (18, 28))
    budget = f4.number_input("Max real value (M€)", 1.0, 250.0, 30.0, step=1.0)

    view = latest[latest["age"].between(*ages) & (latest[C.TARGET] <= budget)]
    if leagues:
        view = view[view["league"].isin(leagues)]
    if positions:
        view = view[view["position"].isin(positions)]
    view = view[view["difference_m"] > 0].sort_values("difference_m", ascending=False)
    st.caption(f"{len(view)} players match the filters. " + VERDICT_HELP)
    st.dataframe(
        view[["name", "age", "position", "club_name", "league", "minutes", "goals", "assists",
              C.TARGET, "predicted_value_m", "difference_m", "valuation"]].head(50),
        column_config={
            "name": "Player", "age": st.column_config.NumberColumn("Age", format="%.0f"),
            "position": "Position", "club_name": "Club", "league": "League", "minutes": "Minutes",
            "goals": "Goals", "assists": "Assists",
            C.TARGET: st.column_config.NumberColumn("Real (M€)", format="%.1f"),
            "predicted_value_m": st.column_config.NumberColumn("Predicted (M€)", format="%.1f"),
            "difference_m": st.column_config.NumberColumn("Gap (M€)", format="%+.1f"),
            "valuation": "Verdict"},
        width="stretch", hide_index=True)

# Model
with tab_model:
    st.subheader("How good is the model?")
    st.write("The model was chosen with 5-fold cross-validation on the training seasons (grouped by player) and "
             f"then tested once on {season_label}. MAE is the average error in millions of euros. R² is the share "
             "of the differences between players that the model explains (1 would be perfect, 0 is no better "
             "than always predicting the average). R² log is the same on the log of the value, where a few stars "
             "weigh less.")
    res = pd.DataFrame(metrics["test"]).T
    res.index = res.index.map(MODEL_NAMES)
    res.columns = ["MAE (M€)", "R²", "R² log"]
    c1, c2 = st.columns(2)
    c1.markdown(f"**Test season {season_label}** ({metrics['n_test']:,} players)")
    c1.dataframe(res, width="stretch")
    cv = pd.DataFrame(metrics["cv_train"]).T
    cv.index = cv.index.map(MODEL_NAMES)
    cv.columns = ["MAE (M€)", "R²", "R² log"]
    c2.markdown(f"**Cross-validation on training seasons** ({metrics['n_train']:,} rows)")
    c2.dataframe(cv, width="stretch")
    st.caption(f"Selected model: {MODEL_NAMES[metrics['best_model']]}, lowest error in cross-validation.")

    st.subheader("Which features matter most?")
    st.write("Mean absolute SHAP value over all players of the test season: how much each feature moves the "
             "prediction on average, in either direction.")
    imp = pd.DataFrame({"feature": [C.FEATURE_LABELS[f] for f in C.FEATURES],
                        "importance": [shap_df[f"shap_{f}"].abs().mean() for f in C.FEATURES]})
    st.altair_chart(alt.Chart(imp).mark_bar(color="#264653").encode(
        x=alt.X("importance:Q", title="Mean |SHAP| (log value)"),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250, labelOverlap=False))
    ).properties(height=28 * len(imp)), width="stretch")

    figs = sorted(C.FIGURES_DIR.glob("shap_*.png"))
    if figs:
        st.subheader("SHAP plots")
        cols = st.columns(2)
        for i, fig in enumerate(figs):
            cols[i % 2].image(str(fig), caption=fig.stem.replace("_", " "))

# Market
with tab_market:
    st.subheader("Median value by age and position")
    curve = (preds.assign(age_int=preds["age"].round())
             .groupby(["age_int", "position"])[C.TARGET].agg(["median", "size"]).reset_index())
    curve = curve[curve["size"] >= 30]   # hide ages with too few players
    st.altair_chart(alt.Chart(curve).mark_line(point=True).encode(
        x=alt.X("age_int:Q", title="Age"), y=alt.Y("median:Q", title="Median value (M€)"),
        color=alt.Color("position:N", title="Position", scale=alt.Scale(scheme="category10")),
        tooltip=["age_int", "position", alt.Tooltip("median:Q", format=".1f"), "size"]), width="stretch")
    st.caption("All seasons. Ages with fewer than 30 players are hidden.")

    st.subheader("Average value per league and season")
    league = preds.groupby(["season_label", "league"])[C.TARGET].mean().reset_index()
    st.altair_chart(alt.Chart(league).mark_line(point=True).encode(
        x=alt.X("season_label:N", title="Season"), y=alt.Y(f"{C.TARGET}:Q", title="Average value (M€)"),
        color=alt.Color("league:N", title="League", scale=alt.Scale(scheme="category10")),
        tooltip=["season_label", "league", alt.Tooltip(f"{C.TARGET}:Q", format=".1f")]), width="stretch")
