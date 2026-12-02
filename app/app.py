"""Streamlit app: What makes a footballer worth €100M?

Run from the project root:
    streamlit run app/app.py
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

st.set_page_config(page_title="Footballer market value", layout="wide")

FEATURE_LABELS = {
    "age": "Age", "height_in_cm": "Height (cm)", "games": "Games played", "minutes": "Minutes played",
    "minutes_share": "Share of club minutes", "goals": "Goals", "assists": "Assists",
    "goals_per90": "Goals per 90'", "assists_per90": "Assists per 90'", "yellow_cards": "Yellow cards",
    "red_cards": "Red cards", "club_prev_mean_value_m": "Club squad value (avg, M€)",
    "prev_value_m": "Value last season (M€)", "position": "Position", "sub_position": "Detailed position",
    "foot": "Preferred foot", "league": "League",
}


@st.cache_data
def load():
    missing = [p for p in (C.PREDICTIONS_CSV, C.SHAP_CSV, C.METRICS_JSON) if not p.exists()]
    if missing:
        st.error("Run the pipeline first (see README): " + ", ".join(str(m) for m in missing))
        st.stop()
    preds = pd.read_csv(C.PREDICTIONS_CSV)
    shap_df = pd.read_csv(C.SHAP_CSV)
    with open(C.METRICS_JSON) as f:
        metrics = json.load(f)
    return preds, shap_df, metrics


preds, shap_df, metrics = load()
test_season = metrics["test_season"]
latest = preds[preds["season"] == test_season]
season_label = latest["season_label"].iloc[0]
shap_cols = [c for c in shap_df.columns if c.startswith("shap_") and c != "shap_base_value"]

st.title("What makes a footballer worth €100M?")
st.caption(f"Market values from Transfermarkt, top 5 European leagues. The model predicts the value "
           f"from age, position, league, club and match stats. Season shown: {season_label}, which the "
           f"model never saw during training.")

tab_player, tab_bargains, tab_model, tab_market = st.tabs(
    ["Player lookup", "Bargain finder", "How the model works", "Market overview"])

# ---------------------------------------------------------------- Player lookup
with tab_player:
    names = latest.sort_values("market_value_m", ascending=False)["name"].dropna().unique()
    name = st.selectbox("Search a player", names)
    row = latest[latest["name"] == name].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Real value", f"€{row['market_value_m']:.1f}M")
    c2.metric("Predicted value", f"€{row['predicted_value_m']:.1f}M",
              f"{row['difference_m']:+.1f}M vs real")
    c3.metric("Verdict", row["valuation"].capitalize())
    c4.metric("Club / league", f"{row['club_name']}", row["league"], delta_color="off")

    st.subheader("Why does the model predict this value?")
    st.write("Each bar is what one feature adds to or takes from the prediction. Because the model works "
             "with the logarithm of the value, a contribution multiplies the value: ×2.0 means that "
             "feature doubles it, ×0.5 means it halves it.")
    srow = shap_df[(shap_df["player_id"] == row["player_id"])].iloc[0]
    contrib = pd.DataFrame({
        "feature": [FEATURE_LABELS.get(c[5:], c[5:]) for c in shap_cols],
        "player value": [str(row.get(c[5:], "")) if not isinstance(row.get(c[5:]), float)
                         else f"{row.get(c[5:]):.2f}" for c in shap_cols],
        "shap": [srow[c] for c in shap_cols],
    })
    contrib["effect"] = np.exp(contrib["shap"]).map(lambda v: f"×{v:.2f}")
    contrib["direction"] = np.where(contrib["shap"] >= 0, "raises value", "lowers value")
    contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index)
    chart = alt.Chart(contrib).mark_bar().encode(
        x=alt.X("shap:Q", title="Contribution (log scale)"),
        y=alt.Y("feature:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises value", "lowers value"],
                                                       range=["#2a9d8f", "#e76f51"]), title=None),
        tooltip=["feature", "player value", "effect"],
    ).properties(height=380)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Starting point (average player): €{np.expm1(srow['shap_base_value']):.1f}M")

    history = preds[preds["player_id"] == row["player_id"]].sort_values("season")
    if len(history) > 1:
        st.subheader("Value over the seasons")
        long = history.melt(id_vars="season_label", value_vars=["market_value_m", "predicted_value_m"],
                            var_name="series", value_name="value")
        long["series"] = long["series"].map({"market_value_m": "Real", "predicted_value_m": "Predicted"})
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("season_label:N", title="Season"), y=alt.Y("value:Q", title="M€"),
            color=alt.Color("series:N", title=None)), width="stretch")

# ---------------------------------------------------------------- Bargain finder
with tab_bargains:
    st.write("Players whose stats suggest a higher value than the one Transfermarkt gives them.")
    f1, f2, f3, f4 = st.columns(4)
    leagues = f1.multiselect("League", sorted(latest["league"].unique()), default=None)
    positions = f2.multiselect("Position", sorted(latest["position"].dropna().unique()), default=None)
    ages = f3.slider("Age", 15, 40, (18, 28))
    budget = f4.number_input("Max real value (M€)", 1.0, 250.0, 30.0, step=1.0)

    view = latest[latest["age"].between(*ages) & (latest["market_value_m"] <= budget)]
    if leagues:
        view = view[view["league"].isin(leagues)]
    if positions:
        view = view[view["position"].isin(positions)]
    view = view.sort_values("difference_m", ascending=False)
    st.dataframe(
        view[["name", "age", "position", "club_name", "league", "minutes", "goals", "assists",
              "market_value_m", "predicted_value_m", "difference_m"]].head(50)
        .rename(columns={"market_value_m": "real (M€)", "predicted_value_m": "predicted (M€)",
                         "difference_m": "difference (M€)", "club_name": "club"}),
        width="stretch", hide_index=True)

# ---------------------------------------------------------------- Model
with tab_model:
    st.subheader("How good is the model?")
    st.write(f"Trained on earlier seasons and tested on {season_label}. MAE is the average error in "
             "millions of euros. R² is the share of the differences between players that the model "
             "explains (1 would be perfect).")
    res = pd.DataFrame(metrics["results"]).T.rename_axis("model").reset_index()
    st.dataframe(res, hide_index=True, width="stretch")
    st.caption(f"Best model: {metrics['best_model']}. Previous season value used as a feature: "
               f"{'yes' if metrics['with_prev_value'] else 'no'}.")

    st.subheader("Which features matter most? (mean |SHAP|)")
    imp = (shap_df[shap_cols].abs().mean().rename("importance").reset_index()
           .rename(columns={"index": "feature"}))
    imp["feature"] = imp["feature"].str[5:].map(lambda f: FEATURE_LABELS.get(f, f))
    st.altair_chart(alt.Chart(imp).mark_bar(color="#264653").encode(
        x=alt.X("importance:Q", title="Mean |SHAP|"),
        y=alt.Y("feature:N", sort="-x", title=None)), width="stretch")

    figs = sorted(C.FIGURES_DIR.glob("shap_*.png"))
    if figs:
        st.subheader("SHAP plots")
        cols = st.columns(2)
        for i, fig in enumerate(figs):
            cols[i % 2].image(str(fig), caption=fig.stem.replace("_", " "))

# ---------------------------------------------------------------- Market
with tab_market:
    st.subheader("Average value by age and position")
    curve = (preds.assign(age_int=preds["age"].round())
             .groupby(["age_int", "position"])["market_value_m"].mean().reset_index())
    curve = curve[curve["age_int"].between(17, 37)]
    st.altair_chart(alt.Chart(curve).mark_line(point=True).encode(
        x=alt.X("age_int:Q", title="Age"), y=alt.Y("market_value_m:Q", title="Average value (M€)"),
        color="position:N"), width="stretch")

    st.subheader("Average value per league and season")
    league = preds.groupby(["season_label", "league"])["market_value_m"].mean().reset_index()
    st.altair_chart(alt.Chart(league).mark_line(point=True).encode(
        x=alt.X("season_label:N", title="Season"), y=alt.Y("market_value_m:Q", title="Average value (M€)"),
        color="league:N"), width="stretch")
