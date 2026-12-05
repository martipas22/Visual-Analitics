"""SHAP values and figures for the test season.

SHAP splits each prediction (log scale) into the average prediction plus one
contribution per feature. One-hot columns are summed back, so "league" gets a single
contribution instead of five.

Writes data/processed/shap_values.csv and the PNGs in reports/figures.

    python src/explain.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import shap  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def grouped_shap(pipe, X):
    """SHAP values per original feature (one-hot columns added back together)."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    if hasattr(model, "coef_"):   # only if Ridge won
        explainer = shap.LinearExplainer(model, Xt.to_numpy())
    else:
        explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(Xt.to_numpy()))
    base = float(np.ravel(explainer.expected_value)[0])

    groups = {}
    for i, col in enumerate(Xt.columns):
        owner = next((c for c in C.CATEGORICAL_FEATURES if col.startswith(c + "_")), col)
        groups.setdefault(owner, []).append(i)
    grouped = pd.DataFrame({f: values[:, groups[f]].sum(axis=1) for f in C.FEATURES}, index=X.index)
    return grouped, base


def save(name):
    plt.savefig(C.FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    bundle = joblib.load(C.MODEL_FILE)
    preds = pd.read_csv(C.PREDICTIONS_CSV)
    test = preds[preds["season"] == bundle["test_season"]].reset_index(drop=True)

    shap_df, base = grouped_shap(bundle["pipeline"], test[C.FEATURES])
    out = pd.concat([test[["player_id", "name", "season"]], shap_df.add_prefix("shap_")], axis=1)
    out["shap_base_value"] = base
    out.to_csv(C.SHAP_CSV, index=False)
    print(f"Saved SHAP values -> {C.SHAP_CSV}")

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    labels = [C.FEATURE_LABELS[f] for f in C.FEATURES]
    display = test[C.FEATURES].copy()
    for c in C.CATEGORICAL_FEATURES:   # the beeswarm needs numbers to colour the dots
        display[c] = display[c].astype("category").cat.codes
    expl = shap.Explanation(values=shap_df.to_numpy(), base_values=np.full(len(test), base),
                            data=display.to_numpy(), feature_names=labels)

    shap.plots.bar(expl, max_display=10, show=False)
    plt.title("Global importance: mean |SHAP| (log value)")
    save("shap_importance.png")

    shap.plots.beeswarm(expl, max_display=12, show=False)
    save("shap_beeswarm.png")

    plt.figure(figsize=(6, 4))
    plt.scatter(test["age"], shap_df["age"], s=6, alpha=0.4, color="#1f4e79")
    plt.axhline(0, color="grey", lw=0.8)
    plt.xlabel("Age"); plt.ylabel("SHAP value of age (log value)")
    plt.title("How age pushes the predicted value up or down")
    save("shap_dependence_age.png")

    # One waterfall per side, among players worth 5 M€ or more (cheaper ones are noise)
    relevant = test[test[C.TARGET] >= 5]
    for label, idx in [("undervalued", relevant["difference_m"].idxmax()),
                       ("overvalued", relevant["difference_m"].idxmin())]:
        e = shap.Explanation(values=shap_df.loc[idx].to_numpy(), base_values=base,
                             data=test.loc[idx, C.FEATURES].to_numpy(), feature_names=labels)
        shap.plots.waterfall(e, max_display=10, show=False)
        plt.title(f"{test.loc[idx, 'name']} ({label})")
        save(f"shap_waterfall_{label}.png")
    print(f"Saved figures -> {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
