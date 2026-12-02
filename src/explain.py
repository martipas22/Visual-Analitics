"""Explain the trained model with SHAP (SHapley Additive exPlanations).

For every player of the test season, SHAP splits the prediction (in log scale) into
"average prediction + contribution of each feature". One-hot columns are added back
together so each original feature (e.g. league) gets a single contribution.

Outputs
- data/processed/shap_values.csv : one row per test-season player, one column per feature
- reports/figures/*.png           : global importance, beeswarm, age dependence, waterfalls

Usage:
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


def grouped_shap(bundle, X):
    """SHAP values per original feature (one-hot columns summed back together)."""
    pipe = bundle["pipeline"]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    if hasattr(model, "coef_"):           # linear model (only if Ridge won)
        explainer = shap.LinearExplainer(model, Xt.to_numpy())
    else:                                 # Random Forest / XGBoost / boosting
        explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(Xt.to_numpy()))
    base = float(np.ravel(explainer.expected_value)[0])

    groups = {}
    for col in Xt.columns:
        owner = next((c for c in bundle["categorical"] if col.startswith(c + "_")), col)
        groups.setdefault(owner, []).append(Xt.columns.get_loc(col))
    features = bundle["numeric"] + bundle["categorical"]
    grouped = pd.DataFrame({f: values[:, groups[f]].sum(axis=1) for f in features}, index=X.index)
    return grouped, base


def main():
    bundle = joblib.load(C.MODEL_FILE)
    preds = pd.read_csv(C.PREDICTIONS_CSV)
    test = preds[preds["season"] == bundle["test_season"]].reset_index(drop=True)
    features = bundle["numeric"] + bundle["categorical"]

    shap_df, base = grouped_shap(bundle, test[features])
    out = pd.concat([test[["player_id", "name", "season"]], shap_df.add_prefix("shap_")], axis=1)
    out["shap_base_value"] = base
    out.to_csv(C.SHAP_CSV, index=False)
    print(f"Saved SHAP values -> {C.SHAP_CSV}")

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    display = test[features].copy()
    for c in bundle["categorical"]:          # beeswarm needs numbers to colour the dots
        display[c] = display[c].astype("category").cat.codes
    expl = shap.Explanation(values=shap_df.to_numpy(), base_values=np.full(len(test), base),
                            data=display.to_numpy(), feature_names=features)

    shap.plots.bar(expl, max_display=16, show=False)
    plt.title("Global importance: mean |SHAP| (log value)")
    plt.savefig(C.FIGURES_DIR / "shap_importance.png", dpi=150, bbox_inches="tight"); plt.close()

    shap.plots.beeswarm(expl, max_display=16, show=False)
    plt.savefig(C.FIGURES_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(7, 4))
    plt.scatter(test["age"], shap_df["age"], s=6, alpha=0.4)
    plt.axhline(0, color="grey", lw=0.8)
    plt.xlabel("Age"); plt.ylabel("SHAP value of age (log value)")
    plt.title("How age pushes market value up or down")
    plt.savefig(C.FIGURES_DIR / "shap_dependence_age.png", dpi=150, bbox_inches="tight"); plt.close()

    # Waterfalls for the most undervalued and most overvalued players with a relevant value
    relevant = test[test[C.TARGET] >= 5]
    if len(relevant):
        for label, idx in [("undervalued", relevant["difference_m"].idxmax()),
                           ("overvalued", relevant["difference_m"].idxmin())]:
            raw = test.loc[idx, features]
            e = shap.Explanation(values=shap_df.loc[idx].to_numpy(), base_values=base,
                                 data=raw.to_numpy(), feature_names=features)
            shap.plots.waterfall(e, max_display=12, show=False)
            plt.title(f"{test.loc[idx, 'name']} ({label})")
            plt.savefig(C.FIGURES_DIR / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
            plt.close()
    print(f"Saved figures -> {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
