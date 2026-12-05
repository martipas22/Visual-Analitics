"""Train and compare the models, keep the best one.

The last season is the test set and the earlier seasons are the training set. The model
is chosen with 5-fold cross-validation on the training seasons, grouped by player
(GroupKFold), so the test season is only used once, to report the final error.
The cross-validation predictions are also the ones we use to say whether a player of a
training season is over- or undervalued: nobody is predicted by a model that saw him.

Models learn log(1 + value) because values are very skewed. Metrics are in millions of
euros, after undoing the log.

    python src/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def make_preprocessor(scale=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), C.NUMERIC_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         C.CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def candidate_models():
    return {
        "ridge": Pipeline([("prep", make_preprocessor(scale=True)), ("model", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("prep", make_preprocessor()),
                                   ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                                                   random_state=C.RANDOM_STATE))]),
        "xgboost": Pipeline([("prep", make_preprocessor()),
                             ("model", XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6,
                                                    subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                                    random_state=C.RANDOM_STATE))]),
    }


def metrics(y_true_m, y_pred_m):
    return {"MAE_million_eur": round(float(mean_absolute_error(y_true_m, y_pred_m)), 3),
            "R2": round(float(r2_score(y_true_m, y_pred_m)), 3),
            "R2_log": round(float(r2_score(np.log1p(y_true_m), np.log1p(y_pred_m))), 3)}


def baseline_predict(train, test):
    """Median value of the player's position and age group in the training seasons."""
    bins = [0, 21, 24, 27, 30, 33, 50]
    key = lambda d: d["position"].astype(str) + "_" + pd.cut(d["age"], bins).astype(str)
    med = train.groupby(key(train))[C.TARGET].median()
    return key(test).map(med).fillna(train[C.TARGET].median()).to_numpy()


def main():
    df = pd.read_csv(C.DATASET_CSV)
    test_season = int(df["season"].max())
    train = df[df["season"] < test_season].reset_index(drop=True)
    test = df[df["season"] == test_season].reset_index(drop=True)
    y_train = np.log1p(train[C.TARGET])
    print(f"Train: {len(train):,} rows ({train['season'].min()}-{test_season - 1}) | "
          f"Test: {len(test):,} rows (season {test_season})")

    # 1. Model selection: cross-validation on the training seasons only
    folds = list(GroupKFold(n_splits=5).split(train, groups=train["player_id"]))
    oof, cv = {}, {}
    for name in candidate_models():
        pred = np.zeros(len(train))
        for tr_idx, va_idx in folds:
            pipe = candidate_models()[name]
            pipe.fit(train.loc[tr_idx, C.FEATURES], y_train[tr_idx])
            pred[va_idx] = np.expm1(pipe.predict(train.loc[va_idx, C.FEATURES])).clip(min=0)
        oof[name], cv[name] = pred, metrics(train[C.TARGET], pred)
        print(f"CV   {name:>14}: {cv[name]}")
    best = min(cv, key=lambda n: cv[n]["MAE_million_eur"])
    print(f"Best model in cross-validation: {best}")

    # 2. Final check on the test season, which no model has seen
    test_res = {"baseline_median_position_age": metrics(test[C.TARGET], baseline_predict(train, test))}
    fitted = {}
    for name, pipe in candidate_models().items():
        pipe.fit(train[C.FEATURES], y_train)
        test_res[name] = metrics(test[C.TARGET], np.expm1(pipe.predict(test[C.FEATURES])).clip(min=0))
        fitted[name] = pipe
        print(f"Test {name:>14}: {test_res[name]}")
    print(f"Test {'baseline':>14}: {test_res['baseline_median_position_age']}")

    final = fitted[best]
    train["predicted_value_m"] = oof[best]
    train["split"] = "train (out-of-fold)"
    test["predicted_value_m"] = np.expm1(final.predict(test[C.FEATURES])).clip(min=0)
    test["split"] = "test"

    out = pd.concat([train, test], ignore_index=True)
    out["difference_m"] = out["predicted_value_m"] - out[C.TARGET]   # > 0 means undervalued
    out["difference_pct"] = out["difference_m"] / out[C.TARGET] * 100
    t = C.VERDICT_THRESHOLD
    out["valuation"] = np.select([out["difference_pct"] > t, out["difference_pct"] < -t],
                                 ["undervalued", "overvalued"], "fair")
    out.to_csv(C.PREDICTIONS_CSV, index=False)

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "model_name": best, "test_season": test_season}, C.MODEL_FILE)
    with open(C.METRICS_JSON, "w") as f:
        json.dump({"test_season": test_season, "best_model": best, "n_train": len(train), "n_test": len(test),
                   "cv_train": cv, "test": test_res}, f, indent=2)
    print(f"Saved model -> {C.MODEL_FILE}\nSaved predictions -> {C.PREDICTIONS_CSV}")


if __name__ == "__main__":
    main()
