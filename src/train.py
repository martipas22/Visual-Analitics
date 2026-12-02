"""Train and compare the models, keep the best one.

The last season is the test set and earlier seasons are the train set. For the train
seasons we also get out-of-fold predictions with GroupKFold by player, so nobody is
predicted by a model that saw him. Those are the predictions we use to say whether a
player is over- or undervalued.

Models learn log(1 + value) because values are very skewed. Metrics are in millions of
euros, after undoing the log.

    python src/train.py
    python src/train.py --with-prev-value
"""
import argparse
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

sys.path.append(str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

try:
    from xgboost import XGBRegressor
except ImportError:  # fall back to sklearn's boosting
    XGBRegressor = None
    from sklearn.ensemble import HistGradientBoostingRegressor


def feature_lists(with_prev):
    num = C.NUMERIC_FEATURES + (C.OPTIONAL_FEATURES if with_prev else [])
    return num, C.CATEGORICAL_FEATURES


def make_preprocessor(num, cat, scale=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)


def candidate_models(num, cat):
    boosting = (XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, random_state=C.RANDOM_STATE, n_jobs=-1)
                if XGBRegressor is not None else
                HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=C.RANDOM_STATE))
    return {
        "ridge": Pipeline([("prep", make_preprocessor(num, cat, scale=True)), ("model", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("prep", make_preprocessor(num, cat)),
                                   ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                                                   n_jobs=-1, random_state=C.RANDOM_STATE))]),
        "xgboost" if XGBRegressor is not None else "hist_gradient_boosting":
            Pipeline([("prep", make_preprocessor(num, cat)), ("model", boosting)]),
    }


def metrics(y_true_m, y_pred_m):
    return {"MAE_million_eur": round(float(mean_absolute_error(y_true_m, y_pred_m)), 3),
            "R2": round(float(r2_score(y_true_m, y_pred_m)), 3),
            "R2_log": round(float(r2_score(np.log1p(y_true_m), np.log1p(y_pred_m))), 3)}


def baseline_predict(train, test):
    """Median value for the player's position and age group."""
    bins = [0, 21, 24, 27, 30, 33, 50]
    key = lambda d: d["position"].astype(str) + "_" + pd.cut(d["age"], bins).astype(str)
    med = train.groupby(key(train))[C.TARGET].median()
    return key(test).map(med).fillna(train[C.TARGET].median()).to_numpy()


def main(with_prev):
    df = pd.read_csv(C.DATASET_CSV)
    num, cat = feature_lists(with_prev)
    X_cols = num + cat
    test_season = int(df["season"].max())
    train, test = df[df["season"] < test_season].copy(), df[df["season"] == test_season].copy()
    y_train = np.log1p(train[C.TARGET])
    print(f"Train: {len(train):,} rows ({train['season'].min()}-{test_season - 1}) | "
          f"Test: {len(test):,} rows (season {test_season})")

    results = {"baseline_median_position_age": metrics(test[C.TARGET], baseline_predict(train, test))}
    fitted = {}
    for name, pipe in candidate_models(num, cat).items():
        pipe.fit(train[X_cols], y_train)
        pred = np.expm1(pipe.predict(test[X_cols])).clip(min=0)
        results[name] = metrics(test[C.TARGET], pred)
        fitted[name] = pipe
        print(f"{name:>24}: {results[name]}")
    print(f"{'baseline':>24}: {results['baseline_median_position_age']}")

    best = min(fitted, key=lambda n: results[n]["MAE_million_eur"])
    print(f"Best model: {best}")

    oof = np.zeros(len(train))
    for tr_idx, va_idx in GroupKFold(n_splits=5).split(train, groups=train["player_id"]):
        pipe = candidate_models(num, cat)[best]
        pipe.fit(train.iloc[tr_idx][X_cols], y_train.iloc[tr_idx])
        oof[va_idx] = np.expm1(pipe.predict(train.iloc[va_idx][X_cols])).clip(min=0)
    train["predicted_value_m"] = oof
    train["split"] = "train (out-of-fold)"

    final = fitted[best]
    test["predicted_value_m"] = np.expm1(final.predict(test[X_cols])).clip(min=0)
    test["split"] = "test"

    out = pd.concat([train, test], ignore_index=True)
    out["difference_m"] = out["predicted_value_m"] - out[C.TARGET]   # > 0 means undervalued
    out["difference_pct"] = out["difference_m"] / out[C.TARGET].replace(0, np.nan) * 100
    out["valuation"] = np.select([out["difference_pct"] > 30, out["difference_pct"] < -30],
                                 ["undervalued", "overvalued"], "fair")
    out.to_csv(C.PREDICTIONS_CSV, index=False)

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "model_name": best, "numeric": num, "categorical": cat,
                 "test_season": test_season, "with_prev_value": with_prev}, C.MODEL_FILE)
    with open(C.METRICS_JSON, "w") as f:
        json.dump({"test_season": test_season, "with_prev_value": with_prev, "best_model": best,
                   "results": results}, f, indent=2)
    print(f"Saved model -> {C.MODEL_FILE}\nSaved predictions -> {C.PREDICTIONS_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-prev-value", action="store_true",
                        help="use last season's market value as a feature")
    main(parser.parse_args().with_prev_value)
