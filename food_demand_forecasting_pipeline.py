
"""
Demand Forecasting for Meal Delivery (Weeks 146–155)
---------------------------------------------------

Files expected in the working directory:
- train.csv  : columns = [id, week, center_id, meal_id, checkout_price, base_price, emailer_for_promotion, homepage_featured, num_orders]
- test.csv   : columns = [id, week, center_id, meal_id, checkout_price, base_price, emailer_for_promotion, homepage_featured]
- meal_info.csv    : columns = [meal_id, category, cuisine]
- center_info.csv  : columns = [center_id, city_code, region_code, center_type, op_area]

"""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_log_error, make_scorer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

ModelClass = None
MODEL_NAME = None
FEATURE_IMPORTANCE_ATTR = None

try:
    from xgboost import XGBRegressor  # type: ignore
    ModelClass = XGBRegressor
    MODEL_NAME = "xgboost"
    FEATURE_IMPORTANCE_ATTR = "feature_importances_"
except Exception:
    try:
        from lightgbm import LGBMRegressor  # type: ignore
        ModelClass = LGBMRegressor
        MODEL_NAME = "lightgbm"
        FEATURE_IMPORTANCE_ATTR = "feature_importances_"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore
        ModelClass = HistGradientBoostingRegressor
        MODEL_NAME = "sklearn_hgb"
        FEATURE_IMPORTANCE_ATTR = None

def rmsle(y_true, y_pred):
    # Clip to avoid negatives
    y_pred = np.clip(y_pred, 0, None)
    return math.sqrt(mean_squared_log_error(y_true, y_pred))

def add_core_features(df: pd.DataFrame) -> pd.DataFrame:
    """Static (non-lag) feature engineering."""
    out = df.copy()

    out["price_diff"] = out["base_price"] - out["checkout_price"]
    out["discount_pct"] = np.where(out["base_price"] > 0, (out["base_price"] - out["checkout_price"]) / out["base_price"], 0.0)

    out["promoted"] = (out["emailer_for_promotion"].astype(int) + out["homepage_featured"].astype(int) > 0).astype(int)

    out["cp_x_promo"] = out["checkout_price"] * (out["promoted"] + 1)

    out["sin_52"] = np.sin(2 * np.pi * out["week"] / 52.0)
    out["cos_52"] = np.cos(2 * np.pi * out["week"] / 52.0)
    out["week_mod_4"] = (out["week"] % 4).astype(int)  # monthly-like
    return out

def merge_meta(df: pd.DataFrame, meals: pd.DataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(meals, on="meal_id", how="left").merge(centers, on="center_id", how="left")
    return out

def build_lag_features(all_df: pd.DataFrame, max_lag=8) -> pd.DataFrame:
    """
    all_df must have both train and test rows (test num_orders may not exist).
    We'll compute lags grouped by [center_id, meal_id].
    """
    key = ["center_id", "meal_id"]
    all_df = all_df.sort_values(key + ["week"]).copy()


    for lag in [1, 2, 3, 4, 8]:
        all_df[f"lag_{lag}"] = all_df.groupby(key)["num_orders"].shift(lag)

    all_df["roll_mean_3"] = (
        all_df.groupby(key)["num_orders"]
        .shift(1)  # only past values
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    all_df["roll_std_3"] = (
        all_df.groupby(key)["num_orders"]
        .shift(1)
        .rolling(3, min_periods=1)
        .std()
        .reset_index(level=0, drop=True)
    )
    all_df["roll_mean_8"] = (
        all_df.groupby(key)["num_orders"]
        .shift(1)
        .rolling(8, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Center & meal level aggregates (using only historical weeks)
    grp_center = all_df.groupby(["center_id"])["num_orders"].transform("mean")
    grp_meal = all_df.groupby(["meal_id"])["num_orders"].transform("mean")

    all_df["center_avg_demand"] = grp_center
    all_df["meal_avg_demand"] = grp_meal

    # time since first observation for the (center, meal)
    first_week = all_df.groupby(key)["week"].transform("min")
    all_df["weeks_since_first"] = all_df["week"] - first_week

    return all_df

def iterative_forecast(train_df, test_df, features, model):
    """
    Forecast weeks 146–155 iteratively so that lags are updated with predictions.
    """
    all_df = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    all_df = all_df.sort_values(["center_id", "meal_id", "week"])


    for wk in sorted(test_df["week"].unique()):
        # recompute lags using currently available num_orders (including prior predictions)
        tmp = build_lag_features(all_df.copy())
        mask_week = tmp["week"] == wk
        cur = tmp.loc[mask_week, :].copy()

        X_cur = cur[features]
        y_hat = model.predict(X_cur)
        y_hat = np.clip(y_hat, 0, None)
        all_df.loc[mask_week, "num_orders"] = y_hat

    pred = all_df.loc[all_df["id"].isin(test_df["id"]), ["id", "num_orders"]].copy()
    pred.rename(columns={"num_orders": "prediction"}, inplace=True)
    return pred

def main(data_dir: Path):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    meals = pd.read_csv(data_dir / "meal_info.csv")
    centers = pd.read_csv(data_dir / "center_info.csv")

    train = merge_meta(train, meals, centers)
    test = merge_meta(test, meals, centers)

    train = add_core_features(train)
    test = add_core_features(test)

    all_for_lags = pd.concat([train.copy(), test.copy()], ignore_index=True, sort=False)
    all_for_lags = build_lag_features(all_for_lags)

    train = all_for_lags.loc[all_for_lags["id"].isin(train["id"])].copy()
    test = all_for_lags.loc[all_for_lags["id"].isin(test["id"])].copy()

    num_cols = [
        "checkout_price","base_price","price_diff","discount_pct",
        "op_area","cp_x_promo","sin_52","cos_52","weeks_since_first",
        "lag_1","lag_2","lag_3","lag_4","lag_8","roll_mean_3","roll_std_3","roll_mean_8",
        "center_avg_demand","meal_avg_demand"
    ]
    cat_cols = [
        "center_id","meal_id","city_code","region_code","center_type","category","cuisine","promoted","week_mod_4"
    ]

    y = train["num_orders"].astype(float).values

    numeric_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler(with_mean=False))  # HGB/XGB/GBTs don't need scaling; harmless
    ])
    categorical_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer([
        ("num", numeric_tf, num_cols),
        ("cat", categorical_tf, cat_cols),
    ])

    # Base model with reasonable defaults
    if MODEL_NAME == "xgboost":
        base = ModelClass(
            n_estimators=1200,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
        )
        param_dist = {
            "n_estimators": [800, 1000, 1200, 1500],
            "max_depth": [6, 8, 10],
            "learning_rate": [0.03, 0.05, 0.08],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
    elif MODEL_NAME == "lightgbm":
        base = ModelClass(
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="rmse",
            random_state=42,
            n_jobs=-1,
        )
        param_dist = {
            "n_estimators": [1200, 1500, 2000],
            "num_leaves": [31, 63, 127],
            "learning_rate": [0.03, 0.05, 0.08],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
    else:
        base = ModelClass(max_depth=None, learning_rate=0.05, random_state=42)
        param_dist = {
            # HistGradientBoosting has fewer tunables for RandomizedSearchCV simplicity
        }

    pipe = Pipeline(steps=[("pre", pre), ("model", base)])

    # Time-based validation: train <= 135, valid 136-145
    train_mask = train["week"] <= 135
    valid_mask = (train["week"] >= 136) & (train["week"] <= 145)

    X_train = train.loc[train_mask, num_cols + cat_cols]
    y_train = y[train_mask]

    X_valid = train.loc[valid_mask, num_cols + cat_cols]
    y_valid = y[valid_mask]

    # Hyperparameter search (small, for speed)
    scorer = make_scorer(rmsle, greater_is_better=False)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions={"model__" + k: v for k, v in param_dist.items()},
        n_iter=min(20, sum(len(v) if isinstance(v, list) else 1 for v in param_dist.values())),
        scoring=scorer,
        cv=3,
        verbose=1,
        n_jobs=-1,
        random_state=42,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    # Evaluate on holdout (weeks 136–145)
    y_pred_valid = best_pipe.predict(X_valid)
    y_pred_valid = np.clip(y_pred_valid, 0, None)
    rmsle_valid = rmsle(y_valid, y_pred_valid)

    metrics = {
        "model": MODEL_NAME,
        "best_params": search.best_params_,
        "rmsle_valid_weeks_136_145": rmsle_valid,
    }

    best_pipe.fit(train[num_cols + cat_cols], y)

    test_pred_df = iterative_forecast(train, test, num_cols + cat_cols, best_pipe)

    sub = test_pred_df.rename(columns={"prediction": "num_orders"})[["id", "num_orders"]].copy()
    sub["num_orders"] = sub["num_orders"].clip(lower=0)
    sub["num_orders"] = sub["num_orders"].round(2)

    out_dir = data_dir
    sub.to_csv(out_dir / "predictions.csv", index=False)

    try:
        # get feature names from ColumnTransformer
        ohe = best_pipe.named_steps["pre"].named_transformers_["cat"].named_steps["encode"]
        cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
        feature_names = num_cols + cat_feature_names

        model = best_pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
            fi.to_csv(out_dir / "feature_importance.csv", index=False)
    except Exception:
        pass

    with open(out_dir / "oof_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("Done. Wrote:", out_dir / "predictions.csv")
    print("Validation RMSLE (weeks 136–145):", rmsle_valid)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    args = parser.parse_args()
    main(Path(args.data_dir))
