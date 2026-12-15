"""End-to-end training pipeline: cleans data, tunes/evaluates 5 models, saves artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluate import (
    compute_conformal_log_quantiles,
    compute_regression_metrics,
    save_diagnostic_plots,
    validate_conformal_interval,
)
from ml.light_engine import LightInferenceEngine, export_light_pipeline
from ml.preprocessing import (
    CATEGORICAL_OHE_FEATURES,
    NUMERIC_FEATURES,
    SklearnCatBoostRegressor,
    VehicleSpecImputer,
    build_feature_preprocessor,
    clean_raw_dataset,
    engineer_features,
    get_brand_category,
    get_current_year,
    get_valid_year_range,
)

DATASET_PATH = ML_DIR / "dataset" / "car_details_v3.csv"
SAVED_MODEL_DIR = ML_DIR / "saved_model"
PLOTS_DIR = SAVED_MODEL_DIR / "plots"

HUMAN_FEATURE_LABELS = {
    "year": "Manufacturing Year",
    "car_age": "Car Age (Years)",
    "km_driven": "Kilometers Driven",
    "avg_km_per_year": "Avg. Km / Year",
    "log_km_driven": "Usage Intensity (Log Km)",
    "owner_rank": "Previous Owners",
    "mileage_kmpl": "Fuel Efficiency (kmpl)",
    "engine_cc": "Engine Displacement (CC)",
    "max_power_bhp": "Max Power (bhp)",
    "torque_nm": "Engine Torque (Nm)",
    "seats": "Seating Capacity",
    "brand": "Car Brand",
    "brand_category": "Market Segment",
    "fuel": "Fuel Type",
    "seller_type": "Seller Type",
    "transmission": "Transmission",
    "ownership_category": "Ownership Tier",
    "model": "Car Model",
}


def build_candidate_models() -> list[dict[str, Any]]:
    """Define the 5 regression models and their tuning search spaces."""
    return [
        {
            "name": "Linear Regression",
            "estimator": LinearRegression(),
            "param_dist": None,
            "n_iter": 0,
        },
        {
            "name": "Decision Tree Regressor",
            "estimator": DecisionTreeRegressor(random_state=42),
            "param_dist": {
                "regressor__model__max_depth": [6, 8, 10, 14, 18, None],
                "regressor__model__min_samples_split": [2, 5, 10, 20],
                "regressor__model__min_samples_leaf": [1, 2, 4, 8],
            },
            "n_iter": 20,
        },
        {
            "name": "Random Forest Regressor",
            "estimator": RandomForestRegressor(random_state=42, n_jobs=-1),
            "param_dist": {
                "regressor__model__n_estimators": [150, 250, 350],
                "regressor__model__max_depth": [12, 16, 22, None],
                "regressor__model__min_samples_leaf": [1, 2, 4],
                "regressor__model__max_features": [0.6, 0.8, 1.0],
            },
            "n_iter": 14,
        },
        {
            "name": "Gradient Boosting Regressor",
            "estimator": GradientBoostingRegressor(random_state=42),
            "param_dist": {
                "regressor__model__n_estimators": [150, 250, 350],
                "regressor__model__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "regressor__model__max_depth": [3, 4, 5, 6],
                "regressor__model__subsample": [0.8, 0.9, 1.0],
            },
            "n_iter": 14,
        },
        {
            "name": "XGBoost Regressor",
            "estimator": XGBRegressor(
                random_state=42,
                objective="reg:squarederror",
                n_jobs=-1,
                verbosity=0,
            ),
            "param_dist": {
                "regressor__model__n_estimators": [200, 300, 450],
                "regressor__model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "regressor__model__max_depth": [4, 5, 6, 7],
                "regressor__model__subsample": [0.8, 0.9, 1.0],
                "regressor__model__colsample_bytree": [0.7, 0.85, 1.0],
                "regressor__model__reg_lambda": [1.0, 3.0, 5.0],
            },
            "n_iter": 18,
        },
        {
            "name": "CatBoost Regressor",
            "estimator": SklearnCatBoostRegressor(random_seed=42),
            "param_dist": {
                "regressor__model__iterations": [800, 1000, 1200],
                "regressor__model__learning_rate": [0.04, 0.06, 0.08],
                "regressor__model__depth": [5, 6, 7],
                "regressor__model__l2_leaf_reg": [2.0, 4.0, 6.0],
            },
            "n_iter": 10,
        },
    ]


def wrap_pipeline_regressor(estimator: Any) -> TransformedTargetRegressor:
    """Wrap preprocessing + estimator with log1p target transformation."""
    inner_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("model", estimator),
        ]
    )
    return TransformedTargetRegressor(
        regressor=inner_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _map_transformed_col_to_group(col_name: str) -> str:
    """Map expanded ColumnTransformer feature names to non-overlapping logical groups."""
    if col_name == "car_age":
        return "Vehicle Age"
    if col_name in {"km_driven", "avg_km_per_year"}:
        return "Kilometers Driven & Usage"
    if col_name in {"owner_rank"} or col_name.startswith("ownership_category_"):
        return "Previous Owners"
    if col_name.startswith("brand_") or col_name.startswith("brand_category_"):
        return "Car Brand & Segment"
    if col_name == "model" or col_name.startswith("model_"):
        return "Car Model"
    if col_name.startswith("fuel_"):
        return "Fuel Type"
    if col_name.startswith("transmission_"):
        return "Transmission"
    if col_name.startswith("seller_type_"):
        return "Seller Type"
    if col_name == "engine_cc":
        return "Engine Capacity (CC)"
    if col_name in {"max_power_bhp", "torque_nm"}:
        return "Max Power & Torque"
    if col_name == "mileage_kmpl":
        return "Mileage (kmpl)"
    if col_name == "seats":
        return "Seating Capacity"
    return col_name


def compute_grouped_shap_importance(
    best_estimator: TransformedTargetRegressor,
    X_test: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compute grouped mean(|SHAP|) on held-out test set without double-counting correlated columns."""
    inner_pipe = best_estimator.regressor_
    prep = inner_pipe.named_steps["preprocessor"]
    est_wrapper = inner_pipe.named_steps["model"]
    tree_model = getattr(est_wrapper, "estimator_", est_wrapper)

    X_transformed = prep.transform(X_test)
    feature_names = list(prep.named_steps["column_transformer"].get_feature_names_out())

    explainer = shap.TreeExplainer(tree_model)
    shap_values = np.asarray(explainer.shap_values(X_transformed), dtype=float)

    grouped_matrix: dict[str, np.ndarray] = {}
    for col_idx, col_name in enumerate(feature_names):
        grp = _map_transformed_col_to_group(col_name)
        if grp not in grouped_matrix:
            grouped_matrix[grp] = np.zeros(len(X_transformed), dtype=float)
        grouped_matrix[grp] += shap_values[:, col_idx]

    scores = [
        (grp, float(np.mean(np.abs(vals)))) for grp, vals in grouped_matrix.items()
    ]
    total = sum(s for _, s in scores) or 1.0
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)
    return [
        {
            "key": grp.lower().replace(" ", "_").replace("&", "and"),
            "feature": grp,
            "importance": round(val, 5),
            "importance_pct": round((val / total) * 100.0, 2),
            "method": "Grouped Test-Set TreeSHAP (log-price space)",
        }
        for grp, val in ranked
        if val > 0
    ]


def compute_grouped_feature_importance(
    best_estimator: TransformedTargetRegressor,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute grouped SHAP importance (primary) with permutation fallback."""
    try:
        return compute_grouped_shap_importance(best_estimator, X_test)
    except Exception as exc:
        print(f"SHAP computation skipped ({exc}); falling back to permutation importance.")
        raw_cols = [
            "brand",
            "model",
            "car_age",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner_rank",
            "mileage_kmpl",
            "engine_cc",
            "max_power_bhp",
            "torque_nm",
            "seats",
        ]
        perm = permutation_importance(
            best_estimator,
            X_test,
            y_test,
            n_repeats=8,
            random_state=42,
            scoring="r2",
            n_jobs=-1,
        )
        col_to_idx = {col: idx for idx, col in enumerate(X_test.columns)}
        scores: list[tuple[str, float]] = []
        for col in raw_cols:
            if col in col_to_idx:
                imp = max(0.0, float(perm.importances_mean[col_to_idx[col]]))
                scores.append((col, imp))
        total = sum(s for _, s in scores) or 1.0
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [
            {
                "key": col,
                "feature": HUMAN_FEATURE_LABELS.get(col, col),
                "importance": round(val, 5),
                "importance_pct": round((val / total) * 100.0, 2),
                "method": "Test-Set Permutation Importance",
            }
            for col, val in ranked
            if val > 0
        ]


def build_analytics_summary(
    df_clean: pd.DataFrame,
    cleaning_stats: dict[str, int],
    spec_imputer: VehicleSpecImputer,
    feature_importances: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build real dataset analytics & valid vehicle catalog JSON for backend/frontend."""
    # 1. Price Distribution (bins in INR Lakhs)
    bins = [0, 200000, 400000, 600000, 800000, 1000000, 1500000, 2500000, 5000000, 15000000]
    labels = [
        "0-2L",
        "2-4L",
        "4-6L",
        "6-8L",
        "8-10L",
        "10-15L",
        "15-25L",
        "25-50L",
        "50L+",
    ]
    price_binned = pd.cut(df_clean["selling_price"], bins=bins, labels=labels, right=True)
    price_counts = price_binned.value_counts().reindex(labels, fill_value=0)
    price_distribution = [
        {"range": str(lbl), "count": int(cnt)} for lbl, cnt in price_counts.items()
    ]

    # 2. Average resale price by brand (top 15 by volume + all brands summary)
    brand_stats = (
        df_clean.groupby("brand")
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )
    brand_avg_price = [
        {
            "brand": row["brand"],
            "avg_price": round(float(row["avg_price"]), 0),
            "median_price": round(float(row["median_price"]), 0),
            "count": int(row["count"]),
            "category": get_brand_category(row["brand"]),
        }
        for _, row in brand_stats.head(15).iterrows()
    ]

    # 3. Impact of car age on price
    age_stats = (
        df_clean[df_clean["car_age"] <= 26]
        .groupby("car_age")
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reset_index()
        .sort_values("car_age")
    )
    age_vs_price = [
        {
            "car_age": int(row["car_age"]),
            "avg_price": round(float(row["avg_price"]), 0),
            "median_price": round(float(row["median_price"]), 0),
            "count": int(row["count"]),
        }
        for _, row in age_stats.iterrows()
    ]

    # 4. Impact of kilometers driven on price
    km_bins = [0, 25000, 50000, 75000, 100000, 150000, 200000, 600001]
    km_labels = ["0-25k", "25-50k", "50-75k", "75-100k", "100-150k", "150-200k", "200k+"]
    df_km = df_clean.copy()
    df_km["km_bucket"] = pd.cut(df_km["km_driven"], bins=km_bins, labels=km_labels, right=True)
    km_stats = (
        df_km.groupby("km_bucket", observed=False)
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reindex(km_labels)
        .reset_index()
    )
    km_vs_price = [
        {
            "bucket": str(row["km_bucket"]),
            "avg_price": round(float(row["avg_price"]), 0) if pd.notna(row["avg_price"]) else 0,
            "median_price": round(float(row["median_price"]), 0) if pd.notna(row["median_price"]) else 0,
            "count": int(row["count"]) if pd.notna(row["count"]) else 0,
        }
        for _, row in km_stats.iterrows()
    ]

    # 5. Fuel type vs resale price
    fuel_stats = (
        df_clean.groupby("fuel")
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )
    fuel_vs_price = [
        {
            "fuel": row["fuel"],
            "avg_price": round(float(row["avg_price"]), 0),
            "median_price": round(float(row["median_price"]), 0),
            "count": int(row["count"]),
        }
        for _, row in fuel_stats.iterrows()
    ]

    # 6. Transmission comparison
    trans_stats = (
        df_clean.groupby("transmission")
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reset_index()
    )
    transmission_vs_price = [
        {
            "transmission": row["transmission"],
            "avg_price": round(float(row["avg_price"]), 0),
            "median_price": round(float(row["median_price"]), 0),
            "count": int(row["count"]),
        }
        for _, row in trans_stats.iterrows()
    ]

    # 7. Ownership comparison
    owner_order = [
        "First Owner",
        "Second Owner",
        "Third Owner",
        "Fourth & Above Owner",
    ]
    owner_stats = (
        df_clean.groupby("owner")
        .agg(
            avg_price=("selling_price", "mean"),
            median_price=("selling_price", "median"),
            count=("selling_price", "count"),
        )
        .reindex(owner_order)
        .reset_index()
    )
    owner_vs_price = [
        {
            "owner": row["owner"],
            "avg_price": round(float(row["avg_price"]), 0),
            "median_price": round(float(row["median_price"]), 0),
            "count": int(row["count"]),
        }
        for _, row in owner_stats.iterrows()
        if pd.notna(row["count"])
    ]

    # 8. Brand -> Models catalog & typical specs (for Prediction UI & reliable market benchmark)
    catalog: dict[str, dict[str, Any]] = {}
    for brand, bgrp in df_clean.groupby("brand"):
        models_dict: dict[str, Any] = {}
        for model, mgrp in bgrp.groupby("model"):
            fuels = sorted(mgrp["fuel"].unique().tolist())
            transmissions = sorted(mgrp["transmission"].unique().tolist())
            by_year: dict[str, dict[str, Any]] = {}
            for yr, ygrp in mgrp.groupby("year"):
                by_year[str(int(yr))] = {
                    "count": int(len(ygrp)),
                    "median_price": round(float(ygrp["selling_price"].median()), 0),
                    "prices": [round(float(p), 0) for p in ygrp["selling_price"].tolist()],
                }
            valid_min_yr, valid_max_yr = get_valid_year_range(
                brand, model, dataset_min_year=int(mgrp["year"].min())
            )
            models_dict[model] = {
                "count": int(len(mgrp)),
                "fuels": fuels,
                "transmissions": transmissions,
                "min_year": int(mgrp["year"].min()),
                "max_year": int(mgrp["year"].max()),
                "valid_min_year": valid_min_yr,
                "valid_max_year": valid_max_yr,
                "min_km": int(mgrp["km_driven"].min()),
                "max_km": int(mgrp["km_driven"].max()),
                "median_price": (
                    round(float(mgrp["selling_price"].median()), 0)
                    if len(mgrp) >= 15
                    else None
                ),
                "by_year": by_year,
                "typical_specs": {
                    fuel: {
                        "mileage_kmpl": round(spec_imputer.lookup_spec(brand, model, fuel, "mileage_kmpl"), 1),
                        "engine_cc": round(spec_imputer.lookup_spec(brand, model, fuel, "engine_cc"), 0),
                        "max_power_bhp": round(spec_imputer.lookup_spec(brand, model, fuel, "max_power_bhp"), 1),
                        "torque_nm": round(spec_imputer.lookup_spec(brand, model, fuel, "torque_nm"), 1),
                        "seats": int(round(spec_imputer.lookup_spec(brand, model, fuel, "seats"))),
                    }
                    for fuel in fuels
                },
            }
        catalog[brand] = {
            "category": get_brand_category(brand),
            "count": int(len(bgrp)),
            "models": dict(sorted(models_dict.items())),
        }

    # Segment depreciation retention curves (normalized to newest 2 years in dataset)
    segment_curves: dict[str, list[dict[str, Any]]] = {}
    max_ds_year = int(df_clean["year"].max())
    df_curve = df_clean.copy()
    df_curve["years_since_newest"] = max_ds_year - df_curve["year"]
    for seg, sgrp in df_curve[df_curve["years_since_newest"] <= 15].groupby("brand_category"):
        curve = (
            sgrp.groupby("years_since_newest")["selling_price"]
            .median()
            .reset_index()
            .sort_values("years_since_newest")
        )
        base_price = float(curve[curve["years_since_newest"] <= 2]["selling_price"].mean())
        if not np.isnan(base_price) and base_price > 0:
            segment_curves[seg] = [
                {
                    "car_age": int(r["years_since_newest"]),
                    "median_price": round(float(r["selling_price"]), 0),
                    "retention_pct": round(min(100.0, float(r["selling_price"]) / base_price * 100.0), 1),
                }
                for _, r in curve.iterrows()
            ]

    return {
        "dataset_summary": {
            "source": "CarDekho Used Car Dataset (car_details_v3.csv)",
            "training_calendar_year": get_current_year(),
            "training_age_reference_year": int(df_clean["year"].max()),
            "total_clean_records": int(len(df_clean)),
            "unique_brands": int(df_clean["brand"].nunique()),
            "unique_models": int(df_clean["model"].nunique()),
            "year_min": int(df_clean["year"].min()),
            "year_max": int(df_clean["year"].max()),
            "median_selling_price": round(float(df_clean["selling_price"].median()), 0),
            "mean_selling_price": round(float(df_clean["selling_price"].mean()), 0),
            "median_km_driven": round(float(df_clean["km_driven"].median()), 0),
            "global_spec_medians": {
                k: round(float(v), 2) for k, v in spec_imputer.global_medians_.items()
            },
            "cleaning_stats": cleaning_stats,
        },
        "price_distribution": price_distribution,
        "brand_avg_price": brand_avg_price,
        "age_vs_price": age_vs_price,
        "km_vs_price": km_vs_price,
        "fuel_vs_price": fuel_vs_price,
        "transmission_vs_price": transmission_vs_price,
        "owner_vs_price": owner_vs_price,
        "feature_importance": feature_importances,
        "segment_depreciation_curves": segment_curves,
        "catalog": dict(sorted(catalog.items())),
    }


def train_and_save() -> dict[str, Any]:
    """Run complete training, evaluation, conformal calibration, and artifact persistence."""
    print(f"Loading dataset from {DATASET_PATH}...")
    raw_df = pd.read_csv(DATASET_PATH)

    df_clean, cleaning_stats = clean_raw_dataset(raw_df)
    dataset_reference_year = int(df_clean["year"].max())
    df_feat = engineer_features(df_clean, reference_year=dataset_reference_year)
    print(f"Cleaning complete (dataset age reference year={dataset_reference_year}): {cleaning_stats}")

    target_col = "selling_price"
    drop_cols = ["name", "selling_price", "mileage", "engine", "max_power", "torque"]
    X = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns])
    y = df_feat[target_col].to_numpy(dtype=float)

    # Stratified split across price deciles to ensure balanced distribution in train/test
    price_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=price_bins
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidate_models()
    model_results: list[dict[str, Any]] = []
    fitted_models: dict[str, TransformedTargetRegressor] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for spec in candidates:
        name = spec["name"]
        print(f"\nTraining {name}...")
        wrapped = wrap_pipeline_regressor(spec["estimator"])

        if spec["param_dist"]:
            search = RandomizedSearchCV(
                estimator=wrapped,
                param_distributions=spec["param_dist"],
                n_iter=spec["n_iter"],
                cv=3,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_est = search.best_estimator_
            best_params = {
                k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()
            }
        else:
            wrapped.fit(X_train, y_train)
            best_est = wrapped
            best_params = {"target_transform": "log1p"}

        cv_res = cross_validate(
            best_est,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
            },
            n_jobs=-1,
        )
        preds_test = np.maximum(0.0, best_est.predict(X_test))
        metrics = compute_regression_metrics(y_test, preds_test)

        # Segment-level test metrics (Budget / Mid-Range / Luxury)
        seg_metrics: dict[str, dict[str, float]] = {}
        for seg in ("Budget", "Mid-Range", "Luxury"):
            mask = (X_test["brand_category"] == seg).to_numpy()
            if mask.sum() >= 5:
                seg_m = compute_regression_metrics(y_test[mask], preds_test[mask])
                seg_metrics[seg] = {
                    "count": int(mask.sum()),
                    "r2": seg_m["r2"],
                    "mae": seg_m["mae"],
                    "rmse": seg_m["rmse"],
                }

        record = {
            "name": name,
            **metrics,
            "cv_r2_mean": round(float(np.mean(cv_res["test_r2"])), 4),
            "cv_r2_std": round(float(np.std(cv_res["test_r2"])), 4),
            "cv_mae_mean": round(float(-np.mean(cv_res["test_mae"])), 2),
            "cv_rmse_mean": round(float(-np.mean(cv_res["test_rmse"])), 2),
            "segment_metrics": seg_metrics,
            "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
        }
        model_results.append(record)
        fitted_models[name] = best_est
        test_predictions[name] = preds_test
        print(
            f"  -> Test R2={metrics['r2']:.4f} | MAE=₹{metrics['mae']:,.0f} | "
            f"RMSE=₹{metrics['rmse']:,.0f} | CV R2={record['cv_r2_mean']:.4f} | CV RMSE=₹{record['cv_rmse_mean']:,.0f}"
        )

    # Select best model using composite multi-metric validation score (NOT R² alone):
    # Combines normalized 5-Fold CV RMSE (35%), 5-Fold CV MAE (20%), Test RMSE (20%), Test MAE (10%), CV R2 (15%)
    best_cv_rmse = min(m["cv_rmse_mean"] for m in model_results)
    best_cv_mae = min(m["cv_mae_mean"] for m in model_results)
    best_test_rmse = min(m["rmse"] for m in model_results)
    best_test_mae = min(m["mae"] for m in model_results)
    for m in model_results:
        composite = (
            0.35 * (best_cv_rmse / m["cv_rmse_mean"])
            + 0.20 * (best_cv_mae / m["cv_mae_mean"])
            + 0.20 * (best_test_rmse / m["rmse"])
            + 0.10 * (best_test_mae / m["mae"])
            + 0.15 * max(0.0, m["cv_r2_mean"])
        )
        m["selection_score"] = round(float(composite), 4)

    model_results.sort(key=lambda m: m["selection_score"], reverse=True)
    best_model_name = model_results[0]["name"]
    best_model = fitted_models[best_model_name]
    best_test_preds = test_predictions[best_model_name]
    print(
        f"\nBest Performing Model (Multi-Metric Validation): {best_model_name} "
        f"(Selection Score={model_results[0]['selection_score']:.4f}, Test R2={model_results[0]['r2']:.4f}, "
        f"CV RMSE=₹{model_results[0]['cv_rmse_mean']:,.0f}, Test MAE=₹{model_results[0]['mae']:,.0f})"
    )

    # Calibrate 80% empirical conformal prediction interval via 5-fold out-of-fold predictions on train set
    oof_preds = np.maximum(
        1.0, cross_val_predict(best_model, X_train, y_train, cv=cv, n_jobs=-1)
    )
    raw_conformal = compute_conformal_log_quantiles(y_train, oof_preds, lower_q=0.10, upper_q=0.90)
    conformal_stats = validate_conformal_interval(y_test, best_test_preds, raw_conformal, tolerance_pct=5.0)
    print(f"Conformal 80% log-residual stats (validated on test set): {conformal_stats}")

    # Permutation feature importance on held-out test set
    feature_importances = compute_grouped_feature_importance(best_model, X_test, y_test)

    # Prepare sampled Actual vs Predicted & Residual histogram for frontend Performance page
    sample_idx = np.linspace(0, len(y_test) - 1, num=min(250, len(y_test)), dtype=int)
    sorted_order = np.argsort(y_test)
    actual_vs_pred_points = [
        {
            "actual": round(float(y_test[sorted_order[i]]), 0),
            "predicted": round(float(best_test_preds[sorted_order[i]]), 0),
            "residual": round(float(y_test[sorted_order[i]] - best_test_preds[sorted_order[i]]), 0),
        }
        for i in sample_idx
    ]

    rel_errors_pct = ((y_test - best_test_preds) / np.maximum(y_test, 1.0)) * 100.0
    clipped_err = np.clip(rel_errors_pct, -60.0, 60.0)
    hist_counts, hist_edges = np.histogram(clipped_err, bins=24)
    residual_distribution = [
        {
            "bin": f"{hist_edges[i]:+.0f}% to {hist_edges[i+1]:+.0f}%",
            "midpoint": round(float((hist_edges[i] + hist_edges[i + 1]) / 2.0), 1),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # Save trained best model pipeline
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = SAVED_MODEL_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"Saved trained model pipeline to {model_path}")

    # Export lightweight pure-NumPy JSON pipeline for serverless deployment and verify parity
    light_path = SAVED_MODEL_DIR / "light_inference.json"
    export_light_pipeline(
        best_model=best_model,
        best_model_name=best_model_name,
        numeric_features=NUMERIC_FEATURES,
        ohe_features=CATEGORICAL_OHE_FEATURES,
        X_sample_df=X_test.head(5),
        output_path=light_path,
    )
    light_engine = LightInferenceEngine(light_path)
    test_rows_dicts = X_test.to_dict(orient="records")
    light_preds = light_engine.predict_batch(test_rows_dicts, active_year=dataset_reference_year)
    max_diff = float(np.max(np.abs(light_preds - best_test_preds)))
    print(f"Exported {light_path} | Max test parity diff vs joblib: ₹{max_diff:.6f}")
    assert max_diff < 1.0, f"Light inference parity drift too high: {max_diff}"

    # Validate calibrated owner-adjustment pipeline on unseen test set
    cal_test_preds, _ = light_engine.predict_with_owner_calibration(
        test_rows_dicts, active_year=dataset_reference_year
    )
    cal_metrics = compute_regression_metrics(y_test, cal_test_preds)
    cal_conformal = validate_conformal_interval(
        y_test, cal_test_preds, raw_conformal, tolerance_pct=6.0
    )
    print(
        f"Calibrated owner-adjusted test metrics: R2={cal_metrics['r2']:.4f} | "
        f"MAE=₹{cal_metrics['mae']:,.0f} | RMSE=₹{cal_metrics['rmse']:,.0f} | "
        f"80% CI coverage={cal_conformal['empirical_test_coverage_pct']}%"
    )

    # Save diagnostic plots
    save_diagnostic_plots(
        y_test=y_test,
        y_pred_best=best_test_preds,
        best_model_name=best_model_name,
        model_results=model_results,
        feature_importances=feature_importances,
        plots_dir=PLOTS_DIR,
    )

    # Extract fitted spec imputer from best_model for clean catalog generation
    fitted_spec_imputer: VehicleSpecImputer = best_model.regressor_.named_steps["preprocessor"].named_steps["spec_imputer"]
    analytics_summary = build_analytics_summary(
        df_clean=df_feat,
        cleaning_stats=cleaning_stats,
        spec_imputer=fitted_spec_imputer,
        feature_importances=feature_importances,
    )

    model_metrics_payload = {
        "best_model": best_model_name,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "conformal_interval": cal_conformal,
        "calibrated_owner_test_metrics": cal_metrics,
        "models": model_results,
        "actual_vs_predicted": actual_vs_pred_points,
        "residual_distribution": residual_distribution,
        "feature_importance": feature_importances,
    }

    with open(SAVED_MODEL_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(model_metrics_payload, f, indent=2)

    with open(SAVED_MODEL_DIR / "analytics_summary.json", "w", encoding="utf-8") as f:
        json.dump(analytics_summary, f, indent=2)

    print("Saved model_metrics.json and analytics_summary.json successfully.")
    return model_metrics_payload


if __name__ == "__main__":
    train_and_save()
