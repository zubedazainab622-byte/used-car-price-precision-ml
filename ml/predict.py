"""Real-time inference module wrapping the saved ML pipeline and counterfactual insights."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing import REFERENCE_YEAR, engineer_features, get_brand_category

SAVED_MODEL_DIR = ML_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "best_model.joblib"
METRICS_PATH = SAVED_MODEL_DIR / "model_metrics.json"
ANALYTICS_PATH = SAVED_MODEL_DIR / "analytics_summary.json"


class PricePredictor:
    """Singleton-friendly predictor loading trained joblib pipeline and calibration metadata."""

    def __init__(self) -> None:
        self.model = None
        self.metrics: dict[str, Any] = {}
        self.analytics: dict[str, Any] = {}
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load trained ML pipeline, metrics JSON, and analytics summary JSON."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run ml/train.py first."
            )
        self.model = joblib.load(MODEL_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            self.metrics = json.load(f)
        with open(ANALYTICS_PATH, "r", encoding="utf-8") as f:
            self.analytics = json.load(f)

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def _build_feature_df(self, payload: dict[str, Any]) -> pd.DataFrame:
        row = {
            "brand": payload["brand"],
            "model": payload["model"],
            "year": int(payload["year"]),
            "km_driven": float(payload["km_driven"]),
            "fuel": payload["fuel"],
            "seller_type": payload["seller_type"],
            "transmission": payload["transmission"],
            "owner": payload["owner"],
            "mileage_kmpl": payload.get("mileage_kmpl"),
            "engine_cc": payload.get("engine_cc"),
            "max_power_bhp": payload.get("max_power_bhp"),
            "seats": payload.get("seats"),
        }
        return engineer_features(pd.DataFrame([row]), reference_year=REFERENCE_YEAR)

    def _resolve_used_specs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return exact vehicle specs passed or imputed by the training-set spec imputer."""
        spec_imputer = self.model.regressor_.named_steps["preprocessor"].named_steps[
            "spec_imputer"
        ]
        brand = payload["brand"]
        model = payload["model"]
        fuel = payload["fuel"]
        return {
            "mileage_kmpl": round(
                float(
                    payload.get("mileage_kmpl")
                    or spec_imputer.lookup_spec(brand, model, fuel, "mileage_kmpl")
                ),
                1,
            ),
            "engine_cc": round(
                float(
                    payload.get("engine_cc")
                    or spec_imputer.lookup_spec(brand, model, fuel, "engine_cc")
                ),
                0,
            ),
            "max_power_bhp": round(
                float(
                    payload.get("max_power_bhp")
                    or spec_imputer.lookup_spec(brand, model, fuel, "max_power_bhp")
                ),
                1,
            ),
            "seats": int(
                round(
                    float(
                        payload.get("seats")
                        or spec_imputer.lookup_spec(brand, model, fuel, "seats")
                    )
                )
            ),
        }

    def _compute_model_counterfactuals(
        self, base_payload: dict[str, Any], predicted_price: float
    ) -> dict[str, Any]:
        """Use the trained ML model directly to compute real sensitivity & depreciation insights."""
        scenarios: list[tuple[str, dict[str, Any]]] = []

        # 1. Next year depreciation (car 1 year older, +12,000 km driven)
        next_year_payload = {
            **base_payload,
            "year": max(1994, int(base_payload["year"]) - 1),
            "km_driven": float(base_payload["km_driven"]) + 12000.0,
        }
        scenarios.append(("next_year", next_year_payload))

        # 2. Newer baseline (reference_year car with 10,000 km, First Owner) to anchor model depreciation
        new_baseline_payload = {
            **base_payload,
            "year": REFERENCE_YEAR,
            "km_driven": 10000.0,
            "owner": "First Owner",
        }
        scenarios.append(("near_new_baseline", new_baseline_payload))

        # 3. Alternate transmission comparison
        alt_trans = "Manual" if base_payload["transmission"] == "Automatic" else "Automatic"
        scenarios.append(("alt_transmission", {**base_payload, "transmission": alt_trans}))

        # 4. Ownership impact (compare vs First Owner if not First Owner, else vs Second Owner)
        alt_owner = (
            "Second Owner"
            if base_payload["owner"] == "First Owner"
            else "First Owner"
        )
        scenarios.append(("alt_owner", {**base_payload, "owner": alt_owner}))

        # 5. Lower mileage benchmark (30,000 km)
        scenarios.append(("low_km", {**base_payload, "km_driven": 30000.0}))

        batch_df = pd.concat(
            [self._build_feature_df(p) for _, p in scenarios], ignore_index=True
        )
        batch_preds = np.maximum(0.0, self.model.predict(batch_df))
        pred_map = {name: float(val) for (name, _), val in zip(scenarios, batch_preds)}

        car_age = max(0, REFERENCE_YEAR - int(base_payload["year"]))
        near_new_price = max(predicted_price, pred_map["near_new_baseline"])
        total_dep_pct = (
            max(0.0, (1.0 - (predicted_price / near_new_price)) * 100.0)
            if near_new_price > 0 and car_age > 0
            else 0.0
        )
        annual_dep_pct = (total_dep_pct / car_age) if car_age > 0 else 0.0
        next_year_price = round(pred_map["next_year"], 0)
        one_year_drop = round(max(0.0, predicted_price - next_year_price), 0)

        # Build natural factor impact bullets from real counterfactual deltas + global feature importance
        factors: list[dict[str, Any]] = []
        factors.append(
            {
                "factor": "Vehicle Age & Manufacturing Year",
                "value": f"{base_payload['year']} ({car_age} yrs vs {REFERENCE_YEAR} market)",
                "impact_inr": round(predicted_price - near_new_price, 0),
                "direction": "negative" if car_age > 0 else "neutral",
                "detail": (
                    f"Estimated {total_dep_pct:.1f}% cumulative depreciation vs a near-new {base_payload['brand']} {base_payload['model']}."
                    if car_age > 0
                    else "Latest model year in dataset — minimal age depreciation."
                ),
            }
        )

        km_delta = round(predicted_price - pred_map["low_km"], 0)
        avg_km_yr = round(float(base_payload["km_driven"]) / max(1, car_age), 0)
        factors.append(
            {
                "factor": "Odometer Usage",
                "value": f"{int(base_payload['km_driven']):,} km ({int(avg_km_yr):,} km/yr)",
                "impact_inr": km_delta,
                "direction": "positive" if km_delta > 0 else ("negative" if km_delta < 0 else "neutral"),
                "detail": (
                    "Lower-than-benchmark odometer mileage helps preserve resale value."
                    if km_delta >= 0
                    else f"Compared against a 30,000 km benchmark for the same vehicle."
                ),
            }
        )

        trans_delta = round(predicted_price - pred_map["alt_transmission"], 0)
        factors.append(
            {
                "factor": "Transmission Type",
                "value": base_payload["transmission"],
                "impact_inr": trans_delta,
                "direction": "positive" if trans_delta >= 0 else "negative",
                "detail": (
                    f"{base_payload['transmission']} commands a {'+' if trans_delta >= 0 else '-'}₹{abs(int(trans_delta)):,} difference vs {alt_trans} on this model."
                ),
            }
        )

        owner_delta = round(predicted_price - pred_map["alt_owner"], 0)
        factors.append(
            {
                "factor": "Ownership History",
                "value": base_payload["owner"],
                "impact_inr": owner_delta if base_payload["owner"] != "First Owner" else abs(owner_delta),
                "direction": "positive" if base_payload["owner"] == "First Owner" else "negative",
                "detail": (
                    f"First Owner retains ~₹{abs(int(owner_delta)):,} more value than Second Owner."
                    if base_payload["owner"] == "First Owner"
                    else f"Additional ownership transfers reduce valuation by ~₹{abs(int(owner_delta)):,} vs First Owner."
                ),
            }
        )

        used_specs = self._resolve_used_specs(base_payload)
        factors.append(
            {
                "factor": "Engine & Powertrain Specs",
                "value": f"{int(used_specs['engine_cc'])} CC · {used_specs['max_power_bhp']} bhp · {base_payload['fuel']}",
                "impact_inr": 0,
                "direction": "neutral",
                "detail": f"Evaluated with {used_specs['mileage_kmpl']} kmpl efficiency and {used_specs['seats']} seats.",
            }
        )

        return {
            "depreciation": {
                "car_age_years": car_age,
                "near_new_reference_price": round(near_new_price, 0),
                "total_depreciation_pct": round(total_dep_pct, 1),
                "annual_depreciation_pct": round(annual_dep_pct, 1),
                "projected_next_year_price": next_year_price,
                "projected_one_year_drop": one_year_drop,
                "segment_curve": self.analytics.get("segment_depreciation_curves", {}).get(
                    get_brand_category(base_payload["brand"]), []
                ),
            },
            "factors": factors,
            "specs_used": used_specs,
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run end-to-end prediction, uncertainty interval, and market insights."""
        df_feat = self._build_feature_df(payload)
        raw_pred = float(np.maximum(0.0, self.model.predict(df_feat)[0]))
        predicted_price = round(raw_pred, 0)

        # Statistically calibrated 80% Conformal Prediction Interval from 5-fold CV log residuals
        conf = self.metrics.get("conformal_interval", {})
        low_q = float(conf.get("lower_quantile", -0.22))
        high_q = float(conf.get("upper_quantile", 0.22))
        price_low = round(max(25000.0, raw_pred * math.exp(low_q)), 0)
        price_high = round(raw_pred * math.exp(high_q), 0)

        insights = self._compute_model_counterfactuals(payload, predicted_price)
        car_age = insights["depreciation"]["car_age_years"]

        # Market position vs catalog median for this model
        model_info = (
            self.analytics.get("catalog", {})
            .get(payload["brand"], {})
            .get("models", {})
            .get(payload["model"], {})
        )
        model_median = model_info.get("median_price")

        explanation = (
            f"Based on the trained {self.metrics.get('best_model', 'ML')} pipeline "
            f"(Test R² = {self.metrics['models'][0]['r2']:.3f}), this {payload['year']} "
            f"{payload['brand']} {payload['model']} ({payload['fuel']}, {payload['transmission']}, "
            f"{int(payload['km_driven']):,} km, {payload['owner']}) has an estimated fair market "
            f"resale value of ₹{int(predicted_price):,}. "
            f"The statistically calibrated 80% empirical interval spans ₹{int(price_low):,} to ₹{int(price_high):,}."
        )
        if car_age > 0:
            explanation += (
                f" Holding the vehicle for one additional year (+12,000 km) is projected to adjust "
                f"resale value to ~₹{int(insights['depreciation']['projected_next_year_price']):,}."
            )

        return {
            "predicted_price": predicted_price,
            "confidence_interval": {
                "low": price_low,
                "high": price_high,
                "coverage_pct": conf.get("coverage_target", 80.0),
                "method": "5-Fold Out-of-Fold Empirical Conformal Log-Residual Interval",
            },
            "model_used": self.metrics.get("best_model"),
            "brand_category": get_brand_category(payload["brand"]),
            "market_model_median_price": model_median,
            "depreciation": insights["depreciation"],
            "factors": insights["factors"],
            "specs_used": insights["specs_used"],
            "explanation": explanation,
        }
