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

from ml.preprocessing import engineer_features, get_brand_category, get_current_year

SAVED_MODEL_DIR = ML_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "best_model.joblib"
METRICS_PATH = SAVED_MODEL_DIR / "model_metrics.json"
ANALYTICS_PATH = SAVED_MODEL_DIR / "analytics_summary.json"

MIN_MODEL_RECORDS_FOR_BENCHMARK = 15
MIN_COMPARABLE_YEAR_RECORDS = 10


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

    def _build_feature_df(
        self, payload: dict[str, Any], current_year: int | None = None
    ) -> pd.DataFrame:
        active_year = current_year if current_year is not None else get_current_year()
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
        return engineer_features(pd.DataFrame([row]), reference_year=active_year)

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

    def _compute_reliable_market_benchmark(
        self, brand: str, model: str, year: int
    ) -> dict[str, Any] | None:
        """Compute comparable-year median only when sufficient reliable records exist."""
        model_info = (
            self.analytics.get("catalog", {})
            .get(brand, {})
            .get("models", {})
            .get(model)
        )
        if not model_info or int(model_info.get("count", 0)) < MIN_MODEL_RECORDS_FOR_BENCHMARK:
            return None

        by_year = model_info.get("by_year", {})
        comparable_prices: list[float] = []
        matched_years: list[int] = []
        for yr_str, yr_stats in by_year.items():
            yr_int = int(yr_str)
            if abs(yr_int - year) <= 2:
                prices = yr_stats.get("prices", [])
                if prices:
                    comparable_prices.extend(prices)
                    matched_years.append(yr_int)

        if len(comparable_prices) < MIN_COMPARABLE_YEAR_RECORDS:
            return None

        return {
            "median_price": round(float(np.median(comparable_prices)), 0),
            "sample_count": len(comparable_prices),
            "year_range": f"{min(matched_years)}–{max(matched_years)}"
            if min(matched_years) != max(matched_years)
            else str(min(matched_years)),
        }

    def _compute_model_counterfactuals(
        self, base_payload: dict[str, Any], predicted_price: float
    ) -> dict[str, Any]:
        """Compute one-feature-at-a-time ML sensitivities and model-driven depreciation."""
        current_year = get_current_year()
        dataset_summary = self.analytics.get("dataset_summary", {})
        max_dataset_year = int(dataset_summary.get("year_max", current_year))
        median_km = float(dataset_summary.get("median_km_driven", 60000.0))
        global_specs = dataset_summary.get("global_spec_medians", {})

        used_specs = self._resolve_used_specs(base_payload)
        full_base = {**base_payload, **used_specs}

        car_age = max(0, current_year - int(base_payload["year"]))
        projected_annual_km = round(float(base_payload["km_driven"]) / max(1, car_age))
        next_year_km = min(600000.0, float(base_payload["km_driven"]) + projected_annual_km)

        alt_trans = "Manual" if base_payload["transmission"] == "Automatic" else "Automatic"
        alt_owner = (
            "Second Owner"
            if base_payload["owner"] == "First Owner"
            else "First Owner"
        )
        baseline_year = max(int(base_payload["year"]), max_dataset_year)

        scenarios: list[tuple[str, dict[str, Any]]] = [
            # Depreciation forecast: +1 year older & +1 year of this vehicle's annual usage
            (
                "next_year",
                {
                    **full_base,
                    "year": int(base_payload["year"]) - 1,
                    "km_driven": next_year_km,
                },
            ),
            # Single-feature sensitivity 1: Year / Vehicle Age only (vs newest dataset year)
            ("age_baseline_year", {**full_base, "year": baseline_year}),
            # Single-feature sensitivity 2: Odometer Usage only (vs dataset median km)
            ("median_km", {**full_base, "km_driven": median_km}),
            # Single-feature sensitivity 3: Transmission only
            ("alt_transmission", {**full_base, "transmission": alt_trans}),
            # Single-feature sensitivity 4: Ownership History only
            ("alt_owner", {**full_base, "owner": alt_owner}),
            # Single-feature sensitivity 5: Engine & Powertrain specs only (vs dataset median specs)
            (
                "median_powertrain",
                {
                    **full_base,
                    "engine_cc": float(global_specs.get("engine_cc", used_specs["engine_cc"])),
                    "max_power_bhp": float(
                        global_specs.get("max_power_bhp", used_specs["max_power_bhp"])
                    ),
                    "mileage_kmpl": float(
                        global_specs.get("mileage_kmpl", used_specs["mileage_kmpl"])
                    ),
                    "seats": int(round(float(global_specs.get("seats", used_specs["seats"])))),
                },
            ),
        ]

        batch_df = pd.concat(
            [self._build_feature_df(p, current_year=current_year) for _, p in scenarios],
            ignore_index=True,
        )
        batch_preds = np.maximum(0.0, self.model.predict(batch_df))
        pred_map = {name: float(val) for (name, _), val in zip(scenarios, batch_preds)}

        # Depreciation metrics strictly derived from ML model predictions
        baseline_year_price = round(pred_map["age_baseline_year"], 0)
        if int(base_payload["year"]) < baseline_year and baseline_year_price > 0:
            cumulative_dep_pct = max(
                0.0, (1.0 - (predicted_price / baseline_year_price)) * 100.0
            )
        else:
            cumulative_dep_pct = 0.0

        next_year_price = round(pred_map["next_year"], 0)
        expected_price_diff = round(next_year_price - predicted_price, 0)
        one_year_drop = round(max(0.0, predicted_price - next_year_price), 0)
        one_year_dep_pct = (
            max(0.0, ((predicted_price - next_year_price) / predicted_price) * 100.0)
            if predicted_price > 0
            else 0.0
        )

        # One-feature-at-a-time model sensitivity factors
        age_delta = round(predicted_price - baseline_year_price, 0)
        km_delta = round(predicted_price - pred_map["median_km"], 0)
        trans_delta = round(predicted_price - pred_map["alt_transmission"], 0)
        owner_delta = round(predicted_price - pred_map["alt_owner"], 0)
        powertrain_delta = round(predicted_price - pred_map["median_powertrain"], 0)

        avg_km_yr = round(float(base_payload["km_driven"]) / max(1, car_age), 0)

        factors: list[dict[str, Any]] = [
            {
                "factor": "Vehicle Age",
                "value": f"{base_payload['year']} ({car_age} years old in {current_year})",
                "impact_inr": age_delta,
                "direction": "positive" if age_delta > 0 else ("negative" if age_delta < 0 else "neutral"),
                "detail": (
                    f"Changing only manufacturing year from {baseline_year} to {base_payload['year']} "
                    f"(holding mileage, specs, and ownership constant) shifts the model's estimate by "
                    f"{'+' if age_delta >= 0 else '-'}₹{abs(int(age_delta)):,}."
                    if int(base_payload["year"]) < baseline_year
                    else f"Matches the newest model year ({baseline_year}) in the training dataset."
                ),
            },
            {
                "factor": "Odometer Usage",
                "value": f"{int(base_payload['km_driven']):,} km (~{int(avg_km_yr):,} km/year)",
                "impact_inr": km_delta,
                "direction": "positive" if km_delta > 0 else ("negative" if km_delta < 0 else "neutral"),
                "detail": (
                    f"Changing only odometer reading relative to the dataset median ({int(median_km):,} km) "
                    f"adjusts the model's estimate by {'+' if km_delta >= 0 else '-'}₹{abs(int(km_delta)):,}."
                ),
            },
            {
                "factor": "Transmission",
                "value": base_payload["transmission"],
                "impact_inr": trans_delta,
                "direction": "positive" if trans_delta > 0 else ("negative" if trans_delta < 0 else "neutral"),
                "detail": (
                    f"Switching only transmission between {base_payload['transmission']} and {alt_trans} "
                    f"produces a {'+' if trans_delta >= 0 else '-'}₹{abs(int(trans_delta)):,} sensitivity in the model."
                ),
            },
            {
                "factor": "Ownership History",
                "value": base_payload["owner"],
                "impact_inr": owner_delta,
                "direction": "positive" if owner_delta > 0 else ("negative" if owner_delta < 0 else "neutral"),
                "detail": (
                    f"Changing only ownership between {base_payload['owner']} and {alt_owner} "
                    f"changes the model's prediction by {'+' if owner_delta >= 0 else '-'}₹{abs(int(owner_delta)):,}."
                ),
            },
            {
                "factor": "Engine and Powertrain Specifications",
                "value": f"{int(used_specs['engine_cc'])} CC · {used_specs['max_power_bhp']} bhp · {used_specs['mileage_kmpl']} kmpl · {base_payload['fuel']}",
                "impact_inr": powertrain_delta,
                "direction": "positive" if powertrain_delta > 0 else ("negative" if powertrain_delta < 0 else "neutral"),
                "detail": (
                    f"Comparing this powertrain ({int(used_specs['engine_cc'])} CC, {used_specs['max_power_bhp']} bhp) "
                    f"against dataset median specs ({int(global_specs.get('engine_cc', 1248))} CC, "
                    f"{round(float(global_specs.get('max_power_bhp', 82)), 1)} bhp) with all else constant "
                    f"shifts the model's estimate by {'+' if powertrain_delta >= 0 else '-'}₹{abs(int(powertrain_delta)):,}."
                ),
            },
        ]

        return {
            "depreciation": {
                "current_year": current_year,
                "car_age_years": car_age,
                "baseline_model_year": baseline_year,
                "baseline_year_price": baseline_year_price,
                "total_depreciation_pct": round(cumulative_dep_pct, 1),
                "one_year_depreciation_pct": round(one_year_dep_pct, 1),
                "projected_annual_km": projected_annual_km,
                "next_year_projected_km": int(round(next_year_km)),
                "projected_next_year_price": next_year_price,
                "expected_price_difference": expected_price_diff,
                "projected_one_year_drop": one_year_drop,
                "segment_curve": self.analytics.get("segment_depreciation_curves", {}).get(
                    get_brand_category(base_payload["brand"]), []
                ),
            },
            "factors": factors,
            "specs_used": used_specs,
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run end-to-end prediction, validated interval, and model-derived insights."""
        current_year = get_current_year()
        df_feat = self._build_feature_df(payload, current_year=current_year)
        raw_pred = float(np.maximum(0.0, self.model.predict(df_feat)[0]))
        predicted_price = round(raw_pred, 0)

        # Statistically validated conformal prediction interval from 5-fold CV + held-out test set
        conf = self.metrics.get("conformal_interval", {})
        is_validated = bool(conf.get("validated", False))
        low_q = float(conf.get("lower_quantile", -0.22))
        high_q = float(conf.get("upper_quantile", 0.22))
        price_low = round(max(25000.0, raw_pred * math.exp(low_q)), 0)
        price_high = round(raw_pred * math.exp(high_q), 0)

        insights = self._compute_model_counterfactuals(payload, predicted_price)
        car_age = insights["depreciation"]["car_age_years"]

        benchmark = self._compute_reliable_market_benchmark(
            payload["brand"], payload["model"], int(payload["year"])
        )

        explanation = (
            f"This is the estimated price at which this {payload['year']} {payload['brand']} "
            f"{payload['model']} ({car_age} years old, {int(payload['km_driven']):,} km, "
            f"{payload['fuel']}, {payload['transmission']}, {payload['owner']}) could potentially "
            f"be sold in the used-car market, based on the trained {self.metrics.get('best_model', 'ML')} "
            f"model (Test R² = {self.metrics['models'][0]['r2']:.3f})."
        )

        return {
            "predicted_price": predicted_price,
            "confidence_interval": {
                "low": price_low,
                "high": price_high,
                "coverage_pct": conf.get("coverage_target", 80.0) if is_validated else None,
                "empirical_test_coverage_pct": conf.get("empirical_test_coverage_pct"),
                "validated": is_validated,
                "method": "5-Fold Out-of-Fold Conformal Log-Residual Interval (Test-Set Validated)",
            },
            "model_used": self.metrics.get("best_model"),
            "brand_category": get_brand_category(payload["brand"]),
            "market_model_benchmark": benchmark,
            "market_model_median_price": benchmark["median_price"] if benchmark else None,
            "depreciation": insights["depreciation"],
            "factors": insights["factors"],
            "sensitivity_disclaimer": (
                "These figures are estimated ML model sensitivities calculated by changing one "
                "input feature at a time while keeping all other features constant. They are not "
                "guaranteed market price reductions."
            ),
            "specs_used": insights["specs_used"],
            "explanation": explanation,
        }
