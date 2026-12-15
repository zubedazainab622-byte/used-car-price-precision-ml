"""Real-time inference module powered by the pure-NumPy light_inference pipeline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.light_engine import (
    OWNER_CODE_MAP,
    LightInferenceEngine,
    encode_owner_code,
    get_brand_category,
    get_current_year,
    get_valid_year_range,
    normalize_owner_label,
)

SAVED_MODEL_DIR = ML_DIR / "saved_model"
LIGHT_MODEL_PATH = SAVED_MODEL_DIR / "light_inference.json"
METRICS_PATH = SAVED_MODEL_DIR / "model_metrics.json"
ANALYTICS_PATH = SAVED_MODEL_DIR / "analytics_summary.json"

MIN_MODEL_RECORDS_FOR_BENCHMARK = 15
MIN_COMPARABLE_YEAR_RECORDS = 10

OWNER_HIERARCHY = [
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
]

OWNER_EXPLANATIONS = {
    "First Owner": (
        "First Owner: Highest resale attractiveness and buyer confidence with complete single-owner service history."
    ),
    "Second Owner": (
        "Second Owner: Additional ownership-related depreciation due to transfer history and perceived wear risk."
    ),
    "Third Owner": (
        "Third Owner: Higher resale depreciation as multiple ownership transfers narrow the pool of retail buyers."
    ),
    "Fourth & Above Owner": (
        "Fourth & Above Owner: Further reduction in buyer confidence and resale attractiveness compared to earlier owners."
    ),
}


class PricePredictor:
    """Singleton-friendly predictor loading exported ML pipeline and calibration metadata."""

    def __init__(self) -> None:
        self.engine: LightInferenceEngine | None = None
        self.metrics: dict[str, Any] = {}
        self.analytics: dict[str, Any] = {}
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load exported light ML pipeline, metrics JSON, and analytics summary JSON."""
        if not LIGHT_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Exported ML pipeline not found at {LIGHT_MODEL_PATH}. Run ml/train.py first."
            )
        self.engine = LightInferenceEngine(LIGHT_MODEL_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            self.metrics = json.load(f)
        with open(ANALYTICS_PATH, "r", encoding="utf-8") as f:
            self.analytics = json.load(f)

    @property
    def is_ready(self) -> bool:
        return self.engine is not None

    def validate_vehicle_inputs(self, payload: dict[str, Any]) -> None:
        """Validate brand, model, manufacturing year, and fuel availability."""
        brand = payload["brand"]
        model = payload["model"]
        year = int(payload["year"])
        fuel = payload["fuel"]

        catalog = self.analytics.get("catalog", {})
        brand_info = catalog.get(brand)
        if brand_info is not None and model not in brand_info.get("models", {}):
            raise ValueError(
                f"Model '{model}' is not valid for brand '{brand}' in the CarDekho catalog."
            )

        model_info = brand_info.get("models", {}).get(model) if brand_info else None
        dataset_min_yr = model_info.get("min_year") if model_info else None
        valid_min, valid_max = get_valid_year_range(
            brand, model, dataset_min_year=dataset_min_yr
        )
        if year < valid_min or year > valid_max:
            raise ValueError(
                f"Invalid manufacturing year {year} for {brand} {model}. "
                f"Valid availability range for {brand} {model} is {valid_min}–{valid_max}."
            )

        if model_info and model_info.get("fuels") and fuel not in model_info["fuels"]:
            supported = ", ".join(model_info["fuels"])
            raise ValueError(
                f"Fuel type '{fuel}' is not supported for {brand} {model}. "
                f"Available fuel options in training data: {supported}."
            )

    def _resolve_used_specs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return exact vehicle specs passed or imputed by the training-set spec imputer."""
        assert self.engine is not None
        brand = payload["brand"]
        model = payload["model"]
        fuel = payload["fuel"]
        return {
            "mileage_kmpl": round(
                float(
                    payload.get("mileage_kmpl")
                    or self.engine.lookup_spec(brand, model, fuel, "mileage_kmpl")
                ),
                1,
            ),
            "engine_cc": round(
                float(
                    payload.get("engine_cc")
                    or self.engine.lookup_spec(brand, model, fuel, "engine_cc")
                ),
                0,
            ),
            "max_power_bhp": round(
                float(
                    payload.get("max_power_bhp")
                    or self.engine.lookup_spec(brand, model, fuel, "max_power_bhp")
                ),
                1,
            ),
            "torque_nm": round(
                float(
                    payload.get("torque_nm")
                    or self.engine.lookup_spec(brand, model, fuel, "torque_nm")
                ),
                1,
            ),
            "seats": int(
                round(
                    float(
                        payload.get("seats")
                        or self.engine.lookup_spec(brand, model, fuel, "seats")
                    )
                )
            ),
        }

    def _compute_reliable_market_benchmark(
        self, brand: str, model: str, year: int
    ) -> dict[str, Any] | None:
        """Compute age-matched dataset median only when sufficient reliable records exist."""
        model_info = (
            self.analytics.get("catalog", {})
            .get(brand, {})
            .get("models", {})
            .get(model)
        )
        if not model_info or int(model_info.get("count", 0)) < MIN_MODEL_RECORDS_FOR_BENCHMARK:
            return None

        dataset_summary = self.analytics.get("dataset_summary", {})
        current_year = get_current_year()
        ds_ref_year = int(
            dataset_summary.get(
                "training_age_reference_year",
                dataset_summary.get("year_max", current_year),
            )
        )
        query_age = max(0, current_year - int(year))

        by_year = model_info.get("by_year", {})
        comparable_prices: list[float] = []
        matched_ages: list[int] = []
        for yr_str, yr_stats in by_year.items():
            yr_int = int(yr_str)
            listing_age = max(0, ds_ref_year - yr_int)
            if abs(listing_age - query_age) <= 2:
                prices = yr_stats.get("prices", [])
                if prices:
                    comparable_prices.extend(prices)
                    matched_ages.append(listing_age)

        if len(comparable_prices) < MIN_COMPARABLE_YEAR_RECORDS:
            return None

        sorted_p = sorted(comparable_prices)
        mid = len(sorted_p) // 2
        med = sorted_p[mid] if len(sorted_p) % 2 == 1 else (sorted_p[mid - 1] + sorted_p[mid]) / 2.0
        age_span = (
            f"{min(matched_ages)}–{max(matched_ages)} yr age"
            if min(matched_ages) != max(matched_ages)
            else f"{min(matched_ages)} yr age"
        )
        return {
            "median_price": round(float(med), 0),
            "sample_count": len(comparable_prices),
            "year_range": age_span,
        }

    def _assess_reliability(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Flag low-sample models and out-of-distribution inputs honestly."""
        brand = payload["brand"]
        model = payload["model"]
        year = int(payload["year"])
        km = int(payload["km_driven"])
        fuel = payload["fuel"]
        transmission = payload["transmission"]

        dataset_summary = self.analytics.get("dataset_summary", {})
        current_year = get_current_year()
        ds_max_year = int(dataset_summary.get("year_max", 2020))
        ds_min_year = int(dataset_summary.get("year_min", 1994))
        ds_ref_year = int(dataset_summary.get("training_age_reference_year", ds_max_year))
        max_trained_age = max(1, ds_ref_year - ds_min_year)
        query_age = max(0, current_year - year)
        model_info = (
            self.analytics.get("catalog", {})
            .get(brand, {})
            .get("models", {})
            .get(model)
        )

        warnings: list[str] = []
        is_low_sample = False
        is_ood = False
        record_count = int(model_info.get("count", 0)) if model_info else 0

        if not model_info:
            is_low_sample = True
            is_ood = True
            warnings.append(
                f"'{brand} {model}' was not found in the cleaned training catalog; prediction relies on general brand/spec patterns."
            )
        else:
            if record_count < 10:
                is_low_sample = True
                warnings.append(
                    f"Limited training data: only {record_count} cleaned listing(s) exist for {brand} {model}. Prediction may be less reliable."
                )

            if year > ds_max_year:
                is_ood = True
                warnings.append(
                    f"Manufacturing year {year} ({query_age} yrs old in {current_year}) is newer than the {ds_max_year} CarDekho dataset cutoff; valuation maps its {current_year} age onto {ds_max_year} depreciation curves without post-{ds_max_year} showroom inflation."
                )
            elif query_age > max_trained_age:
                is_ood = True
                warnings.append(
                    f"Vehicle age ({query_age} yrs in {current_year}) exceeds the maximum trained age ({max_trained_age} yrs)."
                )

            if fuel not in model_info.get("fuels", []):
                is_ood = True
                warnings.append(
                    f"Fuel type '{fuel}' was not observed for {brand} {model} in the training dataset."
                )
            if transmission not in model_info.get("transmissions", []):
                is_ood = True
                warnings.append(
                    f"Transmission '{transmission}' was not observed for {brand} {model} in the training dataset."
                )
            if km > int(model_info.get("max_km", 600000)):
                is_ood = True
                warnings.append(
                    f"Odometer ({km:,} km) exceeds the maximum observed for {brand} {model} ({int(model_info['max_km']):,} km) in training data."
                )

        if get_brand_category(brand) == "Luxury":
            warnings.append(
                "Luxury segment vehicles have lower sample density and wider resale variance in the CarDekho dataset."
            )

        if is_ood or is_low_sample:
            level = (
                "low"
                if (record_count < 10 or query_age > max_trained_age)
                else "moderate"
            )
        elif record_count < 20:
            level = "moderate"
        else:
            level = "high"

        return {
            "level": level,
            "model_record_count": record_count,
            "is_low_sample": is_low_sample,
            "is_out_of_distribution": is_ood,
            "warnings": warnings,
        }

    def _get_shap_weight_lookup(self) -> dict[str, float]:
        """Map logical feature names to global TreeSHAP importance percentages."""
        return {
            item["feature"]: float(item["importance_pct"])
            for item in self.metrics.get("feature_importance", [])
        }

    def _compute_model_counterfactuals(
        self,
        base_payload: dict[str, Any],
        predicted_price: float,
        owner_detail: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute single-feature sensitivities, owner comparison table, and depreciation."""
        assert self.engine is not None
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
        baseline_year = max(int(base_payload["year"]), current_year)

        scenarios: list[tuple[str, dict[str, Any]]] = [
            (
                "next_year",
                {
                    **full_base,
                    "year": int(base_payload["year"]) - 1,
                    "km_driven": next_year_km,
                },
            ),
            ("age_baseline_year", {**full_base, "year": baseline_year}),
            ("median_km", {**full_base, "km_driven": median_km}),
            ("alt_transmission", {**full_base, "transmission": alt_trans}),
            ("alt_owner", {**full_base, "owner": alt_owner}),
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
                    "torque_nm": float(global_specs.get("torque_nm", used_specs["torque_nm"])),
                    "seats": int(round(float(global_specs.get("seats", used_specs["seats"])))),
                },
            ),
        ]
        # Add all 4 ownership scenarios for transparent comparison table
        for own_opt in OWNER_HIERARCHY:
            scenarios.append((f"owner_{own_opt}", {**full_base, "owner": own_opt}))

        batch_preds, _ = self.engine.predict_with_owner_calibration(
            [p for _, p in scenarios], active_year=current_year
        )
        pred_map = {name: float(val) for (name, _), val in zip(scenarios, batch_preds)}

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

        age_delta = round(predicted_price - baseline_year_price, 0)
        km_delta = round(predicted_price - pred_map["median_km"], 0)
        trans_delta = round(predicted_price - pred_map["alt_transmission"], 0)
        owner_delta = round(predicted_price - pred_map["alt_owner"], 0)
        powertrain_delta = round(predicted_price - pred_map["median_powertrain"], 0)

        avg_km_yr = round(float(base_payload["km_driven"]) / max(1, car_age), 0)
        shap_weights = self._get_shap_weight_lookup()

        # Ownership comparison table & deduction vs First Owner
        first_owner_price = round(pred_map["owner_First Owner"], 0)
        owner_comparison = []
        for own_opt in OWNER_HIERARCHY:
            own_price = round(pred_map[f"owner_{own_opt}"], 0)
            diff_inr = round(own_price - first_owner_price, 0)
            diff_pct = (
                round((diff_inr / first_owner_price) * 100.0, 1)
                if first_owner_price > 0
                else 0.0
            )
            owner_comparison.append(
                {
                    "owner": own_opt,
                    "owner_code": encode_owner_code(own_opt),
                    "predicted_price": own_price,
                    "difference_from_first_inr": diff_inr,
                    "difference_from_first_pct": diff_pct,
                    "is_selected": own_opt == base_payload["owner"],
                }
            )

        deduction_from_first_inr = round(first_owner_price - predicted_price, 0)
        deduction_from_first_pct = (
            round((deduction_from_first_inr / first_owner_price) * 100.0, 1)
            if first_owner_price > 0
            else 0.0
        )

        ownership_insights = {
            "selected_owner": base_payload["owner"],
            "owner_code": encode_owner_code(base_payload["owner"]),
            "owner_encoding": OWNER_CODE_MAP,
            "first_owner_price": first_owner_price,
            "deduction_from_first_inr": deduction_from_first_inr,
            "deduction_from_first_pct": deduction_from_first_pct,
            "raw_ml_owner_deduction_inr": owner_detail.get("raw_ml_deduction_inr", 0.0),
            "calibrated_incremental_adjustment_inr": owner_detail.get(
                "incremental_adjustment_inr", 0.0
            ),
            "value_segment_tier": owner_detail.get("tier"),
            "effective_retention_pct": round(
                float(owner_detail.get("effective_retention", 1.0)) * 100.0, 1
            ),
            "explanation": OWNER_EXPLANATIONS.get(base_payload["owner"], ""),
            "comparison_table": owner_comparison,
        }

        # Generate grounded plain-English statements derived strictly from actual model sensitivities
        age_summary = (
            f"Vehicle age ({car_age} years) reduced the estimated value by ₹{abs(int(age_delta)):,} relative to a {baseline_year} model year."
            if age_delta < 0
            else f"Vehicle age ({car_age} years) did not reduce value relative to the {baseline_year} reference year."
        )
        km_summary = (
            f"Lower kilometres driven ({int(base_payload['km_driven']):,} km vs {int(median_km):,} km market median) supported a higher valuation (+₹{abs(int(km_delta)):,})."
            if km_delta >= 0
            else f"Higher kilometres driven ({int(base_payload['km_driven']):,} km vs {int(median_km):,} km market median) reduced the valuation by ₹{abs(int(km_delta)):,}."
        )
        if base_payload["owner"] == "First Owner":
            owner_summary = (
                f"First ownership positively influenced the valuation (+₹{abs(int(owner_delta)):,} vs Second Owner)."
            )
        else:
            owner_summary = (
                f"{base_payload['owner']} reduced the valuation by ₹{abs(int(deduction_from_first_inr)):,} "
                f"(-{deduction_from_first_pct:.1f}%) compared to an identical First Owner vehicle."
            )
        trans_summary = (
            f"Fuel type ({base_payload['fuel']}) and {base_payload['transmission']} transmission affected the market valuation ({'+' if trans_delta >= 0 else '-'}₹{abs(int(trans_delta)):,} vs {alt_trans})."
        )
        power_summary = (
            f"Engine & powertrain specifications ({int(used_specs['engine_cc'])} CC, {used_specs['max_power_bhp']} bhp, {int(used_specs['torque_nm'])} Nm) shifted the estimate by {'+' if powertrain_delta >= 0 else '-'}₹{abs(int(powertrain_delta)):,} vs market-median specs."
        )

        factors: list[dict[str, Any]] = [
            {
                "factor": "Vehicle Age",
                "value": f"{base_payload['year']} ({car_age} years old in {current_year})",
                "impact_inr": age_delta,
                "shap_weight_pct": shap_weights.get("Vehicle Age"),
                "direction": "positive" if age_delta > 0 else ("negative" if age_delta < 0 else "neutral"),
                "summary": age_summary,
                "detail": (
                    f"Single-feature change: shifting only manufacturing year from {baseline_year} to {base_payload['year']} "
                    f"(holding mileage, specs, and ownership constant) shifts the model prediction by "
                    f"{'+' if age_delta >= 0 else '-'}₹{abs(int(age_delta)):,}."
                ),
            },
            {
                "factor": "Odometer Usage",
                "value": f"{int(base_payload['km_driven']):,} km (~{int(avg_km_yr):,} km/year)",
                "impact_inr": km_delta,
                "shap_weight_pct": shap_weights.get("Kilometers Driven & Usage"),
                "direction": "positive" if km_delta > 0 else ("negative" if km_delta < 0 else "neutral"),
                "summary": km_summary,
                "detail": (
                    f"Single-feature change: comparing {int(base_payload['km_driven']):,} km against the dataset median "
                    f"({int(median_km):,} km) adjusts the model prediction by {'+' if km_delta >= 0 else '-'}₹{abs(int(km_delta)):,}."
                ),
            },
            {
                "factor": "Transmission",
                "value": f"{base_payload['transmission']} · {base_payload['fuel']}",
                "impact_inr": trans_delta,
                "shap_weight_pct": shap_weights.get("Transmission"),
                "direction": "positive" if trans_delta > 0 else ("negative" if trans_delta < 0 else "neutral"),
                "summary": trans_summary,
                "detail": (
                    f"Single-feature change: switching only transmission between {base_payload['transmission']} and {alt_trans} "
                    f"shifts the model estimate by {'+' if trans_delta >= 0 else '-'}₹{abs(int(trans_delta)):,}."
                ),
            },
            {
                "factor": "Ownership History",
                "value": base_payload["owner"],
                "impact_inr": owner_delta,
                "shap_weight_pct": shap_weights.get("Previous Owners"),
                "direction": "positive" if base_payload["owner"] == "First Owner" else "negative",
                "summary": owner_summary,
                "detail": (
                    f"Single-feature change (with segment-calibrated ownership depreciation): comparing {base_payload['owner']} vs "
                    f"{alt_owner} shifts the valuation by {'+' if owner_delta >= 0 else '-'}₹{abs(int(owner_delta)):,}."
                ),
            },
            {
                "factor": "Engine and Powertrain Specifications",
                "value": f"{int(used_specs['engine_cc'])} CC · {used_specs['max_power_bhp']} bhp · {int(used_specs['torque_nm'])} Nm · {used_specs['mileage_kmpl']} kmpl",
                "impact_inr": powertrain_delta,
                "shap_weight_pct": round(
                    float(shap_weights.get("Engine Capacity (CC)", 0.0))
                    + float(shap_weights.get("Max Power & Torque", 0.0)),
                    2,
                )
                or None,
                "direction": "positive" if powertrain_delta > 0 else ("negative" if powertrain_delta < 0 else "neutral"),
                "summary": power_summary,
                "detail": (
                    f"Single-feature comparison against dataset median specs ({int(global_specs.get('engine_cc', 1248))} CC, "
                    f"{round(float(global_specs.get('max_power_bhp', 82)), 1)} bhp) with all else constant."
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
            "ownership_insights": ownership_insights,
            "factors": factors,
            "specs_used": used_specs,
            "summary_bullets": [age_summary, km_summary, owner_summary, trans_summary],
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate vehicle inputs, run ML + owner-calibrated inference, and assemble insights."""
        assert self.engine is not None
        canonical_owner = normalize_owner_label(payload.get("owner", "First Owner"))
        owner_code = encode_owner_code(canonical_owner)
        normalized_payload = {**payload, "owner": canonical_owner}
        self.validate_vehicle_inputs(normalized_payload)

        current_year = get_current_year()
        pred_arr, details = self.engine.predict_with_owner_calibration(
            [normalized_payload], active_year=current_year
        )
        raw_pred = float(pred_arr[0])
        owner_detail = details[0]
        predicted_price = round(raw_pred, 0)

        conf = self.metrics.get("conformal_interval", {})
        is_validated = bool(conf.get("validated", False))
        low_q = float(conf.get("lower_quantile", -0.22))
        high_q = float(conf.get("upper_quantile", 0.22))
        price_low = round(max(25000.0, raw_pred * math.exp(low_q)), 0)
        price_high = round(raw_pred * math.exp(high_q), 0)

        insights = self._compute_model_counterfactuals(
            normalized_payload, predicted_price, owner_detail
        )
        car_age = insights["depreciation"]["car_age_years"]

        benchmark = self._compute_reliable_market_benchmark(
            normalized_payload["brand"], normalized_payload["model"], int(normalized_payload["year"])
        )
        reliability = self._assess_reliability(normalized_payload)

        catalog = self.analytics.get("catalog", {})
        brand_info = catalog.get(normalized_payload["brand"], {})
        model_info = brand_info.get("models", {}).get(normalized_payload["model"], {})

        brand_model_insights = {
            "brand": normalized_payload["brand"],
            "model": normalized_payload["model"],
            "brand_category": get_brand_category(normalized_payload["brand"]),
            "brand_listing_count": int(brand_info.get("count", 0)),
            "model_listing_count": int(model_info.get("count", 0)),
            "observed_year_range": (
                f"{model_info['min_year']}–{model_info['max_year']}"
                if model_info.get("min_year")
                else None
            ),
            "available_fuels": model_info.get("fuels", []),
            "available_transmissions": model_info.get("transmissions", []),
            "comparable_benchmark": benchmark,
        }

        explanation = (
            f"This is the estimated price at which this {normalized_payload['year']} {normalized_payload['brand']} "
            f"{normalized_payload['model']} ({car_age} years old, {int(normalized_payload['km_driven']):,} km, "
            f"{normalized_payload['fuel']}, {normalized_payload['transmission']}, {canonical_owner}) could potentially "
            f"be sold in the used-car market, based on the trained {self.metrics.get('best_model', 'ML')} "
            f"model (Test R² = {self.metrics['models'][0]['r2']:.3f}) with calibrated ownership depreciation."
        )

        return {
            "predicted_price": predicted_price,
            "min_expected_price": price_low,
            "max_expected_price": price_high,
            "owner": canonical_owner,
            "owner_code": owner_code,
            "confidence_interval": {
                "low": price_low,
                "high": price_high,
                "coverage_pct": conf.get("coverage_target", 80.0) if is_validated else None,
                "empirical_test_coverage_pct": conf.get("empirical_test_coverage_pct"),
                "validated": is_validated,
                "method": "5-Fold Out-of-Fold Conformal Log-Residual Interval (Test-Set Validated)",
            },
            "model_used": self.metrics.get("best_model"),
            "brand_category": get_brand_category(normalized_payload["brand"]),
            "brand_model_insights": brand_model_insights,
            "market_model_benchmark": benchmark,
            "market_model_median_price": benchmark["median_price"] if benchmark else None,
            "reliability": reliability,
            "ownership_insights": insights["ownership_insights"],
            "depreciation": insights["depreciation"],
            "factors": insights["factors"],
            "summary_bullets": insights["summary_bullets"],
            "sensitivity_disclaimer": (
                "These figures are estimated ML model sensitivities calculated by changing one "
                "input feature at a time while keeping all other features constant. They are not "
                "guaranteed market price reductions."
            ),
            "specs_used": insights["specs_used"],
            "explanation": explanation,
        }
