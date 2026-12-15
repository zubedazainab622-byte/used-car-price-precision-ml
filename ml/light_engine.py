"""Lightweight pure-NumPy inference engine (zero sklearn/catboost/pandas runtime dependency)."""

from __future__ import annotations

import json
import math
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def get_current_year() -> int:
    """Return the current calendar year dynamically."""
    return datetime.now().year


MODEL_LAUNCH_YEARS: dict[tuple[str, str], int] = {
    ("Kia", "Seltos"): 2019,
    ("MG", "Hector"): 2019,
    ("Hyundai", "Venue"): 2019,
    ("Hyundai", "Creta"): 2015,
    ("Hyundai", "Grand i10"): 2013,
    ("Hyundai", "Xcent"): 2014,
    ("Hyundai", "EON"): 2011,
    ("Hyundai", "Elite"): 2014,
    ("Hyundai", "i20 Active"): 2015,
    ("Hyundai", "Tucson"): 2016,
    ("Maruti", "Vitara Brezza"): 2016,
    ("Maruti", "Baleno"): 2015,
    ("Maruti", "Ciaz"): 2014,
    ("Maruti", "Ignis"): 2017,
    ("Maruti", "S-Presso"): 2019,
    ("Maruti", "XL6"): 2019,
    ("Maruti", "Dzire"): 2017,
    ("Maruti", "S-Cross"): 2015,
    ("Maruti", "Celerio"): 2014,
    ("Maruti", "Alto 800"): 2012,
    ("Maruti", "Alto K10"): 2010,
    ("Maruti", "Ertiga"): 2012,
    ("Tata", "Harrier"): 2019,
    ("Tata", "Altroz"): 2020,
    ("Tata", "Nexon"): 2017,
    ("Tata", "Tigor"): 2017,
    ("Tata", "Tiago"): 2016,
    ("Tata", "Hexa"): 2017,
    ("Tata", "Zest"): 2014,
    ("Tata", "Bolt"): 2015,
    ("Mahindra", "XUV300"): 2019,
    ("Mahindra", "Marazzo"): 2018,
    ("Mahindra", "Alturas"): 2018,
    ("Mahindra", "TUV 300"): 2015,
    ("Mahindra", "KUV 100"): 2016,
    ("Mahindra", "XUV500"): 2011,
    ("Toyota", "Innova Crysta"): 2016,
    ("Toyota", "Glanza"): 2019,
    ("Toyota", "Yaris"): 2018,
    ("Honda", "WR-V"): 2017,
    ("Honda", "BR-V"): 2016,
    ("Honda", "Amaze"): 2013,
    ("Honda", "Mobilio"): 2014,
    ("Renault", "Triber"): 2019,
    ("Renault", "Captur"): 2017,
    ("Renault", "KWID"): 2015,
    ("Renault", "Lodgy"): 2015,
    ("Renault", "Duster"): 2012,
    ("Ford", "Freestyle"): 2018,
    ("Ford", "EcoSport"): 2013,
    ("Ford", "Aspire"): 2015,
    ("Volkswagen", "Ameo"): 2016,
    ("Volkswagen", "Tiguan"): 2017,
    ("Skoda", "Kodiaq"): 2017,
    ("Jeep", "Compass"): 2017,
    ("Datsun", "RediGO"): 2016,
    ("Datsun", "GO"): 2014,
    ("BMW", "X4"): 2019,
    ("BMW", "X7"): 2019,
    ("BMW", "6 Series"): 2018,
    ("Volvo", "XC40"): 2018,
    ("Volvo", "S90"): 2016,
    ("Jaguar", "XE"): 2016,
    ("Land Rover", "Discovery Sport"): 2015,
}


def get_valid_year_range(
    brand: str, model: str, dataset_min_year: int | None = None
) -> tuple[int, int]:
    """Return valid (min_year, max_year) for a vehicle model."""
    current_year = get_current_year()
    launch_min = MODEL_LAUNCH_YEARS.get((brand, model))
    if launch_min is not None:
        min_yr = launch_min
    elif dataset_min_year is not None:
        min_yr = int(dataset_min_year)
    else:
        min_yr = 1994
    return min_yr, current_year

LUXURY_BRANDS = {
    "Mercedes-Benz",
    "BMW",
    "Audi",
    "Jaguar",
    "Land Rover",
    "Volvo",
    "Lexus",
}

MID_RANGE_BRANDS = {
    "Toyota",
    "Honda",
    "Skoda",
    "Volkswagen",
    "Jeep",
    "MG",
    "Kia",
    "Isuzu",
    "Mitsubishi",
}

OWNER_CODE_MAP: dict[str, int] = {
    "First Owner": 0,
    "Second Owner": 1,
    "Third Owner": 2,
    "Fourth & Above Owner": 3,
}

OWNER_RANK_MAP = OWNER_CODE_MAP

OWNER_ALIAS_MAP: dict[str, str] = {
    "first owner": "First Owner",
    "first": "First Owner",
    "1st owner": "First Owner",
    "0": "First Owner",
    "second owner": "Second Owner",
    "second": "Second Owner",
    "2nd owner": "Second Owner",
    "1": "Second Owner",
    "third owner": "Third Owner",
    "third": "Third Owner",
    "3rd owner": "Third Owner",
    "2": "Third Owner",
    "fourth & above owner": "Fourth & Above Owner",
    "fourth owner or above": "Fourth & Above Owner",
    "fourth owner": "Fourth & Above Owner",
    "fourth & above": "Fourth & Above Owner",
    "fourth": "Fourth & Above Owner",
    "4th owner": "Fourth & Above Owner",
    "3": "Fourth & Above Owner",
}

OWNERSHIP_CATEGORY_MAP = {
    "First Owner": "First",
    "Second Owner": "Second",
    "Third Owner": "Third",
    "Fourth & Above Owner": "Fourth & Above",
}

OWNER_ORDERED_LABELS = [
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
]


def normalize_owner_label(owner: Any) -> str:
    """Normalize any owner string or integer code (0..3) to canonical CarDekho label."""
    key = str(owner).strip().lower()
    if key in OWNER_ALIAS_MAP:
        return OWNER_ALIAS_MAP[key]
    if str(owner).strip() in OWNER_CODE_MAP:
        return str(owner).strip()
    return "First Owner"


def encode_owner_code(owner: Any) -> int:
    """Return canonical numeric code: First=0, Second=1, Third=2, Fourth & Above=3."""
    return OWNER_CODE_MAP[normalize_owner_label(owner)]


# Value- and segment-aware ownership retention targets calibrated from CarDekho market
# segments without double-counting the ownership effect already learned by the base ML model.
OWNER_RETENTION_TARGETS = {
    "entry_budget": {  # First-owner valuation < ₹5,00,000
        "First Owner": 1.00,
        "Second Owner": 0.92,
        "Third Owner": 0.85,
        "Fourth & Above Owner": 0.78,
    },
    "compact_budget": {  # Budget brand, ₹5,00,000 <= First-owner < ₹10,00,000
        "First Owner": 1.00,
        "Second Owner": 0.88,
        "Third Owner": 0.80,
        "Fourth & Above Owner": 0.72,
    },
    "mid_range_compact": {  # Mid-Range brand, First-owner < ₹10,00,000
        "First Owner": 1.00,
        "Second Owner": 0.85,
        "Third Owner": 0.76,
        "Fourth & Above Owner": 0.68,
    },
    "higher_mid_suv": {  # ₹10,00,000 <= First-owner < ₹22,00,000 (e.g. Creta, Innova, Fortuner)
        "First Owner": 1.00,
        "Second Owner": 0.845,
        "Third Owner": 0.76,
        "Fourth & Above Owner": 0.68,
    },
    "luxury": {  # Luxury brand or >= ₹22,00,000 (anchored to CarDekho 15L+ -9.1% matched ratio)
        "First Owner": 1.00,
        "Second Owner": 0.909,
        "Third Owner": 0.83,
        "Fourth & Above Owner": 0.75,
    },
}


def resolve_owner_tier(brand: str, first_owner_price: float) -> str:
    """Classify vehicle into a market-value + brand-segment tier for ownership retention."""
    seg = get_brand_category(brand)
    if seg == "Luxury" or first_owner_price >= 2200000.0:
        return "luxury"
    if first_owner_price >= 1000000.0:
        return "higher_mid_suv"
    if seg == "Mid-Range":
        return "mid_range_compact"
    if first_owner_price >= 500000.0:
        return "compact_budget"
    return "entry_budget"


def apply_calibrated_owner_adjustment(
    p_first: float,
    p_raw: float,
    brand: str,
    owner: str,
    prev_effective_retention: float | None = None,
) -> dict[str, Any]:
    """Apply value- & segment-aware ownership retention without double-counting ML deduction."""
    owner_norm = normalize_owner_label(owner)
    owner_code = encode_owner_code(owner_norm)
    p_first_safe = max(float(p_first), 1.0)
    p_raw_safe = max(float(p_raw), 0.0)
    tier = resolve_owner_tier(brand, p_first_safe)
    tier_targets = OWNER_RETENTION_TARGETS[tier]
    target_ret = float(tier_targets.get(owner_norm, 1.0))

    if owner_code == 0:
        return {
            "owner": owner_norm,
            "owner_code": 0,
            "adjusted_price": round(p_first_safe, 0),
            "tier": tier,
            "target_retention": 1.0,
            "raw_ml_retention": 1.0,
            "effective_retention": 1.0,
            "raw_ml_deduction_inr": 0.0,
            "incremental_adjustment_inr": 0.0,
        }

    # Cap raw retention <= 1.0, then take the stricter of raw ML retention and segment target
    # so we NEVER double-count ownership depreciation already captured by the ML tree model.
    raw_ret = min(1.0, p_raw_safe / p_first_safe)
    eff_ret = min(raw_ret, target_ret)

    # Guarantee strict step-down from the preceding ownership tier (First > Second > Third > Fourth)
    # whenever the tree model plateaus on sparse leaves.
    if prev_effective_retention is not None and owner_code > 0:
        prev_label = OWNER_ORDERED_LABELS[owner_code - 1]
        prev_target = float(tier_targets[prev_label])
        step_ratio = target_ret / prev_target if prev_target > 0 else 0.92
        max_allowed_ret = prev_effective_retention * step_ratio
        eff_ret = min(eff_ret, max_allowed_ret)

    adjusted = round(p_first_safe * eff_ret, 0)
    raw_deduction = round(max(0.0, p_first_safe - p_raw_safe), 0)
    incremental = round(adjusted - min(p_first_safe, p_raw_safe), 0)

    return {
        "owner": owner_norm,
        "owner_code": owner_code,
        "adjusted_price": adjusted,
        "tier": tier,
        "target_retention": round(target_ret, 4),
        "raw_ml_retention": round(raw_ret, 4),
        "effective_retention": round(eff_ret, 4),
        "raw_ml_deduction_inr": raw_deduction,
        "incremental_adjustment_inr": incremental,
    }


def get_brand_category(brand: str) -> str:
    if brand in LUXURY_BRANDS:
        return "Luxury"
    if brand in MID_RANGE_BRANDS:
        return "Mid-Range"
    return "Budget"


def export_light_pipeline(
    best_model: Any,
    best_model_name: str,
    numeric_features: list[str],
    ohe_features: list[str],
    X_sample_df: Any,
    output_path: Path,
) -> dict[str, Any]:
    """Export fitted preprocessing + CatBoost/XGBoost model into pure-JSON artifact."""
    inner_pipe = best_model.regressor_
    prep = inner_pipe.named_steps["preprocessor"]
    spec_imp = prep.named_steps["spec_imputer"]
    ct = prep.named_steps["column_transformer"]
    est_wrapper = inner_pipe.named_steps["model"]

    # 1. Spec imputer lookup tables (convert tuple keys to pipe-delimited strings)
    spec_data = {
        "spec_cols": spec_imp.SPEC_COLS,
        "global_medians": spec_imp.global_medians_,
        "bmf_medians": {"|||".join(map(str, k)): v for k, v in spec_imp.bmf_medians_.items()},
        "bm_medians": {"|||".join(map(str, k)): v for k, v in spec_imp.bm_medians_.items()},
        "brand_medians": {str(k): v for k, v in spec_imp.brand_medians_.items()},
    }

    # 2. StandardScaler
    scaler = ct.named_transformers_["num"]
    scaler_data = {
        "features": numeric_features,
        "mean": [float(x) for x in scaler.mean_],
        "scale": [float(x) for x in scaler.scale_],
    }

    # 3. OneHotEncoders (build exact category -> local column index map using transform)
    cat_ohe = ct.named_transformers_["cat_ohe"]
    cat_ohe_width = len(cat_ohe.get_feature_names_out())
    cat_ohe_maps: list[dict[str, Any]] = []
    for col_idx, col_name in enumerate(ohe_features):
        mapping: dict[str, int] = {}
        for cat in cat_ohe.categories_[col_idx]:
            probe = [[c if i == col_idx else "__PROBE_UNK__" for i, c in enumerate(ohe_features)]]
            probe[0][col_idx] = cat
            vec = cat_ohe.transform(probe)[0]
            # Subtract unseen baseline
            unk_vec = cat_ohe.transform([["__PROBE_UNK__"] * len(ohe_features)])[0]
            diff = vec - unk_vec
            active = np.where(diff > 0.5)[0]
            if len(active) == 1:
                mapping[str(cat)] = int(active[0])
        cat_ohe_maps.append({"feature": col_name, "mapping": mapping})

    model_ohe = ct.named_transformers_["model_ohe"]
    model_ohe_width = len(model_ohe.get_feature_names_out())
    unk_model_vec = model_ohe.transform([["__PROBE_UNK_MODEL__"]])[0]
    unk_active = np.where(unk_model_vec > 0.5)[0]
    model_default_idx = int(unk_active[0]) if len(unk_active) == 1 else None
    model_ohe_map: dict[str, int] = {}
    for cat in model_ohe.categories_[0]:
        vec = model_ohe.transform([[cat]])[0]
        active = np.where(vec > 0.5)[0]
        if len(active) == 1:
            model_ohe_map[str(cat)] = int(active[0])

    # 4. TargetEncoder for model
    model_te = ct.named_transformers_["cat_target"]
    te_map: dict[str, float] = {}
    for cat in model_te.categories_[0]:
        val = float(model_te.transform([[cat]])[0, 0])
        te_map[str(cat)] = val
    te_default = float(model_te.transform([["__PROBE_UNK_MODEL__"]])[0, 0])

    # 5. Export tree model
    tree_est = getattr(est_wrapper, "estimator_", est_wrapper)
    model_payload: dict[str, Any]
    if tree_est.__class__.__name__ == "CatBoostRegressor":
        cb = tree_est
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_name = tf.name
        cb.save_model(tmp_name, format="json")
        with open(tmp_name, "r", encoding="utf-8") as f:
            cb_json = json.load(f)
        Path(tmp_name).unlink(missing_ok=True)
        model_payload = {
            "kind": "catboost_oblivious",
            "scale": float(cb_json["scale_and_bias"][0]),
            "bias": float(cb_json["scale_and_bias"][1][0]),
            "trees": [
                {
                    "leaf_values": [float(v) for v in t["leaf_values"]],
                    "splits": [
                        {
                            "f": int(sp["float_feature_index"]),
                            "b": float(sp["border"]),
                        }
                        for sp in t["splits"]
                    ],
                }
                for t in cb_json["oblivious_trees"]
            ],
        }
    elif tree_est.__class__.__name__ == "XGBRegressor":
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_name = tf.name
        tree_est.get_booster().save_model(tmp_name)
        with open(tmp_name, "r", encoding="utf-8") as f:
            xgb_json = json.load(f)
        Path(tmp_name).unlink(missing_ok=True)
        learner = xgb_json["learner"]
        base_score = float(str(learner["learner_model_param"]["base_score"]).strip("[]"))
        trees = []
        for t in learner["gradient_booster"]["model"]["trees"]:
            trees.append(
                {
                    "left": [int(x) for x in t["left_children"]],
                    "right": [int(x) for x in t["right_children"]],
                    "split_idx": [int(x) for x in t["split_indices"]],
                    "split_cond": [float(x) for x in t["split_conditions"]],
                    "default_left": [int(x) for x in t["default_left"]],
                    "base_weights": [float(x) for x in t["base_weights"]],
                }
            )
        model_payload = {
            "kind": "xgboost_trees",
            "base_score": base_score,
            "trees": trees,
        }
    else:
        raise ValueError(f"Unsupported model type for light export: {best_model_name}")

    artifact = {
        "model_name": best_model_name,
        "target_transform": "log1p_expm1",
        "spec_imputer": spec_data,
        "scaler": scaler_data,
        "cat_ohe": {"width": int(cat_ohe_width), "columns": cat_ohe_maps},
        "model_ohe": {
            "width": int(model_ohe_width),
            "default_idx": model_default_idx,
            "mapping": model_ohe_map,
        },
        "model_te": {"default_val": te_default, "mapping": te_map},
        "model": model_payload,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    return artifact


class LightInferenceEngine:
    """Pure-NumPy ML preprocessor + tree evaluator matching the full pipeline."""

    def __init__(self, artifact_path: Path) -> None:
        with open(artifact_path, "r", encoding="utf-8") as f:
            self.art = json.load(f)
        self.spec_imp = self.art["spec_imputer"]
        self.scaler = self.art["scaler"]
        self.cat_ohe = self.art["cat_ohe"]
        self.model_ohe = self.art["model_ohe"]
        self.model_te = self.art["model_te"]
        self.model = self.art["model"]

    def lookup_spec(self, brand: str, model: str, fuel: str, col: str) -> float:
        bmf_key = f"{brand}|||{model}|||{fuel}"
        bm_key = f"{brand}|||{model}"
        for tbl, key in (
            (self.spec_imp["bmf_medians"], bmf_key),
            (self.spec_imp["bm_medians"], bm_key),
            (self.spec_imp["brand_medians"], brand),
        ):
            entry = tbl.get(key)
            if entry and col in entry:
                return float(entry[col])
        return float(self.spec_imp["global_medians"][col])

    def _resolve_val(self, val: Any, brand: str, model: str, fuel: str, col: str) -> float:
        if val is not None:
            try:
                fval = float(val)
                if not math.isnan(fval) and fval > 0:
                    return fval
            except (TypeError, ValueError):
                pass
        return self.lookup_spec(brand, model, fuel, col)

    def _encode_row(self, row: dict[str, Any], active_year: int) -> np.ndarray:
        year = int(row["year"])
        km_driven = float(row["km_driven"])
        car_age = float(max(0, active_year - year))
        avg_km_per_year = km_driven / max(1.0, car_age)
        owner = normalize_owner_label(row.get("owner", "First Owner"))
        brand = str(row["brand"])
        model_name = str(row["model"])
        fuel = str(row["fuel"])

        enriched = {
            "car_age": car_age,
            "km_driven": km_driven,
            "avg_km_per_year": avg_km_per_year,
            "owner_rank": float(encode_owner_code(owner)),
            "mileage_kmpl": self._resolve_val(
                row.get("mileage_kmpl"), brand, model_name, fuel, "mileage_kmpl"
            ),
            "engine_cc": self._resolve_val(
                row.get("engine_cc"), brand, model_name, fuel, "engine_cc"
            ),
            "max_power_bhp": self._resolve_val(
                row.get("max_power_bhp"), brand, model_name, fuel, "max_power_bhp"
            ),
            "torque_nm": self._resolve_val(
                row.get("torque_nm"), brand, model_name, fuel, "torque_nm"
            ),
            "seats": self._resolve_val(
                row.get("seats"), brand, model_name, fuel, "seats"
            ),
            "brand": brand,
            "brand_category": get_brand_category(brand),
            "fuel": fuel,
            "seller_type": str(row["seller_type"]),
            "transmission": str(row["transmission"]),
            "ownership_category": OWNERSHIP_CATEGORY_MAP.get(owner, "First"),
            "model": model_name,
        }

        # Numeric scaled vector
        num_vals = np.array(
            [float(enriched[f]) for f in self.scaler["features"]], dtype=float
        )
        means = np.asarray(self.scaler["mean"], dtype=float)
        scales = np.asarray(self.scaler["scale"], dtype=float)
        num_scaled = (num_vals - means) / scales

        # Cat OHE vector
        cat_vec = np.zeros(self.cat_ohe["width"], dtype=float)
        for col_spec in self.cat_ohe["columns"]:
            idx = col_spec["mapping"].get(str(enriched[col_spec["feature"]]))
            if idx is not None:
                cat_vec[idx] = 1.0

        # Model OHE vector
        mod_vec = np.zeros(self.model_ohe["width"], dtype=float)
        m_idx = self.model_ohe["mapping"].get(model_name, self.model_ohe["default_idx"])
        if m_idx is not None:
            mod_vec[m_idx] = 1.0

        # Model TargetEncoder
        te_val = np.array(
            [float(self.model_te["mapping"].get(model_name, self.model_te["default_val"]))],
            dtype=float,
        )

        return np.concatenate([num_scaled, cat_vec, mod_vec, te_val])

    def predict_batch(self, rows: list[dict[str, Any]], active_year: int) -> np.ndarray:
        X = np.vstack([self._encode_row(r, active_year) for r in rows])
        kind = self.model["kind"]

        if kind == "catboost_oblivious":
            X32 = X.astype(np.float32)
            scale = float(self.model["scale"])
            preds_log = np.full(len(X32), float(self.model["bias"]), dtype=float)
            for tree in self.model["trees"]:
                idx = np.zeros(len(X32), dtype=int)
                for bit_i, sp in enumerate(tree["splits"]):
                    cond = (X32[:, sp["f"]] > np.float32(sp["b"])).astype(int)
                    idx += cond << bit_i
                preds_log += scale * np.asarray(tree["leaf_values"], dtype=float)[idx]
        elif kind == "xgboost_trees":
            X32 = X.astype(np.float32)
            preds_log = np.full(len(X32), np.float32(self.model["base_score"]), dtype=np.float32)
            for tree in self.model["trees"]:
                left = tree["left"]
                right = tree["right"]
                split_idx = tree["split_idx"]
                split_cond = np.asarray(tree["split_cond"], dtype=np.float32)
                weights = np.asarray(tree["base_weights"], dtype=np.float32)
                for row_i in range(len(X32)):
                    node = 0
                    while left[node] != -1:
                        feat_val = X32[row_i, split_idx[node]]
                        node = left[node] if feat_val < split_cond[node] else right[node]
                    preds_log[row_i] += weights[node]
            preds_log = preds_log.astype(np.float64)
        else:
            raise ValueError(f"Unsupported light model kind: {kind}")

        return np.maximum(0.0, np.expm1(preds_log))

    def predict_with_owner_calibration(
        self, rows: list[dict[str, Any]], active_year: int
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run ML model and apply strict-monotonic, non-double-counting owner calibration."""
        if not rows:
            return np.array([], dtype=float), []

        # Evaluate each vehicle across all 4 canonical ownership levels in order (0 -> 1 -> 2 -> 3)
        # so cumulative strict step-down holds identically regardless of which owner was queried.
        n = len(rows)
        expanded: list[dict[str, Any]] = []
        for ow_label in OWNER_ORDERED_LABELS:
            for r in rows:
                expanded.append({**r, "owner": ow_label})

        all_preds = self.predict_batch(expanded, active_year=active_year)
        adjusted = np.zeros(n, dtype=float)
        details: list[dict[str, Any]] = []

        for i, r in enumerate(rows):
            owner_norm = normalize_owner_label(r.get("owner", "First Owner"))
            target_code = encode_owner_code(owner_norm)
            p_first = float(all_preds[i])
            prev_ret: float | None = None
            selected_info: dict[str, Any] | None = None
            selected_raw = p_first

            for code_idx in range(target_code + 1):
                raw_val = float(all_preds[code_idx * n + i])
                info = apply_calibrated_owner_adjustment(
                    p_first=p_first,
                    p_raw=raw_val,
                    brand=str(r["brand"]),
                    owner=OWNER_ORDERED_LABELS[code_idx],
                    prev_effective_retention=prev_ret,
                )
                prev_ret = float(info["effective_retention"])
                if code_idx == target_code:
                    selected_info = info
                    selected_raw = raw_val

            assert selected_info is not None
            adjusted[i] = float(selected_info["adjusted_price"])
            details.append(
                {
                    **selected_info,
                    "first_owner_price": round(p_first, 0),
                    "raw_ml_price": round(selected_raw, 0),
                }
            )
        return adjusted, details
