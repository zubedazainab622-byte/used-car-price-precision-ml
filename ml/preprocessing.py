"""Data cleaning, feature engineering, vehicle-year validation, and leak-free preprocessing."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


def get_current_year() -> int:
    """Return the current calendar year dynamically."""
    return datetime.now().year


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

# Preserve legacy symbol name for compatibility, now anchored to 0, 1, 2, 3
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


def normalize_owner_label(owner: Any) -> str:
    """Normalize any owner label or code (0..3) into the canonical CarDekho owner string."""
    key = str(owner).strip().lower()
    if key in OWNER_ALIAS_MAP:
        return OWNER_ALIAS_MAP[key]
    if str(owner).strip() in OWNER_CODE_MAP:
        return str(owner).strip()
    return "First Owner"


def encode_owner_code(owner: Any) -> int:
    """Encode ownership consistently across the stack: First=0, Second=1, Third=2, Fourth+=3."""
    return OWNER_CODE_MAP[normalize_owner_label(owner)]

MULTI_WORD_MODELS = {
    ("Maruti", "Swift", "Dzire"),
    ("Maruti", "Wagon", "R"),
    ("Maruti", "Alto", "800"),
    ("Maruti", "Alto", "K10"),
    ("Maruti", "Vitara", "Brezza"),
    ("Maruti", "Grand", "Vitara"),
    ("Maruti", "Zen", "Estilo"),
    ("Maruti", "New", "Ertiga"),
    ("Hyundai", "Grand", "i10"),
    ("Hyundai", "i20", "Active"),
    ("Hyundai", "Santro", "Xing"),
    ("Hyundai", "Santa", "Fe"),
    ("Hyundai", "Aura", "SX"),
    ("Toyota", "Corolla", "Altis"),
    ("Toyota", "Etios", "Liva"),
    ("Toyota", "Etios", "Cross"),
    ("Toyota", "Land", "Cruiser"),
    ("Toyota", "Innova", "Crysta"),
    ("Tata", "Safari", "Storme"),
    ("Tata", "Indica", "Vista"),
    ("Tata", "Indica", "V2"),
    ("Tata", "Indigo", "eCS"),
    ("Tata", "Indigo", "CS"),
    ("Mahindra", "TUV", "300"),
    ("Mahindra", "KUV", "100"),
    ("Mahindra", "NuvoSport", "N8"),
    ("Mahindra", "Bolero", "Pik-Up"),
    ("Land", "Rover"),
    ("Range", "Rover"),
    ("Discovery", "Sport"),
    ("BMW", "3", "Series"),
    ("BMW", "5", "Series"),
    ("BMW", "7", "Series"),
    ("BMW", "6", "Series"),
    ("BMW", "1", "Series"),
    ("Honda", "City", "i-VTEC"),
    ("Honda", "Jazz", "Select"),
}

# Grounded Indian market launch years for modern models to prevent impossible combinations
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

NUMERIC_FEATURES = [
    "car_age",
    "km_driven",
    "avg_km_per_year",
    "owner_rank",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "seats",
]

# Note: ownership enters the ML pipeline strictly through ordered `owner_rank` (0, 1, 2, 3)
# with monotonic constraint (-1) rather than unconstrained OHE dummies so ownership
# monotonicity cannot be inverted by tree splits.
CATEGORICAL_OHE_FEATURES = [
    "brand",
    "brand_category",
    "fuel",
    "seller_type",
    "transmission",
]

MODEL_OHE_FEATURES = ["model"]
TARGET_ENCODED_FEATURES = ["model"]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_OHE_FEATURES + TARGET_ENCODED_FEATURES


def build_monotone_constraints(n_total_features: int) -> list[int]:
    """Enforce non-increasing price w.r.t. car_age (0), km_driven (1), avg_km_per_year (2), and owner_rank (3)."""
    constraints = [0] * n_total_features
    constraints[NUMERIC_FEATURES.index("car_age")] = -1
    constraints[NUMERIC_FEATURES.index("km_driven")] = -1
    constraints[NUMERIC_FEATURES.index("avg_km_per_year")] = -1
    constraints[NUMERIC_FEATURES.index("owner_rank")] = -1
    return constraints


class SklearnXGBRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn 1.6 wrapper for XGBRegressor with automatic monotonic constraints."""

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        subsample: float = 0.9,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
        enforce_monotonic: bool = True,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.enforce_monotonic = enforce_monotonic

    def fit(self, X: Any, y: Any) -> "SklearnXGBRegressor":
        from xgboost import XGBRegressor

        mc = tuple(build_monotone_constraints(X.shape[1])) if self.enforce_monotonic else None
        self.estimator_ = XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            objective="reg:squarederror",
            n_jobs=self.n_jobs,
            verbosity=0,
            monotone_constraints=mc,
        )
        self.estimator_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict(X), dtype=float)


class SklearnCatBoostRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn 1.6 compatible wrapper for CatBoostRegressor with monotonic constraints."""

    def __init__(
        self,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        depth: int = 6,
        l2_leaf_reg: float = 4.0,
        random_seed: int = 42,
        enforce_monotonic: bool = True,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.enforce_monotonic = enforce_monotonic

    def fit(self, X: Any, y: Any) -> "SklearnCatBoostRegressor":
        from catboost import CatBoostRegressor

        mc = build_monotone_constraints(X.shape[1]) if self.enforce_monotonic else None
        self.estimator_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_seed=self.random_seed,
            monotone_constraints=mc,
            verbose=0,
        )
        self.estimator_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict(X), dtype=float)


def extract_brand_and_model(full_name: str) -> tuple[str, str]:
    """Extract normalized brand and model family from raw CarDekho vehicle name."""
    cleaned = " ".join(str(full_name).strip().split())
    if not cleaned:
        return "Unknown", "Unknown"

    if cleaned.startswith("Land Rover "):
        brand = "Land Rover"
        rest = cleaned[len("Land Rover "):].split()
    elif cleaned.startswith("Ashok Leyland "):
        brand = "Ashok Leyland"
        rest = cleaned[len("Ashok Leyland "):].split()
    else:
        parts = cleaned.split()
        brand = parts[0]
        rest = parts[1:]

    if not rest:
        return brand, brand

    # Normalize Mercedes-Benz & Tata naming inconsistencies
    if brand == "Mercedes-Benz":
        if rest[0] == "B" and len(rest) >= 2 and rest[1] == "Class":
            return brand, "B-Class"
        if rest[0] == "GLA" and len(rest) >= 2 and rest[1] == "Class":
            return brand, "GLA"
        if rest[0] == "New" and len(rest) >= 2 and rest[1] == "C-Class":
            return brand, "C-Class"
    if brand == "Tata" and rest[0] == "New" and len(rest) >= 2 and rest[1] == "Safari":
        return brand, "Safari"

    if len(rest) >= 2:
        if (brand, rest[0], rest[1]) in MULTI_WORD_MODELS or (rest[0], rest[1]) in {
            ("Range", "Rover"),
            ("Discovery", "Sport"),
        }:
            return brand, f"{rest[0]} {rest[1]}"
        if rest[0] in {"3", "5", "6", "7", "1"} and rest[1] == "Series":
            return brand, f"{rest[0]} Series"

    return brand, rest[0]


def get_brand_category(brand: str) -> str:
    """Map automotive brand into an explicit domain market tier without target leakage."""
    if brand in LUXURY_BRANDS:
        return "Luxury"
    if brand in MID_RANGE_BRANDS:
        return "Mid-Range"
    return "Budget"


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


def _parse_leading_float(val: Any) -> float:
    """Parse leading numeric float from unit-annotated strings like '23.4 kmpl' or '1248 CC'."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    text = str(val).strip()
    if not text:
        return np.nan
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if not match:
        return np.nan
    num = float(match.group(0))
    return num if num > 0 else np.nan


def parse_torque_nm(val: Any) -> float:
    """Parse primary engine torque and normalize kgm values into Newton-meters (Nm)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    text = str(val).strip()
    if not text:
        return np.nan
    match = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    if not match:
        return np.nan
    num = float(match.group(0))
    if num <= 0:
        return np.nan
    if "kgm" in text.lower():
        num *= 9.80665
    return num if num < 1500 else np.nan


def clean_raw_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw CarDekho dataset, consolidate near-duplicates, remove anomalies, parse specs."""
    raw_rows = int(len(df))
    cleaned = df.drop_duplicates().copy()
    after_exact_dedup = int(len(cleaned))

    # Remove non-retail Test Drive Car entries
    cleaned = cleaned[cleaned["owner"] != "Test Drive Car"].copy()
    after_owner_filter = int(len(cleaned))

    # Remove impossible odometer typos (> 600,000 km or < 500 km on pre-2019 cars) & vintage <1994
    current_year = get_current_year()
    cleaned = cleaned[
        (cleaned["selling_price"] > 0)
        & (cleaned["km_driven"] > 0)
        & (cleaned["km_driven"] <= 600000)
        & ~((cleaned["km_driven"] < 500) & (cleaned["year"] <= 2018))
        & (cleaned["year"] >= 1994)
        & (cleaned["year"] <= current_year)
    ].copy()
    after_outlier_filter = int(len(cleaned))

    # Consolidate near-duplicate listings (same vehicle, year, km, fuel, seller, owner) via median price
    grp_cols = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner"]
    cleaned = cleaned.groupby(grp_cols, as_index=False, dropna=False).agg(
        {
            "selling_price": "median",
            "mileage": "first",
            "engine": "first",
            "max_power": "first",
            "torque": "first",
            "seats": "first",
        }
    )
    after_near_dedup = int(len(cleaned))

    brand_model = cleaned["name"].apply(extract_brand_and_model)
    cleaned["brand"] = brand_model.apply(lambda bm: bm[0])
    cleaned["model"] = brand_model.apply(lambda bm: bm[1])

    # Filter records violating known Indian launch years (if any corrupted rows exist)
    valid_launch_mask = cleaned.apply(
        lambda r: int(r["year"]) >= MODEL_LAUNCH_YEARS.get((r["brand"], r["model"]), 1994),
        axis=1,
    )
    cleaned = cleaned[valid_launch_mask].copy()
    after_launch_filter = int(len(cleaned))

    cleaned["mileage_kmpl"] = cleaned["mileage"].apply(_parse_leading_float)
    cleaned["engine_cc"] = cleaned["engine"].apply(_parse_leading_float)
    cleaned["max_power_bhp"] = cleaned["max_power"].apply(_parse_leading_float)
    cleaned["torque_nm"] = cleaned["torque"].apply(parse_torque_nm)
    cleaned["seats"] = pd.to_numeric(cleaned["seats"], errors="coerce")
    cleaned.loc[cleaned["seats"] <= 0, "seats"] = np.nan

    cleaning_stats = {
        "raw_rows": raw_rows,
        "duplicates_removed": raw_rows - after_exact_dedup,
        "near_duplicates_consolidated": after_outlier_filter - after_near_dedup,
        "test_drive_removed": after_exact_dedup - after_owner_filter,
        "outliers_removed": (after_owner_filter - after_outlier_filter)
        + (after_near_dedup - after_launch_filter),
        "clean_rows": after_launch_filter,
        "missing_mileage_imputed": int(cleaned["mileage_kmpl"].isna().sum()),
        "missing_engine_imputed": int(cleaned["engine_cc"].isna().sum()),
        "missing_power_imputed": int(cleaned["max_power_bhp"].isna().sum()),
        "missing_torque_imputed": int(cleaned["torque_nm"].isna().sum()),
        "missing_seats_imputed": int(cleaned["seats"].isna().sum()),
    }

    return cleaned.reset_index(drop=True), cleaning_stats


def engineer_features(
    df: pd.DataFrame, reference_year: int | None = None
) -> pd.DataFrame:
    """Create deterministic, leak-free domain features from prediction-time inputs."""
    active_year = reference_year if reference_year is not None else get_current_year()
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype(int)
    out["km_driven"] = pd.to_numeric(out["km_driven"], errors="coerce").astype(float)

    out["car_age"] = np.maximum(0, active_year - out["year"]).astype(float)
    effective_age = np.maximum(1.0, out["car_age"])
    out["avg_km_per_year"] = out["km_driven"] / effective_age

    out["owner"] = out["owner"].apply(normalize_owner_label)
    out["owner_rank"] = out["owner"].apply(encode_owner_code).astype(float)
    out["ownership_category"] = (
        out["owner"].map(OWNERSHIP_CATEGORY_MAP).fillna("First")
    )
    out["brand_category"] = out["brand"].apply(get_brand_category)

    for col in ("mileage_kmpl", "engine_cc", "max_power_bhp", "torque_nm", "seats"):
        if col not in out.columns:
            out[col] = np.nan
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


class VehicleSpecImputer(BaseEstimator, TransformerMixin):
    """Impute missing vehicle specs hierarchically using training-set medians only."""

    SPEC_COLS = ["mileage_kmpl", "engine_cc", "max_power_bhp", "torque_nm", "seats"]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "VehicleSpecImputer":
        df = X.copy()
        self.global_medians_: dict[str, float] = {
            col: float(df[col].median()) if col in df and df[col].notna().any() else 0.0
            for col in self.SPEC_COLS
        }
        self.bmf_medians_: dict[tuple[str, str, str], dict[str, float]] = {}
        self.bm_medians_: dict[tuple[str, str], dict[str, float]] = {}
        self.brand_medians_: dict[str, dict[str, float]] = {}

        if {"brand", "model", "fuel"}.issubset(df.columns):
            for key, grp in df.groupby(["brand", "model", "fuel"], dropna=False):
                self.bmf_medians_[key] = {
                    c: float(grp[c].median())
                    for c in self.SPEC_COLS
                    if c in grp and grp[c].notna().any()
                }
        if {"brand", "model"}.issubset(df.columns):
            for key, grp in df.groupby(["brand", "model"], dropna=False):
                self.bm_medians_[key] = {
                    c: float(grp[c].median())
                    for c in self.SPEC_COLS
                    if c in grp and grp[c].notna().any()
                }
        if "brand" in df.columns:
            for key, grp in df.groupby("brand", dropna=False):
                self.brand_medians_[key] = {
                    c: float(grp[c].median())
                    for c in self.SPEC_COLS
                    if c in grp and grp[c].notna().any()
                }
        return self

    def lookup_spec(self, brand: str, model: str, fuel: str, col: str) -> float:
        """Resolve typical specification via Brand+Model+Fuel -> Brand+Model -> Brand -> Global."""
        for lookup, key in (
            (self.bmf_medians_, (brand, model, fuel)),
            (self.bm_medians_, (brand, model)),
            (self.brand_medians_, brand),
        ):
            entry = lookup.get(key)
            if entry and col in entry and not np.isnan(entry[col]):
                return entry[col]
        return self.global_medians_[col]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.SPEC_COLS:
            if col not in out.columns:
                out[col] = np.nan
            missing_mask = out[col].isna() | (out[col] <= 0)
            if missing_mask.any():
                imputed_vals = [
                    self.lookup_spec(
                        str(row["brand"]),
                        str(row["model"]),
                        str(row["fuel"]),
                        col,
                    )
                    for _, row in out.loc[missing_mask].iterrows()
                ]
                out.loc[missing_mask, col] = imputed_vals

        return out[ALL_MODEL_FEATURES]


def build_feature_preprocessor() -> Pipeline:
    """Create the leak-free preprocessing Pipeline with OHE + cross-fitted TargetEncoder."""
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_OHE_FEATURES,
            ),
            (
                "model_ohe",
                OneHotEncoder(min_frequency=4, handle_unknown="ignore", sparse_output=False),
                MODEL_OHE_FEATURES,
            ),
            (
                "cat_target",
                TargetEncoder(
                    target_type="continuous", smooth=10.0, cv=5, random_state=42
                ),
                TARGET_ENCODED_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("spec_imputer", VehicleSpecImputer()),
            ("column_transformer", col_transformer),
        ]
    )
