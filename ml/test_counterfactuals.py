"""Automated counterfactual & monotonicity test suite for Used Car Price Precision."""

from __future__ import annotations

import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.light_engine import OWNER_CODE_MAP, encode_owner_code, normalize_owner_label
from ml.predict import OWNER_HIERARCHY, PricePredictor


BENCHMARK_VEHICLES = [
    {
        "label": "Maruti Swift (2017, Diesel, Manual, 48k km)",
        "brand": "Maruti",
        "model": "Swift",
        "year": 2017,
        "km_driven": 48000,
        "fuel": "Diesel",
        "transmission": "Manual",
        "seller_type": "Individual",
    },
    {
        "label": "Hyundai Creta (2023, Diesel, Automatic, 25k km)",
        "brand": "Hyundai",
        "model": "Creta",
        "year": 2023,
        "km_driven": 25000,
        "fuel": "Diesel",
        "transmission": "Automatic",
        "seller_type": "Individual",
    },
    {
        "label": "Honda City (2016, Petrol, Manual, 55k km)",
        "brand": "Honda",
        "model": "City",
        "year": 2016,
        "km_driven": 55000,
        "fuel": "Petrol",
        "transmission": "Manual",
        "seller_type": "Individual",
    },
    {
        "label": "Tata Indigo (2017, Petrol, Manual, 50k km)",
        "brand": "Tata",
        "model": "Indigo",
        "year": 2017,
        "km_driven": 50000,
        "fuel": "Petrol",
        "transmission": "Manual",
        "seller_type": "Individual",
    },
    {
        "label": "BMW 3 Series (2018, Diesel, Automatic, 29k km)",
        "brand": "BMW",
        "model": "3 Series",
        "year": 2018,
        "km_driven": 29000,
        "fuel": "Diesel",
        "transmission": "Automatic",
        "seller_type": "Individual",
    },
]


def test_owner_encoding() -> None:
    """Verify consistent 0, 1, 2, 3 encoding across canonical names, aliases, and numeric codes."""
    assert OWNER_CODE_MAP == {
        "First Owner": 0,
        "Second Owner": 1,
        "Third Owner": 2,
        "Fourth & Above Owner": 3,
    }
    assert encode_owner_code("First Owner") == 0
    assert encode_owner_code("Second Owner") == 1
    assert encode_owner_code("Third Owner") == 2
    assert encode_owner_code("Fourth & Above Owner") == 3
    assert encode_owner_code("Fourth Owner or Above") == 3
    assert encode_owner_code("3") == 3
    assert normalize_owner_label(2) == "Third Owner"
    print("PASS: Owner encoding (0=First, 1=Second, 2=Third, 3=Fourth & Above)")


def run_counterfactual_suite() -> None:
    """Execute ownership, odometer, and age monotonicity counterfactual tests."""
    test_owner_encoding()
    predictor = PricePredictor()

    print("\n=== OWNERSHIP COUNTERFACTUAL COMPARISON TABLES (SINGLE VEHICLE, OWNER ONLY VARIED) ===")
    for spec in BENCHMARK_VEHICLES:
        base = {k: v for k, v in spec.items() if k != "label"}
        used_specs = predictor._resolve_used_specs(base)
        full_payload = {**base, **used_specs}

        prices: list[float] = []
        print(f"\nVehicle: {spec['label']}")
        print(f"{'Ownership':<24} | {'Code':<4} | {'Predicted Price':>15} | {'Diff vs 1st Owner':>22}")
        print("-" * 74)

        first_price = None
        for ow in OWNER_HIERARCHY:
            res = predictor.predict({**full_payload, "owner": ow})
            price = float(res["predicted_price"])
            code = int(res["owner_code"])
            assert code == encode_owner_code(ow)
            if first_price is None:
                first_price = price
            diff = price - first_price
            diff_pct = (diff / first_price * 100.0) if first_price else 0.0
            prices.append(price)
            print(f"{ow:<24} | {code:<4} | ₹{price:>14,.0f} | ₹{diff:>+10,.0f} ({diff_pct:>+6.1f}%)")

        assert prices[0] > prices[1] > prices[2] > prices[3], (
            f"Ownership monotonicity failed for {spec['label']}: {prices}"
        )

    print("\n=== TASK 5 CONSISTENCY: ODOMETER & VEHICLE AGE MONOTONICITY ===")
    for spec in BENCHMARK_VEHICLES:
        base = {k: v for k, v in spec.items() if k != "label"}
        used_specs = predictor._resolve_used_specs(base)
        full_base = {**base, **used_specs, "owner": "First Owner"}

        # 1. Increasing km_driven (20k -> 50k -> 80k -> 120k) must reduce or maintain price
        km_points = [20000, 50000, 80000, 120000]
        km_prices = [
            float(predictor.predict({**full_base, "km_driven": km})["predicted_price"])
            for km in km_points
        ]
        assert km_prices[0] >= km_prices[1] >= km_prices[2] >= km_prices[3], (
            f"KM monotonicity failed for {spec['label']}: {list(zip(km_points, km_prices))}"
        )
        assert km_prices[0] > km_prices[-1], (
            f"KM effect too flat for {spec['label']}: {km_prices}"
        )

        # 2. Increasing vehicle age (newer -> older manufacturing years) must reduce or maintain price
        yr_points = [2020, 2018, 2016, 2014]
        if spec["brand"] == "Hyundai" and spec["model"] == "Creta":
            yr_points = [2023, 2020, 2018, 2016]
        yr_prices = [
            float(predictor.predict({**full_base, "year": yr})["predicted_price"])
            for yr in yr_points
        ]
        assert yr_prices[0] >= yr_prices[1] >= yr_prices[2] >= yr_prices[3], (
            f"Age monotonicity failed for {spec['label']}: {list(zip(yr_points, yr_prices))}"
        )
        assert yr_prices[0] > yr_prices[-1], (
            f"Age effect too flat for {spec['label']}: {yr_prices}"
        )
        print(
            f"PASS: {spec['label']} | KM {km_points[0]}->{km_points[-1]}: ₹{km_prices[0]:,.0f}->₹{km_prices[-1]:,.0f} "
            f"| Year {yr_points[0]}->{yr_points[-1]}: ₹{yr_prices[0]:,.0f}->₹{yr_prices[-1]:,.0f}"
        )

    print("\nALL COUNTERFACTUAL & MONOTONICITY TESTS PASSED!")


if __name__ == "__main__":
    run_counterfactual_suite()
