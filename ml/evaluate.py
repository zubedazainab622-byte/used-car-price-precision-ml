"""Model evaluation metrics, conformal uncertainty calibration, and diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute R2, MAE, MSE, RMSE, and MAPE for regression predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    mape = float(
        np.mean(np.abs((y_true_arr - y_pred_arr) / np.maximum(y_true_arr, 1.0))) * 100.0
    )
    return {
        "r2": round(r2, 4),
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
    }


def compute_conformal_log_quantiles(
    y_true: np.ndarray, y_pred: np.ndarray, lower_q: float = 0.10, upper_q: float = 0.90
) -> dict[str, float]:
    """Compute empirical log-residual quantiles for an 80% prediction interval."""
    y_true_safe = np.maximum(np.asarray(y_true, dtype=float), 1.0)
    y_pred_safe = np.maximum(np.asarray(y_pred, dtype=float), 1.0)
    log_residuals = np.log(y_true_safe) - np.log(y_pred_safe)
    return {
        "lower_quantile": float(np.quantile(log_residuals, lower_q)),
        "upper_quantile": float(np.quantile(log_residuals, upper_q)),
        "coverage_target": round((upper_q - lower_q) * 100.0, 1),
        "median_abs_pct_error": round(
            float(np.median(np.abs(y_true_safe - y_pred_safe) / y_true_safe) * 100.0), 2
        ),
    }


def validate_conformal_interval(
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    conformal_stats: dict[str, Any],
    tolerance_pct: float = 5.0,
) -> dict[str, Any]:
    """Statistically validate empirical test-set coverage of the calibrated prediction interval."""
    y_test_arr = np.maximum(np.asarray(y_test, dtype=float), 1.0)
    y_pred_arr = np.maximum(np.asarray(y_pred_test, dtype=float), 1.0)
    low = y_pred_arr * np.exp(float(conformal_stats["lower_quantile"]))
    high = y_pred_arr * np.exp(float(conformal_stats["upper_quantile"]))
    empirical_coverage = float(np.mean((y_test_arr >= low) & (y_test_arr <= high)) * 100.0)
    target = float(conformal_stats.get("coverage_target", 80.0))
    is_validated = abs(empirical_coverage - target) <= tolerance_pct
    return {
        **conformal_stats,
        "empirical_test_coverage_pct": round(empirical_coverage, 2),
        "validated": bool(is_validated),
    }


def save_diagnostic_plots(
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
    best_model_name: str,
    model_results: list[dict[str, Any]],
    feature_importances: list[dict[str, Any]],
    plots_dir: Path,
) -> None:
    """Save publication-quality Matplotlib/Seaborn diagnostic charts for documentation."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test / 1e5, y_pred_best / 1e5, alpha=0.45, color="#0ea5e9", edgecolors="none", s=24)
    max_val = max(float(np.max(y_test)), float(np.max(y_pred_best))) / 1e5
    ax.plot([0, max_val], [0, max_val], "--", color="#f97316", linewidth=1.8, label="Perfect Prediction (y = x)")
    ax.set_title(f"Actual vs Predicted Resale Price ({best_model_name})")
    ax.set_xlabel("Actual Price (₹ Lakhs)")
    ax.set_ylabel("Predicted Price (₹ Lakhs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 2. Residual Distribution (relative % error)
    residuals_pct = ((y_test - y_pred_best) / np.maximum(y_test, 1.0)) * 100.0
    residuals_pct_clipped = np.clip(residuals_pct, -80, 80)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals_pct_clipped, bins=35, kde=True, color="#38bdf8", ax=ax)
    ax.axvline(0, color="#f97316", linestyle="--", linewidth=1.5)
    ax.set_title(f"Percentage Error Distribution ({best_model_name})")
    ax.set_xlabel("Residual Error (% of Actual Price)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(plots_dir / "residual_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Model R2 Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [m["name"] for m in model_results]
    r2s = [m["r2"] for m in model_results]
    colors = ["#0ea5e9" if m["name"] == best_model_name else "#64748b" for m in model_results]
    bars = ax.barh(names, r2s, color=colors)
    ax.set_xlim(max(0.0, min(r2s) - 0.08), 1.0)
    ax.set_xlabel("Test R² Score")
    ax.set_title("Regression Model Comparison (Test R²)")
    for bar, val in zip(bars, r2s):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center")
    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance
    if feature_importances:
        top_fi = feature_importances[:10][::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([x["feature"] for x in top_fi], [x["importance_pct"] for x in top_fi], color="#0284c7")
        ax.set_xlabel("Relative Importance (%)")
        ax.set_title(f"Top Feature Drivers ({best_model_name})")
        fig.tight_layout()
        fig.savefig(plots_dir / "feature_importance.png", dpi=150)
        plt.close(fig)
