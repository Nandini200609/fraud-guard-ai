"""
FraudGuard AI - Phase 7: Feature Importance Analysis
Extracts and analyzes split and gain importance from the trained LightGBM baseline model.
Strictly read-only with respect to prior artifacts and models.
"""

import sys
import os
import json
import hashlib
import psutil
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as cfg


def check_ram(min_free_mb: float = 300.0) -> float:
    """Verifies that available system RAM meets the safety threshold."""
    mem = psutil.virtual_memory()
    available_mb = mem.available / (1024 ** 2)
    if available_mb < min_free_mb:
        raise MemoryError(
            f"Available RAM ({available_mb:.1f} MB) is below safe threshold ({min_free_mb:.1f} MB)."
        )
    return available_mb


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 hash of a file for integrity verification."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_feature_importance_analysis():
    print("=" * 70)
    print("FraudGuard AI - Phase 7: LightGBM Feature Importance Analysis")
    print("=" * 70)

    # 1. System and Pre-flight Check
    init_ram = check_ram(cfg.MIN_FREE_RAM_MB)
    print(f"[PREFLIGHT] Available RAM: {init_ram:.1f} MB (Safety barrier >= {cfg.MIN_FREE_RAM_MB} MB)")

    # Model and artifact paths
    model_path = cfg.MODEL_PATH
    preproc_meta_path = cfg.PREPROCESSING_METADATA_PATH

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    if not preproc_meta_path.exists():
        raise FileNotFoundError(f"Preprocessing metadata not found at {preproc_meta_path}")

    # Record initial hash to guarantee immutability
    initial_model_hash = compute_file_sha256(model_path)
    initial_model_size = model_path.stat().st_size
    print(f"[PREFLIGHT] Verified Model Path: {model_path} ({initial_model_size:,} bytes)")
    print(f"[PREFLIGHT] Model SHA-256: {initial_model_hash[:16]}...")

    # Load preprocessing metadata for feature types
    with open(preproc_meta_path, "r", encoding="utf-8") as f:
        preproc_meta = json.load(f)
    categorical_cols = set(preproc_meta.get("categorical_columns", []))
    numerical_cols = set(preproc_meta.get("numerical_columns", []))
    expected_feature_names = preproc_meta.get("feature_names", [])

    print(f"[PREFLIGHT] Metadata features: {len(expected_feature_names)} "
          f"({len(categorical_cols)} categorical, {len(numerical_cols)} numerical)")

    # 2. Load LightGBM Booster (Read-Only)
    print("\n[STEP 1] Loading LightGBM Booster model...")
    booster = lgb.Booster(model_file=str(model_path))
    num_trees = booster.num_trees()
    feature_names = booster.feature_name()
    num_features = len(feature_names)
    print(f"[MODEL] Trees in booster: {num_trees}, Features: {num_features}")

    assert num_features == 432, f"Expected 432 features, got {num_features}"
    assert feature_names == expected_feature_names, "Feature names do not match preprocessing metadata"

    # 3. Extract Split and Gain Importance
    print("\n[STEP 2] Extracting Split and Gain Importances...")
    split_importance = booster.feature_importance(importance_type="split")
    gain_importance = booster.feature_importance(importance_type="gain")

    assert len(split_importance) == 432, "Split importance length mismatch"
    assert len(gain_importance) == 432, "Gain importance length mismatch"
    assert np.all(split_importance >= 0), "Found negative split importance"
    assert np.all(gain_importance >= 0.0), "Found negative gain importance"

    total_split = int(np.sum(split_importance))
    total_gain = float(np.sum(gain_importance))
    gain_percentage = (gain_importance / total_gain) * 100.0

    print(f"[METRICS] Total Splits across all trees: {total_split:,}")
    print(f"[METRICS] Total Gain across all trees: {total_gain:,.2f}")
    print(f"[METRICS] Gain Percentage Sum: {gain_percentage.sum():.4f}%")

    # 4. Build Ranked DataFrame
    print("\n[STEP 3] Constructing comprehensive feature importance table...")
    df = pd.DataFrame({
        "feature": feature_names,
        "feature_type": [
            "categorical" if feat in categorical_cols else "numerical"
            for feat in feature_names
        ],
        "split_importance": split_importance,
        "gain_importance": gain_importance,
        "gain_percentage": gain_percentage
    })

    # Add ranks
    df["gain_rank"] = df["gain_importance"].rank(ascending=False, method="min").astype(int)
    df["split_rank"] = df["split_importance"].rank(ascending=False, method="min").astype(int)

    # Sort primarily by gain_rank
    df_gain_sorted = df.sort_values(by=["gain_importance", "split_importance"], ascending=[False, False]).reset_index(drop=True)
    df_gain_sorted["gain_rank"] = range(1, len(df_gain_sorted) + 1)

    df_split_sorted = df.sort_values(by=["split_importance", "gain_importance"], ascending=[False, False]).reset_index(drop=True)
    df_split_sorted["split_rank"] = range(1, len(df_split_sorted) + 1)

    # Save complete CSV
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df_gain_sorted.to_csv(cfg.FEATURE_IMPORTANCE_CSV, index=False)
    print(f"[SAVED] Feature importance CSV saved to: {cfg.FEATURE_IMPORTANCE_CSV} ({cfg.FEATURE_IMPORTANCE_CSV.stat().st_size:,} bytes)")

    # 5. Categorical vs Numerical Analysis
    cat_df = df[df["feature_type"] == "categorical"]
    num_df = df[df["feature_type"] == "numerical"]

    cat_split_sum = int(cat_df["split_importance"].sum())
    num_split_sum = int(num_df["split_importance"].sum())
    cat_gain_sum = float(cat_df["gain_importance"].sum())
    num_gain_sum = float(num_df["gain_importance"].sum())

    cat_split_pct = (cat_split_sum / total_split) * 100.0 if total_split > 0 else 0.0
    num_split_pct = (num_split_sum / total_split) * 100.0 if total_split > 0 else 0.0
    cat_gain_pct = (cat_gain_sum / total_gain) * 100.0 if total_gain > 0 else 0.0
    num_gain_pct = (num_gain_sum / total_gain) * 100.0 if total_gain > 0 else 0.0

    distribution_summary = {
        "categorical": {
            "feature_count": len(cat_df),
            "split_importance_sum": cat_split_sum,
            "split_importance_pct": round(cat_split_pct, 3),
            "gain_importance_sum": round(cat_gain_sum, 2),
            "gain_importance_pct": round(cat_gain_pct, 3)
        },
        "numerical": {
            "feature_count": len(num_df),
            "split_importance_sum": num_split_sum,
            "split_importance_pct": round(num_split_pct, 3),
            "gain_importance_sum": round(num_gain_sum, 2),
            "gain_importance_pct": round(num_gain_pct, 3)
        }
    }

    # Top 20 tables
    top_20_gain = df_gain_sorted.head(20)
    top_20_split = df_split_sorted.head(20)

    # Prepare summary JSON
    summary_data = {
        "task": "Phase 7 - LightGBM Feature Importance Analysis",
        "model_file": str(model_path.name),
        "total_trees": num_trees,
        "total_features": num_features,
        "total_splits": total_split,
        "total_gain": round(total_gain, 2),
        "features_with_zero_split": int((df["split_importance"] == 0).sum()),
        "features_with_zero_gain": int((df["gain_importance"] == 0.0).sum()),
        "distribution_by_type": distribution_summary,
        "top_20_by_gain": top_20_gain.to_dict(orient="records"),
        "top_20_by_split": top_20_split.to_dict(orient="records")
    }

    with open(cfg.FEATURE_IMPORTANCE_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[SAVED] Feature importance summary saved to: {cfg.FEATURE_IMPORTANCE_SUMMARY}")

    # 6. Generate Horizontal Bar Charts using Matplotlib
    print("\n[STEP 4] Generating publication-quality charts...")
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Color palette
    color_cat = "#E65100"  # Amber/Orange for Categorical
    color_num = "#1E88E5"  # Steel Blue for Numerical

    # --- CHART 1: Top 20 by Gain ---
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    plot_gain = top_20_gain.iloc[::-1].reset_index(drop=True)  # Invert so rank 1 is at top
    bar_colors_gain = [color_cat if t == "categorical" else color_num for t in plot_gain["feature_type"]]

    bars = ax.barh(plot_gain["feature"], plot_gain["gain_percentage"], color=bar_colors_gain, edgecolor="black", linewidth=0.6, height=0.7)

    # Add data annotations on bars
    for bar, pct, raw_gain in zip(bars, plot_gain["gain_percentage"], plot_gain["gain_importance"]):
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}% ({raw_gain:,.0f})",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#212121",
            fontweight="bold"
        )

    ax.set_xlabel("Gain Importance (%) — Share of Objective Improvement", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Feature Name", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("FraudGuard AI — Top 20 Features by Gain Importance (LightGBM Baseline)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlim(0, max(plot_gain["gain_percentage"]) * 1.25)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Custom Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_num, edgecolor="black", label=f"Numerical ({num_df.shape[0]} features)"),
        Patch(facecolor=color_cat, edgecolor="black", label=f"Categorical ({cat_df.shape[0]} features)")
    ]
    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(cfg.FEATURE_IMPORTANCE_GAIN_PNG, dpi=300)
    plt.close(fig)
    print(f"[SAVED] Gain chart saved to: {cfg.FEATURE_IMPORTANCE_GAIN_PNG}")

    # --- CHART 2: Top 20 by Split ---
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    plot_split = top_20_split.iloc[::-1].reset_index(drop=True)  # Invert so rank 1 is at top
    bar_colors_split = [color_cat if t == "categorical" else color_num for t in plot_split["feature_type"]]

    bars = ax.barh(plot_split["feature"], plot_split["split_importance"], color=bar_colors_split, edgecolor="black", linewidth=0.6, height=0.7)

    # Add data annotations on bars
    for bar, split_count in zip(bars, plot_split["split_importance"]):
        ax.text(
            bar.get_width() + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{split_count:,}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#212121",
            fontweight="bold"
        )

    ax.set_xlabel("Split Importance — Number of Tree Decision Splits", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Feature Name", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("FraudGuard AI — Top 20 Features by Split Importance (LightGBM Baseline)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlim(0, max(plot_split["split_importance"]) * 1.15)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(cfg.FEATURE_IMPORTANCE_SPLIT_PNG, dpi=300)
    plt.close(fig)
    print(f"[SAVED] Split chart saved to: {cfg.FEATURE_IMPORTANCE_SPLIT_PNG}")

    # 7. Post-Run Verifications
    print("\n[STEP 5] Post-Run Verification Checks...")
    final_ram = check_ram(cfg.MIN_FREE_RAM_MB)
    final_model_hash = compute_file_sha256(model_path)
    final_model_size = model_path.stat().st_size

    assert initial_model_hash == final_model_hash, "CRITICAL: Model file hash changed during analysis!"
    assert initial_model_size == final_model_size, "CRITICAL: Model file size changed during analysis!"
    print(f"[VERIFY] Model integrity confirmed: unmodified ({final_model_hash[:16]}...)")
    print(f"[VERIFY] Final available RAM: {final_ram:.1f} MB (remained well above {cfg.MIN_FREE_RAM_MB} MB)")

    # Print summary tables to console
    print("\n" + "=" * 80)
    print("TOP 20 FEATURES BY GAIN IMPORTANCE")
    print("=" * 80)
    print(f"{'Rank':<5}{'Feature':<18}{'Type':<13}{'Gain (%)':<12}{'Raw Gain':<15}{'Splits':<10}{'Split Rank':<10}")
    print("-" * 80)
    for idx, row in top_20_gain.iterrows():
        print(f"{row['gain_rank']:<5}{row['feature']:<18}{row['feature_type']:<13}"
              f"{row['gain_percentage']:>7.3f}%   {row['gain_importance']:>12,.1f}  "
              f"{row['split_importance']:>6}    {row['split_rank']:>6}")

    print("\n" + "=" * 80)
    print("TOP 20 FEATURES BY SPLIT IMPORTANCE")
    print("=" * 80)
    print(f"{'Rank':<5}{'Feature':<18}{'Type':<13}{'Splits':<10}{'Gain (%)':<12}{'Raw Gain':<15}{'Gain Rank':<10}")
    print("-" * 80)
    for idx, row in top_20_split.iterrows():
        print(f"{row['split_rank']:<5}{row['feature']:<18}{row['feature_type']:<13}"
              f"{row['split_importance']:>6}    {row['gain_percentage']:>7.3f}%   "
              f"{row['gain_importance']:>12,.1f}  {row['gain_rank']:>6}")

    print("\n" + "=" * 80)
    print("IMPORTANCE DISTRIBUTION BY FEATURE TYPE")
    print("=" * 80)
    print(f"Categorical Features ({len(cat_df)}):")
    print(f"  - Split Share: {cat_split_sum:,} / {total_split:,} ({cat_split_pct:.2f}%)")
    print(f"  - Gain Share:  {cat_gain_sum:,.1f} / {total_gain:,.1f} ({cat_gain_pct:.2f}%)")
    print(f"Numerical Features ({len(num_df)}):")
    print(f"  - Split Share: {num_split_sum:,} / {total_split:,} ({num_split_pct:.2f}%)")
    print(f"  - Gain Share:  {num_gain_sum:,.1f} / {total_gain:,.1f} ({num_gain_pct:.2f}%)")
    print("=" * 80)
    print("Feature importance analysis complete!")


if __name__ == "__main__":
    run_feature_importance_analysis()
