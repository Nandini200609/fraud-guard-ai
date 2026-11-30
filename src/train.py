"""
FraudGuard AI - Phase 6: LightGBM Baseline Training & Evaluation Module

Key Principles:
1. Memory-safe: releases X_train before tree construction to maintain > 300MB free RAM.
2. Trains ONLY one conservative LightGBM binary model with early stopping.
3. Uses exact 432 features and 31 categorical features (with pd.CategoricalDtype).
4. Calculates scale_pos_weight from actual training labels (27.57823).
5. Comprehensive evaluation on 30,000-row validation fold (ROC-AUC, PR-AUC, Threshold sweep).
6. Serializes model to artifacts/lightgbm_baseline.txt and metadata to artifacts/model_metadata.json.
"""

import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Add src to sys.path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    ARTIFACTS_DIR,
    CATEGORICAL_MAPPINGS_PATH,
    ID_COL,
    LOGS_DIR,
    MIN_FREE_RAM_MB,
    TARGET_COL,
    TRAIN_SAMPLE_120K_PARQUET,
    VAL_SAMPLE_30K_PARQUET,
)
from data_loader import check_system_resources, setup_logger
from preprocessing import (
    CATEGORICAL_FEATURES,
    check_memory_threshold,
    get_feature_names_and_types,
    transform_split,
)

logger = setup_logger(name="train_baseline", log_file=LOGS_DIR / "train_baseline.log")

MODEL_SAVE_PATH = ARTIFACTS_DIR / "lightgbm_baseline.txt"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


def prepare_datasets() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str], List[str]]:
    """
    Loads and prepares X_train, y_train, X_val, y_val, and feature lists
    with strict data integrity and memory safety checks.
    """
    logger.info("=" * 75)
    logger.info("STEP 2: DATA INTEGRITY & MEMORY-SAFE LOADING")
    logger.info("=" * 75)

    check_memory_threshold()

    if not TRAIN_SAMPLE_120K_PARQUET.exists() or not VAL_SAMPLE_30K_PARQUET.exists():
        raise FileNotFoundError("Sample Parquet files missing from processed/ directory.")
    if not CATEGORICAL_MAPPINGS_PATH.exists():
        raise FileNotFoundError(f"Categorical mappings missing at {CATEGORICAL_MAPPINGS_PATH}")

    # Load mappings and feature lists
    mappings = joblib.load(CATEGORICAL_MAPPINGS_PATH)
    features, num_cols, cat_cols = get_feature_names_and_types(TRAIN_SAMPLE_120K_PARQUET)

    logger.info(f"Loaded categorical mappings for {len(mappings)} columns.")
    logger.info(f"Total features: {len(features)} (401 numerical, 31 categorical).")

    # Load Validation Set first (only ~30k rows, ~50 MB RAM)
    logger.info("Loading 30,000 Validation Rows...")
    X_val, y_val, val_tx_ids = transform_split(
        parquet_path=VAL_SAMPLE_30K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
    )

    # Load Training Set
    logger.info("Loading 120,000 Training Rows...")
    X_train, y_train, train_tx_ids = transform_split(
        parquet_path=TRAIN_SAMPLE_120K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
    )

    # Integrity Validations
    if len(X_train) != 120000 or len(X_val) != 30000:
        raise ValueError(f"Row count mismatch! Train: {len(X_train)}, Val: {len(X_val)}")

    if X_train.shape[1] != 432 or X_val.shape[1] != 432:
        raise ValueError(f"Feature count mismatch! Train: {X_train.shape[1]}, Val: {X_val.shape[1]}")

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Train and Validation feature columns or order do not match!")

    if TARGET_COL in X_train.columns or ID_COL in X_train.columns:
        raise ValueError(f"Target leakage error: {TARGET_COL} or {ID_COL} found in X_train!")

    overlap = set(train_tx_ids).intersection(set(val_tx_ids))
    if len(overlap) > 0:
        raise ValueError(f"Data leakage error: {len(overlap)} overlapping TransactionIDs found!")

    mem = psutil.virtual_memory()
    logger.info(f"Datasets Loaded Successfully! Available System RAM: {mem.available / (1024**2):.1f} MB")

    return X_train, y_train, X_val, y_val, features, cat_cols


def train_lightgbm_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cat_cols: List[str],
) -> Tuple[lgb.Booster, float, float]:
    """
    Trains one conservative LightGBM binary classification model with early stopping.
    Frees X_train to keep peak memory below safety limits.
    """
    logger.info("=" * 75)
    logger.info("STEP 3: TRAINING CONSERVATIVE LIGHTGBM BASELINE MODEL")
    logger.info("=" * 75)

    # Calculate exact scale_pos_weight from training labels
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos

    logger.info(f"Training Class Counts: Non-Fraud (0) = {n_neg:,}, Fraud (1) = {n_pos:,}")
    logger.info(f"Exact Training scale_pos_weight: {scale_pos_weight:.5f}")

    # Conservative Hyperparameters
    params: Dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_bin": 63,                 # Reduces bin memory footprint significantly
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 100,
        "scale_pos_weight": scale_pos_weight,
        "num_threads": 2,              # Restricts thread parallelism and memory
        "random_state": 42,
        "verbose": -1,
        "metric": ["auc", "binary_logloss"],
    }

    logger.info("LightGBM Hyperparameters:")
    for k, v in params.items():
        logger.info(f"  {k}: {v}")

    # Construct LightGBM Datasets
    logger.info("Constructing LightGBM Datasets...")
    train_dataset = lgb.Dataset(
        X_train,
        label=y_train,
        categorical_feature=cat_cols,
        params=params,
        free_raw_data=True,
    )
    val_dataset = lgb.Dataset(
        X_val,
        label=y_val,
        reference=train_dataset,
        params=params,
        free_raw_data=False,
    )

    train_dataset.construct()
    val_dataset.construct()

    # Free X_train and y_train immediately to release ~212 MB from memory
    logger.info("Freeing X_train and y_train to preserve memory during tree building...")
    del X_train, y_train
    gc.collect()

    check_memory_threshold()
    mem = psutil.virtual_memory()
    logger.info(f"RAM before tree training: {mem.available / (1024**2):.1f} MB available")

    # Early stopping and logging callbacks
    callbacks = [
        lgb.early_stopping(stopping_rounds=50, first_metric_only=True, verbose=True),
        lgb.log_evaluation(period=50),
    ]

    t0 = time.time()
    booster = lgb.train(
        params=params,
        train_set=train_dataset,
        num_boost_round=1000,
        valid_sets=[train_dataset, val_dataset],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    train_duration = time.time() - t0

    logger.info(f"LightGBM Training Completed in {train_duration:.2f} seconds!")
    logger.info(f"Best Iteration: {booster.best_iteration}")

    # Clean up train_dataset
    del train_dataset, val_dataset
    gc.collect()

    return booster, train_duration, scale_pos_weight


def evaluate_validation_performance(
    booster: lgb.Booster,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Dict[str, Any]:
    """
    Evaluates predictions on the 30,000-row validation dataset across multiple decision thresholds.
    """
    logger.info("=" * 75)
    logger.info("STEP 4: EVALUATION ON 30,000-ROW VALIDATION DATASET")
    logger.info("=" * 75)

    y_val_arr = y_val.to_numpy()
    val_probs = booster.predict(X_val)

    # 1. Threshold-Free Ranking Metrics
    roc_auc = float(roc_auc_score(y_val_arr, val_probs))
    pr_auc = float(average_precision_score(y_val_arr, val_probs))

    logger.info(f"Validation ROC-AUC: {roc_auc:.5f}")
    logger.info(f"Validation PR-AUC (Average Precision): {pr_auc:.5f}")

    # 2. Performance at default threshold (p = 0.50)
    def compute_metrics_at_threshold(p_thresh: float) -> Dict[str, Any]:
        preds = (val_probs >= p_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val_arr, preds).ravel()
        prec = float(precision_score(y_val_arr, preds, zero_division=0))
        rec = float(recall_score(y_val_arr, preds, zero_division=0))
        f1 = float(f1_score(y_val_arr, preds, zero_division=0))
        return {
            "threshold": round(p_thresh, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }

    default_metrics = compute_metrics_at_threshold(0.50)

    logger.info("\n--- Performance at Default Threshold (p = 0.50) ---")
    logger.info(f"  Precision: {default_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {default_metrics['recall']:.4f}")
    logger.info(f"  F1-Score:  {default_metrics['f1_score']:.4f}")
    logger.info(f"  Confusion Matrix: [TN={default_metrics['true_negatives']:,}, FP={default_metrics['false_positives']:,}; "
                f"FN={default_metrics['false_negatives']:,}, TP={default_metrics['true_positives']:,}]")

    # 3. Decision Threshold Analysis (Sweep from 0.10 to 0.90)
    logger.info("\n--- Decision Threshold Analysis on Validation Data ---")
    logger.info(f"{'Threshold':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'FP (False Alarms)':<18} | {'FN (Missed Fraud)':<18}")
    logger.info("-" * 88)

    threshold_sweep = []
    best_candidate_thresh = 0.50
    best_f1 = default_metrics["f1_score"]

    for thresh in np.arange(0.10, 0.95, 0.05):
        m = compute_metrics_at_threshold(thresh)
        threshold_sweep.append(m)
        logger.info(
            f"{m['threshold']:<10.2f} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1_score']:<10.4f} | "
            f"{m['false_positives']:<18,d} | {m['false_negatives']:<18,d}"
        )
        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_candidate_thresh = m["threshold"]

    candidate_metrics = compute_metrics_at_threshold(best_candidate_thresh)
    logger.info("-" * 88)
    logger.info(
        f"Selected Validation-Derived Candidate Threshold: p = {best_candidate_thresh:.2f} "
        f"(F1 = {candidate_metrics['f1_score']:.4f}, Recall = {candidate_metrics['recall']:.4f}, Precision = {candidate_metrics['precision']:.4f})"
    )

    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "default_threshold_metrics": default_metrics,
        "candidate_threshold": best_candidate_thresh,
        "candidate_threshold_metrics": candidate_metrics,
        "threshold_sweep": threshold_sweep,
    }


def save_artifacts(
    booster: lgb.Booster,
    eval_results: Dict[str, Any],
    feature_names: List[str],
    cat_cols: List[str],
    train_duration: float,
    scale_pos_weight: float,
) -> None:
    """
    Saves the trained LightGBM booster text and comprehensive metadata JSON.
    """
    logger.info("=" * 75)
    logger.info("STEP 5: SAVING MODEL ARTIFACTS & METADATA")
    logger.info("=" * 75)

    # Save Booster model to text file
    booster.save_model(str(MODEL_SAVE_PATH))
    logger.info(f"Saved trained LightGBM booster model to {MODEL_SAVE_PATH.name} ({MODEL_SAVE_PATH.stat().st_size / 1024:.1f} KB)")

    # Build Metadata Payload
    metadata = {
        "model_type": "LightGBM Binary Classifier (Baseline Prototype)",
        "lightgbm_version": lgb.__version__,
        "dataset_used": "train_sample_120k.parquet (120,000 rows)",
        "validation_used": "val_sample_30k.parquet (30,000 rows)",
        "total_features": len(feature_names),
        "numerical_features_count": len(feature_names) - len(cat_cols),
        "categorical_features_count": len(cat_cols),
        "categorical_features": cat_cols,
        "feature_names": feature_names,
        "hyperparameters": {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_bin": 63,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "min_data_in_leaf": 100,
            "scale_pos_weight": scale_pos_weight,
            "num_threads": 2,
            "random_state": 42,
            "num_boost_round": 1000,
            "early_stopping_rounds": 50,
        },
        "training_duration_seconds": round(train_duration, 2),
        "best_iteration": booster.best_iteration,
        "validation_metrics": {
            "roc_auc": eval_results["roc_auc"],
            "pr_auc": eval_results["pr_auc"],
            "default_p0_50": eval_results["default_threshold_metrics"],
            "candidate_threshold_validation_derived": eval_results["candidate_threshold"],
            "candidate_metrics": eval_results["candidate_threshold_metrics"],
        },
        "threshold_sweep_summary": eval_results["threshold_sweep"],
        "preprocessing_reference": str(CATEGORICAL_MAPPINGS_PATH.name),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "production_status": "PROTOTYPE ONLY - NOT PRODUCTION READY",
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved model metadata payload to {MODEL_METADATA_PATH.name}")


def run_training_pipeline() -> bool:
    """Executes the complete Phase 6 LightGBM Baseline workflow."""
    start_time = time.time()
    res = check_system_resources()
    logger.info(f"Pre-training Available RAM: {res['free_ram_mb']:.1f} MB | Free Disk: {res['free_disk_gb']:.2f} GB")

    # 1. Load and prepare datasets
    X_train, y_train, X_val, y_val, features, cat_cols = prepare_datasets()

    # 2. Train LightGBM model
    booster, train_duration, scale_pos_weight = train_lightgbm_baseline(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cat_cols=cat_cols,
    )

    # 3. Evaluate validation performance
    eval_results = evaluate_validation_performance(
        booster=booster,
        X_val=X_val,
        y_val=y_val,
    )

    # 4. Save artifacts
    save_artifacts(
        booster=booster,
        eval_results=eval_results,
        feature_names=features,
        cat_cols=cat_cols,
        train_duration=train_duration,
        scale_pos_weight=scale_pos_weight,
    )

    # Clean up remaining validation data
    del X_val, y_val
    gc.collect()

    total_time = time.time() - start_time
    final_mem = psutil.virtual_memory().available / (1024**2)

    logger.info("=" * 75)
    logger.info(f"PHASE 6 BASELINE TRAINING & EVALUATION COMPLETE in {total_time:.2f}s!")
    logger.info(f"Post-Training Available System RAM: {final_mem:.1f} MB (Safety Barrier Preserved)")
    logger.info("=" * 75)

    return True


if __name__ == "__main__":
    success = run_training_pipeline()
    sys.exit(0 if success else 1)
