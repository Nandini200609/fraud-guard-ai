"""
FraudGuard AI - Experiment E1: Controlled scale_pos_weight Reduction Test

Objective:
Test whether dampening LightGBM scale_pos_weight from 27.57823 to 5.25 improves
fraud detection performance (ROC-AUC, PR-AUC, F1, Precision, Recall)
on the untouched 30,000-row validation dataset.

Strict Isolation:
- Does NOT overwrite artifacts/lightgbm_baseline.txt
- Does NOT overwrite artifacts/model_metadata.json
- Saves candidate to artifacts/lightgbm_candidate_e1.txt
- Saves candidate metadata to artifacts/model_metadata_candidate_e1.json
- Uses existing train_sample_120k.parquet and val_sample_30k.parquet
"""

import gc
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

logger = setup_logger(name="experiment_e1", log_file=LOGS_DIR / "experiment_e1.log")

BASELINE_MODEL_PATH = ARTIFACTS_DIR / "lightgbm_baseline.txt"
CANDIDATE_MODEL_PATH = ARTIFACTS_DIR / "lightgbm_candidate_e1.txt"
CANDIDATE_METADATA_PATH = ARTIFACTS_DIR / "model_metadata_candidate_e1.json"

EXPECTED_BASELINE_HASH = "6dc399b132bc9d0b71aff20c4d4b0d443f6fa857e70b26b7c3dafa8b0eded46e"


def verify_baseline_hash() -> str:
    """Verifies that the original baseline model has not been altered."""
    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Baseline model not found at {BASELINE_MODEL_PATH}")
    h = hashlib.sha256(BASELINE_MODEL_PATH.read_bytes()).hexdigest()
    assert h == EXPECTED_BASELINE_HASH, f"CRITICAL: Baseline model hash altered! Got {h}"
    return h


def compute_metrics_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Computes full suite of classification metrics at a given threshold."""
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    return {
        "threshold": round(float(threshold), 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def run_experiment():
    print("=" * 80)
    print("FraudGuard AI - Controlled Experiment E1: scale_pos_weight = 5.25")
    print("=" * 80)

    # 1. Preflight baseline integrity & RAM check
    init_hash = verify_baseline_hash()
    print(f"[PREFLIGHT] Baseline model SHA-256 verified: {init_hash}")

    ram_check = check_system_resources()
    init_ram_mb = ram_check["free_ram_mb"]
    print(f"[PREFLIGHT] Available RAM: {init_ram_mb:.1f} MB (Safety limit: >= {MIN_FREE_RAM_MB} MB)")
    if init_ram_mb < MIN_FREE_RAM_MB:
        raise MemoryError(f"Available RAM ({init_ram_mb:.1f} MB) is below safe barrier ({MIN_FREE_RAM_MB} MB). Aborting.")

    # 2. Load mappings and features
    mappings = joblib.load(CATEGORICAL_MAPPINGS_PATH)
    features, num_cols, cat_cols = get_feature_names_and_types(TRAIN_SAMPLE_120K_PARQUET)
    print(f"[DATA] Features loaded: {len(features)} (Numerical: {len(num_cols)}, Categorical: {len(cat_cols)})")

    # 3. Load Validation Set
    print("[DATA] Loading 30,000 validation transactions...")
    X_val, y_val, val_tx_ids = transform_split(
        parquet_path=VAL_SAMPLE_30K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
    )

    # 4. Load Training Set
    print("[DATA] Loading 120,000 training transactions...")
    X_train, y_train, train_tx_ids = transform_split(
        parquet_path=TRAIN_SAMPLE_120K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
    )

    # Validation checks
    assert len(X_train) == 120000 and len(X_val) == 30000
    assert X_train.shape[1] == 432 and X_val.shape[1] == 432
    assert len(set(train_tx_ids).intersection(set(val_tx_ids))) == 0, "Data leakage between train and val!"
    assert TARGET_COL not in X_train.columns and ID_COL not in X_train.columns

    mem_after_load = psutil.virtual_memory().available / (1024**2)
    print(f"[DATA] Datasets loaded. Available RAM: {mem_after_load:.1f} MB")

    # 5. Define Experiment E1 Parameters
    # EXACTLY the same as baseline, ONLY scale_pos_weight is changed to 5.25
    e1_scale_pos_weight = 5.25
    params: Dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_bin": 63,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 100,
        "scale_pos_weight": e1_scale_pos_weight,  # The sole modified hyperparameter
        "num_threads": 2,
        "random_state": 42,
        "verbose": -1,
        "metric": ["auc", "binary_logloss"],
    }

    print("\n[TRAINING] Constructing LightGBM Datasets for Experiment E1...")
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

    # Free X_train, y_train to preserve memory
    del X_train, y_train
    gc.collect()

    mem_before_train = psutil.virtual_memory().available / (1024**2)
    print(f"[TRAINING] Memory freed. Available RAM before boosting: {mem_before_train:.1f} MB")

    # 6. Train Candidate E1 Booster with Early Stopping
    callbacks = [
        lgb.early_stopping(stopping_rounds=50, first_metric_only=True, verbose=True),
        lgb.log_evaluation(period=50),
    ]

    print("\n[TRAINING] Starting LightGBM boosting (max rounds: 1000, early stopping: 50)...")
    t0 = time.time()
    candidate_booster = lgb.train(
        params=params,
        train_set=train_dataset,
        num_boost_round=1000,
        valid_sets=[train_dataset, val_dataset],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    e1_train_duration = time.time() - t0
    e1_best_iteration = candidate_booster.best_iteration

    print(f"[TRAINING] Candidate E1 finished in {e1_train_duration:.2f}s! Best iteration: {e1_best_iteration}")

    # Free LightGBM datasets
    del train_dataset, val_dataset
    gc.collect()

    # 7. Save Candidate Booster Separately
    candidate_booster.save_model(str(CANDIDATE_MODEL_PATH))
    candidate_size_kb = CANDIDATE_MODEL_PATH.stat().st_size / 1024
    print(f"[ARTIFACT] Candidate E1 saved to: {CANDIDATE_MODEL_PATH.name} ({candidate_size_kb:.1f} KB)")

    # 8. Evaluate Candidate E1 on Validation Set
    print("\n[EVALUATION] Scoring 30,000 validation transactions with Candidate E1...")
    y_val_arr = y_val.to_numpy()
    e1_val_probs = candidate_booster.predict(X_val)

    e1_roc_auc = float(roc_auc_score(y_val_arr, e1_val_probs))
    e1_pr_auc = float(average_precision_score(y_val_arr, e1_val_probs))

    # Threshold sweep for E1
    e1_sweep = []
    e1_best_thresh = 0.50
    e1_best_f1 = 0.0

    for thresh in np.arange(0.05, 0.95, 0.05):
        m = compute_metrics_dict(y_val_arr, e1_val_probs, thresh)
        e1_sweep.append(m)
        if m["f1_score"] > e1_best_f1:
            e1_best_f1 = m["f1_score"]
            e1_best_thresh = m["threshold"]

    e1_metrics_p50 = compute_metrics_dict(y_val_arr, e1_val_probs, 0.50)
    e1_metrics_p80 = compute_metrics_dict(y_val_arr, e1_val_probs, 0.80)
    e1_metrics_best = compute_metrics_dict(y_val_arr, e1_val_probs, e1_best_thresh)

    # 9. Evaluate Baseline Model on the Exact Same Validation Data
    print("[EVALUATION] Scoring with Baseline Model (for exact side-by-side verification)...")
    baseline_booster = lgb.Booster(model_file=str(BASELINE_MODEL_PATH))
    base_val_probs = baseline_booster.predict(X_val)

    base_roc_auc = float(roc_auc_score(y_val_arr, base_val_probs))
    base_pr_auc = float(average_precision_score(y_val_arr, base_val_probs))

    base_sweep = []
    base_best_thresh = 0.50
    base_best_f1 = 0.0

    for thresh in np.arange(0.05, 0.95, 0.05):
        m = compute_metrics_dict(y_val_arr, base_val_probs, thresh)
        base_sweep.append(m)
        if m["f1_score"] > base_best_f1:
            base_best_f1 = m["f1_score"]
            base_best_thresh = m["threshold"]

    base_metrics_p50 = compute_metrics_dict(y_val_arr, base_val_probs, 0.50)
    base_metrics_p80 = compute_metrics_dict(y_val_arr, base_val_probs, 0.80)
    base_metrics_best = compute_metrics_dict(y_val_arr, base_val_probs, base_best_thresh)

    # 10. Save Candidate Metadata Separately
    candidate_metadata = {
        "experiment": "Experiment E1: scale_pos_weight reduction to 5.25",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": CANDIDATE_MODEL_PATH.name,
        "baseline_model_file": BASELINE_MODEL_PATH.name,
        "scale_pos_weight": e1_scale_pos_weight,
        "best_iteration": e1_best_iteration,
        "training_duration_seconds": round(e1_train_duration, 2),
        "validation_sample_size": 30000,
        "validation_metrics": {
            "roc_auc": round(e1_roc_auc, 5),
            "pr_auc": round(e1_pr_auc, 5),
            "threshold_0_80_comparison": e1_metrics_p80,
            "threshold_0_50_comparison": e1_metrics_p50,
            "optimal_threshold": e1_best_thresh,
            "optimal_threshold_metrics": e1_metrics_best,
        },
        "threshold_sweep": e1_sweep,
        "baseline_comparison": {
            "roc_auc": round(base_roc_auc, 5),
            "pr_auc": round(base_pr_auc, 5),
            "baseline_threshold_0_80": base_metrics_p80,
            "baseline_threshold_0_50": base_metrics_p50,
            "baseline_optimal_threshold": base_best_thresh,
            "baseline_optimal_metrics": base_metrics_best,
        },
    }

    with open(CANDIDATE_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(candidate_metadata, f, indent=2)
    print(f"[ARTIFACT] Candidate metadata saved to: {CANDIDATE_METADATA_PATH.name}")

    # 11. Final Verification of Baseline Model Hash Invariance
    final_hash = verify_baseline_hash()
    print(f"[VERIFY] Baseline model SHA-256 untouched: {final_hash} (Match: {final_hash == EXPECTED_BASELINE_HASH})")

    final_ram_mb = psutil.virtual_memory().available / (1024**2)
    print(f"[VERIFY] Final available RAM: {final_ram_mb:.1f} MB (Safety limit: >= {MIN_FREE_RAM_MB} MB)")

    print("\n" + "=" * 80)
    print("EXPERIMENT E1 COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    run_experiment()
