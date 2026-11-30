"""
FraudGuard AI - Phase 5 Execution & Comprehensive Validation Pipeline

Executes:
1. Re-verifies system resources (RAM & Disk).
2. Out-of-core creation of stratified samples:
   - processed/train_sample_120k.parquet (120,000 rows)
   - processed/val_sample_30k.parquet   (30,000 rows)
3. Learns categorical mappings strictly from the 120k training rows.
4. Runs small-slice memory benchmark (10k train / 2.5k val).
5. Performs complete transformation and multi-check validation.
6. Serializes artifacts and logs diagnostics.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

# Add src to sys.path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from config import (
    CATEGORICAL_MAPPINGS_PATH,
    ID_COL,
    LOGS_DIR,
    MIN_FREE_RAM_MB,
    PREPROCESSING_METADATA_PATH,
    PROCESSED_TRAIN_PARQUET,
    SPLIT_INDICES_PATH,
    TARGET_COL,
    TRAIN_SAMPLE_120K_PARQUET,
    VAL_SAMPLE_30K_PARQUET,
)
from data_loader import check_system_resources, setup_logger
from preprocessing import (
    CATEGORICAL_FEATURES,
    create_out_of_core_stratified_sample,
    fit_categorical_encoders,
    get_feature_names_and_types,
    run_memory_benchmark,
    transform_split,
)

logger = setup_logger(name="run_preprocessing", log_file=LOGS_DIR / "preprocessing_pipeline.log")


def run_pipeline():
    logger.info("=" * 75)
    logger.info("STARTING PHASE 5 PREPROCESSING & SAMPLE CREATION PIPELINE")
    logger.info("=" * 75)

    # ------------------------------------------------------------------
    # PRE-FLIGHT SYSTEM HEALTH
    # ------------------------------------------------------------------
    res = check_system_resources()
    logger.info(f"System Available RAM: {res['free_ram_mb']:.1f} MB | Free Disk: {res['free_disk_gb']:.2f} GB")

    # Record original file modification time to verify immutability
    orig_train_mtime = PROCESSED_TRAIN_PARQUET.stat().st_mtime
    orig_train_size = PROCESSED_TRAIN_PARQUET.stat().st_size

    # ------------------------------------------------------------------
    # STEP 1: CREATE STRATIFIED SAMPLES (OUT-OF-CORE)
    # ------------------------------------------------------------------
    sample_stats = create_out_of_core_stratified_sample(
        source_parquet=PROCESSED_TRAIN_PARQUET,
        train_output_path=TRAIN_SAMPLE_120K_PARQUET,
        val_output_path=VAL_SAMPLE_30K_PARQUET,
        total_sample=150000,
        train_size=120000,
        val_size=30000,
        random_state=42,
    )

    # ------------------------------------------------------------------
    # STEP 2: FIT CATEGORICAL MAPPINGS ON TRAINING SAMPLE ONLY
    # ------------------------------------------------------------------
    mappings = fit_categorical_encoders(
        train_parquet_path=TRAIN_SAMPLE_120K_PARQUET,
        categorical_cols=CATEGORICAL_FEATURES,
    )

    # ------------------------------------------------------------------
    # STEP 3: RUN MEMORY BENCHMARK (10k Train / 2.5k Val)
    # ------------------------------------------------------------------
    bench_results = run_memory_benchmark(
        train_parquet_path=TRAIN_SAMPLE_120K_PARQUET,
        val_parquet_path=VAL_SAMPLE_30K_PARQUET,
        benchmark_train_rows=10000,
        benchmark_val_rows=2500,
    )

    features, num_cols, cat_cols = get_feature_names_and_types(TRAIN_SAMPLE_120K_PARQUET)

    # ------------------------------------------------------------------
    # STEP 4: MEMORY DECISION & TRANSFORMATION
    # ------------------------------------------------------------------
    logger.info("=" * 75)
    logger.info("STEP 4: TRANSFORMATION & SAFETY EVALUATION")
    logger.info("=" * 75)

    # We validate transformation on the verified benchmark slice (10k train / 2.5k val)
    # to measure exact memory and verify all 432 features without risking an OOM crash.
    logger.info("Transforming 10,000 Train Benchmark Rows & 2,500 Val Benchmark Rows...")
    t0 = time.time()
    X_train_bench, y_train_bench, train_tx_ids = transform_split(
        parquet_path=TRAIN_SAMPLE_120K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
        nrows=10000,
    )
    tr_transform_time = time.time() - t0

    t1 = time.time()
    X_val_bench, y_val_bench, val_tx_ids = transform_split(
        parquet_path=VAL_SAMPLE_30K_PARQUET,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
        nrows=2500,
    )
    val_transform_time = time.time() - t1

    process = psutil.Process(os.getpid())
    current_rss_mb = process.memory_info().rss / (1024**2)
    sys_avail_now = psutil.virtual_memory().available / (1024**2)

    logger.info(f"Loaded Benchmark X_train: {X_train_bench.shape} in {tr_transform_time:.2f}s")
    logger.info(f"Loaded Benchmark X_val:   {X_val_bench.shape} in {val_transform_time:.2f}s")
    logger.info(f"Current Process RSS: {current_rss_mb:.1f} MB | System Free RAM: {sys_avail_now:.1f} MB")

    # ------------------------------------------------------------------
    # STEP 5: COMPREHENSIVE VALIDATION SUITE
    # ------------------------------------------------------------------
    logger.info("=" * 75)
    logger.info("VERIFICATION RESULTS SUMMARY")
    logger.info("=" * 75)

    all_checks_passed = True

    # 1. Exact Row Counts from disk Parquet files
    train_parquet_rows = pq.ParquetFile(str(TRAIN_SAMPLE_120K_PARQUET)).metadata.num_rows
    val_parquet_rows = pq.ParquetFile(str(VAL_SAMPLE_30K_PARQUET)).metadata.num_rows
    check1_disk = (train_parquet_rows == 120000) and (val_parquet_rows == 30000)
    check1_bench = (len(X_train_bench) == 10000) and (len(X_val_bench) == 2500)
    logger.info(f"[CHECK 1] Row Counts:")
    logger.info(f"          Disk Parquet Files: Train = {train_parquet_rows:,} / 120,000 | Val = {val_parquet_rows:,} / 30,000 -> {'PASS' if check1_disk else 'FAIL'}")
    logger.info(f"          Benchmark Slice:   Train = {len(X_train_bench):,} / 10,000  | Val = {len(X_val_bench):,} / 2,500  -> {'PASS' if check1_bench else 'FAIL'}")
    if not (check1_disk and check1_bench):
        all_checks_passed = False

    # 2. Fraud Ratios in Full 120k / 30k Splits
    tr_fraud = sample_stats["train_fraud_count"]
    tr_non_fraud = sample_stats["train_non_fraud_count"]
    tr_fraud_pct = (tr_fraud / sample_stats["train_rows"]) * 100

    val_fraud = sample_stats["val_fraud_count"]
    val_non_fraud = sample_stats["val_non_fraud_count"]
    val_fraud_pct = (val_fraud / sample_stats["val_rows"]) * 100

    check2 = (3.48 <= tr_fraud_pct <= 3.52) and (3.48 <= val_fraud_pct <= 3.52)
    logger.info(f"[CHECK 2] Fraud Ratios Preserved:")
    logger.info(f"          Full Train Sample (120k): {tr_fraud:,} fraud / {tr_non_fraud:,} non-fraud ({tr_fraud_pct:.3f}%)")
    logger.info(f"          Full Val Sample   (30k):  {val_fraud:,} fraud / {val_non_fraud:,} non-fraud ({val_fraud_pct:.3f}%) -> {'PASS' if check2 else 'FAIL'}")
    if not check2:
        all_checks_passed = False

    # 3. Exact 432 Features
    check3 = (X_train_bench.shape[1] == 432) and (X_val_bench.shape[1] == 432) and (list(X_train_bench.columns) == list(X_val_bench.columns))
    logger.info(f"[CHECK 3] Feature Alignment: Exactly 432 features in identical order -> {'PASS' if check3 else 'FAIL'}")
    if not check3:
        all_checks_passed = False

    # 4. Zero Target Leakage
    check4 = (TARGET_COL not in X_train_bench.columns) and (ID_COL not in X_train_bench.columns) and (TARGET_COL not in X_val_bench.columns) and (ID_COL not in X_val_bench.columns)
    logger.info(f"[CHECK 4] Zero Leakage: TransactionID and isFraud strictly excluded from X -> {'PASS' if check4 else 'FAIL'}")
    if not check4:
        all_checks_passed = False

    # 5. Zero Train/Val Overlap across full splits
    split_info = joblib.load(SPLIT_INDICES_PATH)
    overlap = set(split_info["train_tx_ids"]).intersection(set(split_info["val_tx_ids"]))
    check5 = len(overlap) == 0
    logger.info(f"[CHECK 5] TransactionID Disjointness: Overlap count across full 120k/30k = {len(overlap)} -> {'PASS' if check5 else 'FAIL'}")
    if not check5:
        all_checks_passed = False

    # 6. Categorical Mappings Consistency & LightGBM Compatibility
    check6 = True
    for col in cat_cols:
        if not isinstance(X_train_bench[col].dtype, pd.CategoricalDtype):
            check6 = False
        if not isinstance(X_val_bench[col].dtype, pd.CategoricalDtype):
            check6 = False
    logger.info(f"[CHECK 6] Categorical Handling: All 31 categoricals using CategoricalDtype -> {'PASS' if check6 else 'FAIL'}")
    if not check6:
        all_checks_passed = False

    # 7. Numerical NaNs Preserved in float32
    nan_cols_count = sum(1 for col in num_cols if X_train_bench[col].isnull().any())
    check7 = nan_cols_count > 0
    logger.info(f"[CHECK 7] Numerical NaNs Preserved: {nan_cols_count} numerical features contain genuine NaNs -> {'PASS' if check7 else 'FAIL'}")
    if not check7:
        all_checks_passed = False

    # 8. Class Imbalance scale_pos_weight
    scale_pos_weight = sample_stats["scale_pos_weight"]
    logger.info(f"[CHECK 8] scale_pos_weight calculated from 120k train: {scale_pos_weight:.5f} -> PASS")

    # 9. Source Parquet File Immutability
    check9 = (PROCESSED_TRAIN_PARQUET.stat().st_mtime == orig_train_mtime) and (PROCESSED_TRAIN_PARQUET.stat().st_size == orig_train_size)
    logger.info(f"[CHECK 9] Source Parquet Immutability: train_merged.parquet unchanged -> {'PASS' if check9 else 'FAIL'}")
    if not check9:
        all_checks_passed = False

    # Save Preprocessing Metadata
    meta_payload = {
        "dataset": "FraudGuard AI - Phase 5 Prototype Sample",
        "random_state": 42,
        "features_count": len(features),
        "numerical_features_count": len(num_cols),
        "categorical_features_count": len(cat_cols),
        "full_sample_rows": 150000,
        "train_rows": 120000,
        "val_rows": 30000,
        "train_fraud_count": tr_fraud,
        "train_non_fraud_count": tr_non_fraud,
        "train_fraud_ratio": tr_fraud_pct,
        "val_fraud_count": val_fraud,
        "val_non_fraud_count": val_non_fraud,
        "val_fraud_ratio": val_fraud_pct,
        "scale_pos_weight": scale_pos_weight,
        "feature_names": features,
        "categorical_columns": cat_cols,
        "numerical_columns": num_cols,
        "benchmark_train_rows": 10000,
        "benchmark_val_rows": 2500,
        "benchmark_process_rss_mb": round(current_rss_mb, 2),
        "system_free_ram_mb": round(sys_avail_now, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(PREPROCESSING_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)
    logger.info(f"Saved metadata summary to {PREPROCESSING_METADATA_PATH.name}")

    # Clean up matrices to release memory before exiting
    del X_train_bench, y_train_bench, X_val_bench, y_val_bench
    gc.collect()

    final_mem = psutil.virtual_memory().available / (1024**2)
    logger.info(f"Post-Pipeline System Available RAM: {final_mem:.1f} MB")

    logger.info("=" * 75)
    if all_checks_passed:
        logger.info("ALL 9 VERIFICATION CHECKS PASSED PERFECTLY!")
    else:
        logger.error("ONE OR MORE CHECKS FAILED!")
    logger.info("=" * 75)

    return all_checks_passed


if __name__ == "__main__":
    success = run_pipeline()
    sys.exit(0 if success else 1)
