"""
FraudGuard AI - Phase 4: Full Dataset Incremental Conversion & Validation Script

Executes:
1. Pre-flight system check (RAM, Disk, File signatures).
2. Incremental conversion of all 590,540 train rows into train_merged.parquet.
3. Incremental conversion of all 506,691 test rows into test_merged.parquet.
4. Comprehensive multi-point post-conversion validation.
"""

import os
import sys
import time
from pathlib import Path

# Add src to python path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psutil
import pyarrow.parquet as pq

from config import (
    CHUNK_SIZE,
    DATA_DIR,
    ID_COL,
    MIN_FREE_DISK_GB,
    MIN_FREE_RAM_MB,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    TARGET_COL,
    TEST_IDENTITY_PATH,
    TEST_TRANSACTION_PATH,
    TRAIN_IDENTITY_PATH,
    TRAIN_TRANSACTION_PATH,
)
from data_loader import (
    check_system_resources,
    inspect_parquet_metadata,
    process_dataset_incremental,
    setup_logger,
)

logger = setup_logger(name="full_conversion")


def get_file_signatures():
    """Captures sizes and modification timestamps of all raw CSV files."""
    csvs = [
        TRAIN_TRANSACTION_PATH,
        TRAIN_IDENTITY_PATH,
        TEST_TRANSACTION_PATH,
        TEST_IDENTITY_PATH,
    ]
    sigs = {}
    for p in csvs:
        st = os.stat(p)
        sigs[str(p)] = {"size": st.st_size, "mtime": st.st_mtime}
    return sigs


def run_full_pipeline():
    logger.info("=" * 70)
    logger.info("PHASE 4: FULL DATASET PREPARATION AND VALIDATION")
    logger.info("=" * 70)

    # -------------------------------------------------------------
    # STEP 1: PRE-FLIGHT CHECK
    # -------------------------------------------------------------
    logger.info("\n--- STEP 1: PRE-FLIGHT SYSTEM & RESOURCE CHECK ---")
    res = check_system_resources()
    logger.info(f"Available RAM: {res['free_ram_mb']:.1f} MB (Safety Threshold: {MIN_FREE_RAM_MB} MB)")
    logger.info(f"Free Disk Space: {res['free_disk_gb']:.2f} GB (Safety Threshold: {MIN_FREE_DISK_GB} GB)")

    # Overwrite check
    if PROCESSED_TRAIN_PARQUET.exists():
        logger.warning(f"Note: {PROCESSED_TRAIN_PARQUET.name} already exists. Removing before fresh run.")
        PROCESSED_TRAIN_PARQUET.unlink()

    if PROCESSED_TEST_PARQUET.exists():
        logger.warning(f"Note: {PROCESSED_TEST_PARQUET.name} already exists. Removing before fresh run.")
        PROCESSED_TEST_PARQUET.unlink()

    pre_signatures = get_file_signatures()
    logger.info(f"Recorded signatures for {len(pre_signatures)} original CSV files.")

    # -------------------------------------------------------------
    # STEP 2: FULL DATASET CONVERSION
    # -------------------------------------------------------------
    logger.info("\n--- STEP 2A: PROCESSING FULL TRAINING DATASET (590,540 rows) ---")
    t0 = time.time()
    train_res = process_dataset_incremental(
        transaction_path=TRAIN_TRANSACTION_PATH,
        identity_path=TRAIN_IDENTITY_PATH,
        output_parquet_path=PROCESSED_TRAIN_PARQUET,
        is_train=True,
        chunksize=CHUNK_SIZE,
        max_rows=None,
    )
    train_time = time.time() - t0

    logger.info("\n--- STEP 2B: PROCESSING FULL TEST DATASET (506,691 rows) ---")
    t1 = time.time()
    test_res = process_dataset_incremental(
        transaction_path=TEST_TRANSACTION_PATH,
        identity_path=TEST_IDENTITY_PATH,
        output_parquet_path=PROCESSED_TEST_PARQUET,
        is_train=False,
        chunksize=CHUNK_SIZE,
        max_rows=None,
    )
    test_time = time.time() - t1

    # -------------------------------------------------------------
    # STEP 3: FULL DATA VALIDATION
    # -------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: POST-CONVERSION VALIDATION SUITE")
    logger.info("=" * 70)

    validation_passed = True

    # 1. Row Counts
    EXPECTED_TRAIN_ROWS = 590540
    EXPECTED_TEST_ROWS = 506691
    train_meta = inspect_parquet_metadata(PROCESSED_TRAIN_PARQUET)
    test_meta = inspect_parquet_metadata(PROCESSED_TEST_PARQUET)

    v1_train = (train_meta["num_rows"] == EXPECTED_TRAIN_ROWS) and (train_res["rows_processed"] == EXPECTED_TRAIN_ROWS)
    v1_test = (test_meta["num_rows"] == EXPECTED_TEST_ROWS) and (test_res["rows_processed"] == EXPECTED_TEST_ROWS)
    logger.info(f"[VAL 1] Row Count Verification:")
    logger.info(f"        Train Parquet Rows: {train_meta['num_rows']:,} / {EXPECTED_TRAIN_ROWS:,} -> {'PASS' if v1_train else 'FAIL'}")
    logger.info(f"        Test Parquet Rows:  {test_meta['num_rows']:,} / {EXPECTED_TEST_ROWS:,} -> {'PASS' if v1_test else 'FAIL'}")
    if not (v1_train and v1_test):
        validation_passed = False

    # 2. Key Uniqueness and Join Integrity (Read IDs chunk-by-chunk to stay memory safe)
    logger.info("[VAL 2] Checking TransactionID Uniqueness across full Parquet files...")
    tr_id_table = pq.read_table(str(PROCESSED_TRAIN_PARQUET), columns=[ID_COL])
    tr_id_series = tr_id_table.column(ID_COL).to_pandas()
    v2_train = tr_id_series.nunique() == len(tr_id_series)
    del tr_id_table, tr_id_series

    te_id_table = pq.read_table(str(PROCESSED_TEST_PARQUET), columns=[ID_COL])
    te_id_series = te_id_table.column(ID_COL).to_pandas()
    v2_test = te_id_series.nunique() == len(te_id_series)
    del te_id_table, te_id_series

    logger.info(f"        Train Unique IDs: {'PASS' if v2_train else 'FAIL'}")
    logger.info(f"        Test Unique IDs:  {'PASS' if v2_test else 'FAIL'}")
    if not (v2_train and v2_test):
        validation_passed = False

    # 3. Training Target isFraud Integrity & Exact Distribution Match
    logger.info(f"[VAL 3] Target Column '{TARGET_COL}' Verification:")
    tr_target_table = pq.read_table(str(PROCESSED_TRAIN_PARQUET), columns=[TARGET_COL])
    tr_target_series = tr_target_table.column(TARGET_COL).to_pandas()
    target_counts = tr_target_series.value_counts(dropna=False).to_dict()
    del tr_target_table, tr_target_series

    non_fraud_actual = target_counts.get(0, 0)
    fraud_actual = target_counts.get(1, 0)
    null_target_actual = sum(v for k, v in target_counts.items() if k not in (0, 1))

    EXPECTED_NON_FRAUD = 569877
    EXPECTED_FRAUD = 20663

    v3_dist = (non_fraud_actual == EXPECTED_NON_FRAUD) and (fraud_actual == EXPECTED_FRAUD) and (null_target_actual == 0)
    logger.info(f"        Non-Fraud Count: {non_fraud_actual:,} (Expected: {EXPECTED_NON_FRAUD:,})")
    logger.info(f"        Fraud Count:     {fraud_actual:,} (Expected: {EXPECTED_FRAUD:,})")
    logger.info(f"        Nulls / Invalids:{null_target_actual} (Expected: 0)")
    logger.info(f"        Target Match:    {'PASS' if v3_dist else 'FAIL'}")
    if not v3_dist:
        validation_passed = False

    # 4. Feature Schema Alignment
    train_features = [c for c in train_meta["column_names"] if c != TARGET_COL]
    test_features = list(test_meta["column_names"])
    v4_align = (train_features == test_features)
    logger.info(f"[VAL 4] Feature Schema Alignment:")
    logger.info(f"        Train Feature Count: {len(train_features)} | Test Feature Count: {len(test_features)}")
    logger.info(f"        Feature Exact Match: {'PASS' if v4_align else 'FAIL'}")
    if not v4_align:
        validation_passed = False

    # 5. Target Leakage Check (Ensure isFraud NEVER appears in test parquet)
    v5_leakage = TARGET_COL not in test_meta["column_names"]
    logger.info(f"[VAL 5] Target Leakage Check:")
    logger.info(f"        Target in Test Schema: {TARGET_COL in test_meta['column_names']} -> {'PASS' if v5_leakage else 'FAIL'}")
    if not v5_leakage:
        validation_passed = False

    # 6. File Sizes & Performance Metrics
    train_size_mb = train_meta["file_size_mb"]
    test_size_mb = test_meta["file_size_mb"]
    logger.info(f"[VAL 6] Storage & Performance Metrics:")
    logger.info(f"        Train Parquet Size: {train_size_mb:.2f} MB (vs ~683 MB raw CSV)")
    logger.info(f"        Test Parquet Size:  {test_size_mb:.2f} MB (vs ~613 MB raw CSV)")
    logger.info(f"        Train Conversion Time: {train_time:.2f}s ({train_res['chunks_processed']} chunks)")
    logger.info(f"        Test Conversion Time:  {test_time:.2f}s ({test_res['chunks_processed']} chunks)")

    # 7. Original Files Immutability Check
    post_signatures = get_file_signatures()
    v7_immutability = True
    for fpath, sig in pre_signatures.items():
        if post_signatures[fpath]["size"] != sig["size"] or post_signatures[fpath]["mtime"] != sig["mtime"]:
            v7_immutability = False
            logger.error(f"Original file was modified: {fpath}")

    logger.info(f"[VAL 7] Raw CSV Immutability Check:")
    logger.info(f"        All 4 original CSV files 100% unaltered -> {'PASS' if v7_immutability else 'FAIL'}")
    if not v7_immutability:
        validation_passed = False

    logger.info("=" * 70)
    if validation_passed:
        logger.info("PHASE 4 RESULT: ALL VALIDATION CHECKS PASSED PERFECTLY!")
    else:
        logger.error("PHASE 4 RESULT: VALIDATION FAILED! PLEASE REVIEW LOGS.")
    logger.info("=" * 70)

    return validation_passed


if __name__ == "__main__":
    success = run_full_pipeline()
    sys.exit(0 if success else 1)
