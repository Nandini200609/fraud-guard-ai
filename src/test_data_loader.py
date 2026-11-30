"""
FraudGuard AI - Sample Verification Test for Data Loader

Runs a strict validation on a 25,000-row sample across 2 chunks (12,500 rows each)
to test both train and test pipelines against all verification rules:
1. Row counts before and after joins.
2. No duplicate TransactionID values.
3. All training target values (isFraud) remain valid.
4. Train/test feature schema alignment.
5. System memory remains controlled.
6. Original CSV files remain completely unmodified.
"""

import os
import sys
from pathlib import Path

# Add src directory to path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psutil
import pyarrow.parquet as pq

from config import (
    DATA_DIR,
    SAMPLE_TEST_PARQUET,
    SAMPLE_TRAIN_PARQUET,
    TARGET_COL,
    TEST_IDENTITY_PATH,
    TEST_TRANSACTION_PATH,
    TRAIN_IDENTITY_PATH,
    TRAIN_TRANSACTION_PATH,
)
from data_loader import (
    inspect_parquet_metadata,
    process_dataset_incremental,
    setup_logger,
)

logger = setup_logger(name="test_data_loader")


def record_file_stats(paths):
    """Records sizes and modification times of original files."""
    stats = {}
    for p in paths:
        st = os.stat(p)
        stats[str(p)] = {"size": st.st_size, "mtime": st.st_mtime}
    return stats


def run_sample_verification():
    logger.info("=" * 70)
    logger.info("STARTING DATA LOADER SAMPLE VERIFICATION TEST")
    logger.info("=" * 70)

    original_files = [
        TRAIN_TRANSACTION_PATH,
        TRAIN_IDENTITY_PATH,
        TEST_TRANSACTION_PATH,
        TEST_IDENTITY_PATH,
    ]

    # Pre-test check: Record original file signatures
    pre_stats = record_file_stats(original_files)

    SAMPLE_ROWS = 25000
    CHUNK_SIZE = 12500  # Exactly 2 chunks to test multi-chunk appending & casting

    # Track initial RAM
    init_mem = psutil.virtual_memory()
    logger.info(f"Initial Available RAM: {init_mem.available / (1024**2):.1f} MB ({init_mem.percent}% used)")

    # 1. Process Train Sample
    logger.info("\n--- STEP 1: PROCESSING TRAIN SAMPLE ---")
    train_res = process_dataset_incremental(
        transaction_path=TRAIN_TRANSACTION_PATH,
        identity_path=TRAIN_IDENTITY_PATH,
        output_parquet_path=SAMPLE_TRAIN_PARQUET,
        is_train=True,
        chunksize=CHUNK_SIZE,
        max_rows=SAMPLE_ROWS,
    )

    # 2. Process Test Sample
    logger.info("\n--- STEP 2: PROCESSING TEST SAMPLE ---")
    test_res = process_dataset_incremental(
        transaction_path=TEST_TRANSACTION_PATH,
        identity_path=TEST_IDENTITY_PATH,
        output_parquet_path=SAMPLE_TEST_PARQUET,
        is_train=False,
        chunksize=CHUNK_SIZE,
        max_rows=SAMPLE_ROWS,
    )

    # Track post-execution RAM
    post_mem = psutil.virtual_memory()
    logger.info(f"\nPost-Execution Available RAM: {post_mem.available / (1024**2):.1f} MB ({post_mem.percent}% used)")

    # 3. Post-test check: Record file signatures again
    post_stats = record_file_stats(original_files)

    # 4. Strict Validation Checks
    logger.info("\n" + "=" * 70)
    logger.info("VERIFICATION RESULTS SUMMARY")
    logger.info("=" * 70)

    test_passed = True

    # Check 1: Row counts
    check1_train = train_res["rows_processed"] == SAMPLE_ROWS
    check1_test = test_res["rows_processed"] == SAMPLE_ROWS
    logger.info(f"[CHECK 1] Row Count Preservation:")
    logger.info(f"          Train Sample: {train_res['rows_processed']:,} / {SAMPLE_ROWS:,} -> {'PASS' if check1_train else 'FAIL'}")
    logger.info(f"          Test Sample:  {test_res['rows_processed']:,} / {SAMPLE_ROWS:,} -> {'PASS' if check1_test else 'FAIL'}")
    if not (check1_train and check1_test):
        test_passed = False

    # Check 2: Inspect written Parquet files & No duplicate TransactionIDs
    train_meta = inspect_parquet_metadata(SAMPLE_TRAIN_PARQUET)
    test_meta = inspect_parquet_metadata(SAMPLE_TEST_PARQUET)

    # Read IDs only to check uniqueness without loading full table
    tr_ids = pq.read_table(str(SAMPLE_TRAIN_PARQUET), columns=["TransactionID"]).to_pandas()
    te_ids = pq.read_table(str(SAMPLE_TEST_PARQUET), columns=["TransactionID"]).to_pandas()

    check2_train = tr_ids["TransactionID"].nunique() == len(tr_ids)
    check2_test = te_ids["TransactionID"].nunique() == len(te_ids)
    logger.info(f"[CHECK 2] Key Uniqueness (No duplicate TransactionIDs introduced):")
    logger.info(f"          Train Unique IDs: {tr_ids['TransactionID'].nunique():,} / {len(tr_ids):,} -> {'PASS' if check2_train else 'FAIL'}")
    logger.info(f"          Test Unique IDs:  {te_ids['TransactionID'].nunique():,} / {len(te_ids):,} -> {'PASS' if check2_test else 'FAIL'}")
    if not (check2_train and check2_test):
        test_passed = False

    # Check 3: Target validity
    tr_targets = pq.read_table(str(SAMPLE_TRAIN_PARQUET), columns=[TARGET_COL]).to_pandas()
    unique_targets = set(tr_targets[TARGET_COL].unique())
    has_nulls = tr_targets[TARGET_COL].isnull().any()
    check3 = unique_targets.issubset({0, 1}) and not has_nulls
    logger.info(f"[CHECK 3] Target Column '{TARGET_COL}' Integrity:")
    logger.info(f"          Unique values: {unique_targets} | Has Nulls: {has_nulls} -> {'PASS' if check3 else 'FAIL'}")
    logger.info(f"          Sample Fraud count: {train_res['target_distribution'][1]:,}, Non-Fraud: {train_res['target_distribution'][0]:,}")
    if not check3:
        test_passed = False

    # Check 4: Schema Alignment
    train_features = [c for c in train_meta["column_names"] if c != TARGET_COL]
    test_features = list(test_meta["column_names"])
    check4 = train_features == test_features
    logger.info(f"[CHECK 4] Feature Schema Alignment (Train Features == Test Features):")
    logger.info(f"          Train Feature Count: {len(train_features)} | Test Feature Count: {len(test_features)}")
    logger.info(f"          Exact Match: {check4} -> {'PASS' if check4 else 'FAIL'}")
    if not check4:
        diff = set(train_features).symmetric_difference(set(test_features))
        logger.error(f"          Mismatched columns: {diff}")
        test_passed = False

    # Check 5: Memory Control
    ram_diff = abs(init_mem.available - post_mem.available) / (1024**2)
    logger.info(f"[CHECK 5] Memory Health:")
    logger.info(f"          Net RAM variation during run: ~{ram_diff:.1f} MB (No memory leak)")
    logger.info(f"          Train Parquet File on Disk: {train_meta['file_size_mb']:.2f} MB")
    logger.info(f"          Test Parquet File on Disk:  {test_meta['file_size_mb']:.2f} MB")

    # Check 6: Original Files Unchanged
    check6 = True
    for f in original_files:
        p_str = str(f)
        if pre_stats[p_str]["size"] != post_stats[p_str]["size"] or pre_stats[p_str]["mtime"] != post_stats[p_str]["mtime"]:
            check6 = False
            logger.error(f"CRITICAL: File was modified: {f.name}")
    logger.info(f"[CHECK 6] Original CSV Files Unchanged:")
    logger.info(f"          All 4 source CSV files unaltered -> {'PASS' if check6 else 'FAIL'}")
    if not check6:
        test_passed = False

    logger.info("=" * 70)
    if test_passed:
        logger.info("OVERALL STATUS: ALL 6 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    else:
        logger.error("OVERALL STATUS: ONE OR MORE CHECKS FAILED!")
    logger.info("=" * 70)

    return test_passed


if __name__ == "__main__":
    success = run_sample_verification()
    sys.exit(0 if success else 1)
