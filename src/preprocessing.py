"""
FraudGuard AI - Phase 5: Memory-Safe Preprocessing Pipeline

Handles:
1. Out-of-core stratified sampling (150,000 total -> 120,000 train, 30,000 val).
2. Preservation of all 432 input features (strictly excluding TransactionID and isFraud).
3. Preservation of numerical NaNs in float32 without imputation or scaling.
4. Categorical mapping learned strictly from the 120,000 training rows.
5. Consistent unseen category handling (-1 / NaN) compatible with LightGBM native categorical handling.
6. Real-time RAM monitoring and resource safety barriers.
"""

import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from config import (
    CATEGORICAL_MAPPINGS_PATH,
    DATA_DIR,
    ID_COL,
    LOGS_DIR,
    MIN_FREE_RAM_MB,
    PREPROCESSING_METADATA_PATH,
    PROCESSED_TRAIN_PARQUET,
    SPLIT_INDICES_PATH,
    TARGET_COL,
    TIME_COL,
    TRAIN_SAMPLE_120K_PARQUET,
    VAL_SAMPLE_30K_PARQUET,
)
from data_loader import setup_logger

logger = setup_logger(name="preprocessing", log_file=LOGS_DIR / "preprocessing.log")

# Exact 31 Categorical Features verified from schema
CATEGORICAL_FEATURES: List[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "id_12",
    "id_15",
    "id_16",
    "id_23",
    "id_27",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
    "DeviceType",
    "DeviceInfo",
]


def check_memory_threshold(min_ram_mb: float = MIN_FREE_RAM_MB) -> float:
    """Verifies that available RAM is above safety threshold."""
    mem = psutil.virtual_memory()
    avail_mb = mem.available / (1024**2)
    if avail_mb < min_ram_mb:
        msg = f"CRITICAL: Available RAM ({avail_mb:.1f} MB) is below threshold ({min_ram_mb} MB). Halting safely."
        logger.error(msg)
        raise MemoryError(msg)
    return avail_mb


def get_feature_names_and_types(parquet_path: Path) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns (all_features, numerical_features, categorical_features)
    strictly excluding TransactionID and isFraud.
    """
    pf = pq.ParquetFile(str(parquet_path))
    all_cols = pf.schema_arrow.names

    features = [c for c in all_cols if c not in (ID_COL, TARGET_COL)]
    cat_cols = [c for c in features if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in features if c not in CATEGORICAL_FEATURES]

    if len(features) != 432:
        raise ValueError(f"Feature count mismatch: Expected 432 features, got {len(features)}")
    if len(cat_cols) != 31:
        raise ValueError(f"Categorical count mismatch: Expected 31 categoricals, got {len(cat_cols)}")
    if len(num_cols) != 401:
        raise ValueError(f"Numerical count mismatch: Expected 401 numericals, got {len(num_cols)}")

    return features, num_cols, cat_cols


def create_out_of_core_stratified_sample(
    source_parquet: Path = PROCESSED_TRAIN_PARQUET,
    train_output_path: Path = TRAIN_SAMPLE_120K_PARQUET,
    val_output_path: Path = VAL_SAMPLE_30K_PARQUET,
    total_sample: int = 150000,
    train_size: int = 120000,
    val_size: int = 30000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Extracts a stratified 120,000 train / 30,000 val sample from source Parquet
    using row-group streaming to never load all 590,540 rows into memory at once.
    """
    logger.info("=" * 70)
    logger.info("STEP 1: CREATING STRATIFIED SAMPLE DATASETS (OUT-OF-CORE)")
    logger.info("=" * 70)

    avail_ram = check_memory_threshold()
    logger.info(f"Available RAM before sample creation: {avail_ram:.1f} MB")

    # 1. Read ONLY metadata columns (takes < 3 MB RAM)
    logger.info(f"Reading target and ID columns from {source_parquet.name}...")
    df_meta = pq.read_table(str(source_parquet), columns=[ID_COL, TARGET_COL]).to_pandas()
    total_source_rows = len(df_meta)
    logger.info(f"Loaded index metadata for {total_source_rows:,} rows. RAM: {df_meta.memory_usage().sum() / 1024**2:.2f} MB")

    # 2. Stratified selection of 150,000 total rows
    logger.info(f"Sampling {total_sample:,} stratified rows (random_state={random_state})...")
    train_val_idx, _ = train_test_split(
        df_meta.index,
        train_size=total_sample,
        stratify=df_meta[TARGET_COL],
        random_state=random_state,
    )
    df_sample = df_meta.loc[train_val_idx]

    # 3. Stratified 80:20 split into 120,000 train and 30,000 val
    train_idx, val_idx = train_test_split(
        df_sample.index,
        train_size=train_size,
        test_size=val_size,
        stratify=df_sample[TARGET_COL],
        random_state=random_state,
    )

    df_train_meta = df_meta.loc[train_idx]
    df_val_meta = df_meta.loc[val_idx]

    train_tx_ids: Set[int] = set(df_train_meta[ID_COL].tolist())
    val_tx_ids: Set[int] = set(df_val_meta[ID_COL].tolist())

    # Verify disjoint sets
    overlap = train_tx_ids.intersection(val_tx_ids)
    if len(overlap) > 0:
        raise ValueError(f"Integrity Error: Found {len(overlap)} overlapping TransactionIDs between train and val!")

    train_fraud_count = int(df_train_meta[TARGET_COL].sum())
    train_non_fraud_count = train_size - train_fraud_count
    val_fraud_count = int(df_val_meta[TARGET_COL].sum())
    val_non_fraud_count = val_size - val_fraud_count

    scale_pos_weight = train_non_fraud_count / train_fraud_count

    logger.info(f"Train Sample (120k): Non-Fraud = {train_non_fraud_count:,}, Fraud = {train_fraud_count:,} ({train_fraud_count / train_size * 100:.3f}%)")
    logger.info(f"Val Sample   (30k):  Non-Fraud = {val_non_fraud_count:,}, Fraud = {val_fraud_count:,} ({val_fraud_count / val_size * 100:.3f}%)")
    logger.info(f"Calculated scale_pos_weight for Training: {scale_pos_weight:.5f}")

    # Save split indices for exact reproducibility
    joblib.dump(
        {
            "train_indices": train_idx.to_numpy(),
            "val_indices": val_idx.to_numpy(),
            "train_tx_ids": list(train_tx_ids),
            "val_tx_ids": list(val_tx_ids),
            "random_state": random_state,
        },
        SPLIT_INDICES_PATH,
    )
    logger.info(f"Saved split indices to {SPLIT_INDICES_PATH.name}")

    # Free metadata DataFrame
    del df_meta, df_sample, df_train_meta, df_val_meta
    gc.collect()

    # 4. Stream source Parquet row groups and write filtered subsets to disk
    logger.info("Streaming Parquet row groups to extract sample files directly to disk...")
    pf = pq.ParquetFile(str(source_parquet))
    num_row_groups = pf.metadata.num_row_groups

    train_writer: Optional[pq.ParquetWriter] = None
    val_writer: Optional[pq.ParquetWriter] = None

    train_rows_written = 0
    val_rows_written = 0

    try:
        for rg_idx in range(num_row_groups):
            check_memory_threshold()
            rg_table = pf.read_row_group(rg_idx)
            rg_df = rg_table.to_pandas()

            # Filter rows for train and val
            rg_train = rg_df[rg_df[ID_COL].isin(train_tx_ids)]
            rg_val = rg_df[rg_df[ID_COL].isin(val_tx_ids)]

            if len(rg_train) > 0:
                t_table = pa.Table.from_pandas(rg_train, schema=pf.schema_arrow, preserve_index=False)
                if train_writer is None:
                    train_writer = pq.ParquetWriter(str(train_output_path), pf.schema_arrow, compression="snappy")
                train_writer.write_table(t_table)
                train_rows_written += len(rg_train)
                del t_table

            if len(rg_val) > 0:
                v_table = pa.Table.from_pandas(rg_val, schema=pf.schema_arrow, preserve_index=False)
                if val_writer is None:
                    val_writer = pq.ParquetWriter(str(val_output_path), pf.schema_arrow, compression="snappy")
                val_writer.write_table(v_table)
                val_rows_written += len(rg_val)
                del v_table

            del rg_table, rg_df, rg_train, rg_val
            gc.collect()

    finally:
        if train_writer is not None:
            train_writer.close()
        if val_writer is not None:
            val_writer.close()

    logger.info(f"Successfully extracted {train_rows_written:,} train rows -> {train_output_path.name} ({train_output_path.stat().st_size / 1024**2:.2f} MB)")
    logger.info(f"Successfully extracted {val_rows_written:,} val rows -> {val_output_path.name} ({val_output_path.stat().st_size / 1024**2:.2f} MB)")

    if train_rows_written != train_size or val_rows_written != val_size:
        raise ValueError(
            f"Extraction count mismatch! Expected {train_size}/{val_size}, got {train_rows_written}/{val_rows_written}"
        )

    return {
        "train_rows": train_rows_written,
        "val_rows": val_rows_written,
        "train_fraud_count": train_fraud_count,
        "train_non_fraud_count": train_non_fraud_count,
        "val_fraud_count": val_fraud_count,
        "val_non_fraud_count": val_non_fraud_count,
        "scale_pos_weight": scale_pos_weight,
    }


def fit_categorical_encoders(
    train_parquet_path: Path = TRAIN_SAMPLE_120K_PARQUET,
    categorical_cols: List[str] = CATEGORICAL_FEATURES,
) -> Dict[str, List[str]]:
    """
    Learns unique categories for all 31 categorical columns strictly from the 120,000 training rows.
    Missing values and unseen strings are excluded from the known category vocabulary.
    """
    logger.info("=" * 70)
    logger.info("STEP 2: LEARNING CATEGORICAL MAPPINGS FROM TRAINING SAMPLE ONLY")
    logger.info("=" * 70)

    check_memory_threshold()

    # Read only the 31 categorical columns
    logger.info(f"Reading {len(categorical_cols)} categorical columns from {train_parquet_path.name}...")
    tbl = pq.read_table(str(train_parquet_path), columns=categorical_cols)
    df_cat = tbl.to_pandas()

    mappings: Dict[str, List[str]] = {}
    for col in categorical_cols:
        # Extract unique non-null categories
        unique_vals = df_cat[col].dropna().unique().tolist()
        # Sort for deterministic index assignment
        unique_vals = sorted([str(v) for v in unique_vals])
        mappings[col] = unique_vals
        logger.info(f"  {col:<16}: {len(unique_vals):>4} unique training categories")

    del tbl, df_cat
    gc.collect()

    joblib.dump(mappings, CATEGORICAL_MAPPINGS_PATH)
    logger.info(f"Saved categorical mappings dictionary to {CATEGORICAL_MAPPINGS_PATH.name}")
    return mappings


def transform_split(
    parquet_path: Path,
    categorical_mappings: Dict[str, List[str]],
    feature_names: List[str],
    numerical_cols: List[str],
    categorical_cols: List[str],
    is_labeled: bool = True,
    nrows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Optional[pd.Series], List[int]]:
    """
    Loads and transforms a dataset split into a memory-safe, LightGBM-compatible representation:
    1. Preserves exact 432 feature columns in identical order.
    2. Excludes TransactionID from X (returns it separately for traceability).
    3. Preserves numerical NaNs without scaling or imputation.
    4. Converts categoricals to pandas CategoricalDtype using training categories.
       (Unseen categories and NaNs automatically receive code -1 / NaN).
    """
    check_memory_threshold()

    cols_to_read = [ID_COL] + feature_names
    if is_labeled:
        cols_to_read.append(TARGET_COL)

    # Read Parquet
    tbl = pq.read_table(str(parquet_path), columns=cols_to_read)
    df = tbl.to_pandas()
    if nrows is not None:
        df = df.iloc[:nrows].copy()

    # Separate TransactionID and Target
    tx_ids = df[ID_COL].tolist()
    y = df[TARGET_COL].copy() if is_labeled else None

    # Drop non-feature columns from X
    drop_cols = [ID_COL]
    if is_labeled and TARGET_COL in df.columns:
        drop_cols.append(TARGET_COL)
    X = df.drop(columns=drop_cols)

    # Ensure exact feature order
    X = X[feature_names]

    # Transform numerical columns to float32 while preserving NaNs
    for col in numerical_cols:
        if col != TIME_COL and not col.startswith("card1"):
            if X[col].dtype != "float32":
                X[col] = X[col].astype("float32")

    # Transform categorical columns to CategoricalDtype
    for col in categorical_cols:
        train_cats = categorical_mappings[col]
        cat_type = pd.CategoricalDtype(categories=train_cats, ordered=False)
        X[col] = X[col].astype(cat_type)

    del df, tbl
    gc.collect()

    return X, y, tx_ids


def run_memory_benchmark(
    train_parquet_path: Path = TRAIN_SAMPLE_120K_PARQUET,
    val_parquet_path: Path = VAL_SAMPLE_30K_PARQUET,
    benchmark_train_rows: int = 10000,
    benchmark_val_rows: int = 2500,
) -> Dict[str, Any]:
    """
    Runs a benchmark test on 10,000 train rows and 2,500 val rows
    to measure actual process memory usage and ensure safe scaling.
    """
    logger.info("=" * 70)
    logger.info("STEP 3: RUNNING MEMORY BENCHMARK (10k Train / 2.5k Val)")
    logger.info("=" * 70)

    process = psutil.Process(os.getpid())
    init_mem_mb = process.memory_info().rss / (1024**2)
    sys_avail_mb = psutil.virtual_memory().available / (1024**2)

    logger.info(f"Process Baseline RAM: {init_mem_mb:.1f} MB | System Available RAM: {sys_avail_mb:.1f} MB")

    features, num_cols, cat_cols = get_feature_names_and_types(train_parquet_path)
    mappings = joblib.load(CATEGORICAL_MAPPINGS_PATH)

    # Transform benchmark slices
    t0 = time.time()
    X_bench_tr, y_bench_tr, _ = transform_split(
        parquet_path=train_parquet_path,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
        nrows=benchmark_train_rows,
    )
    bench_tr_time = time.time() - t0

    X_bench_val, y_bench_val, _ = transform_split(
        parquet_path=val_parquet_path,
        categorical_mappings=mappings,
        feature_names=features,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        is_labeled=True,
        nrows=benchmark_val_rows,
    )

    peak_mem_mb = process.memory_info().rss / (1024**2)
    net_used_mb = peak_mem_mb - init_mem_mb
    sys_after_mb = psutil.virtual_memory().available / (1024**2)

    logger.info(f"Benchmark X_train Shape: {X_bench_tr.shape} (Transformed in {bench_tr_time:.2f}s)")
    logger.info(f"Benchmark X_val Shape:   {X_bench_val.shape}")
    logger.info(f"Process RAM at Benchmark Peak: {peak_mem_mb:.1f} MB (Net Matrix Memory: {net_used_mb:.1f} MB)")
    logger.info(f"System Available RAM after Benchmark: {sys_after_mb:.1f} MB")

    # Clean up benchmark matrices
    del X_bench_tr, y_bench_tr, X_bench_val, y_bench_val
    gc.collect()

    # Project memory to full 120,000 / 30,000 rows
    scale_factor = 120000 / benchmark_train_rows
    projected_net_mem_mb = net_used_mb * scale_factor
    logger.info(f"Projected Net Matrix RAM for 120k/30k: ~{projected_net_mem_mb:.1f} MB")

    safe_to_proceed = sys_after_mb > MIN_FREE_RAM_MB and (sys_after_mb - projected_net_mem_mb) > 200

    logger.info(f"Safety Assessment: Proceed to full 120k/30k sample = {safe_to_proceed}")
    return {
        "benchmark_train_rows": benchmark_train_rows,
        "benchmark_val_rows": benchmark_val_rows,
        "net_matrix_ram_mb": net_used_mb,
        "projected_full_ram_mb": projected_net_mem_mb,
        "safe_to_proceed": safe_to_proceed,
    }
