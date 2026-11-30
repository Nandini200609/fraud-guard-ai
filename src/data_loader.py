"""
FraudGuard AI - Memory-Safe Data Loader Module

Key Principles:
1. Never loads entire CSV files into RAM.
2. Streams transactions in configurable chunks (default: 20,000 rows).
3. Performs a Left Join on TransactionID with pre-optimized identity table.
4. Preserves 100% of transaction rows and original target values without leakage.
5. Normalizes test identity headers ('-' -> '_') strictly in-memory.
6. Writes incrementally to Parquet using PyArrow ParquetWriter.
7. Employs proactive RAM/disk safety checks and explicit garbage collection.
"""

import gc
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from config import (
    CHUNK_SIZE,
    DATA_DIR,
    ID_COL,
    LOGS_DIR,
    MIN_FREE_DISK_GB,
    MIN_FREE_RAM_MB,
    PROCESSED_DIR,
    TARGET_COL,
    TIME_COL,
)


def setup_logger(name: str = "data_loader", log_file: Optional[Path] = None) -> logging.Logger:
    """Configures console and file logging."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        if log_file is None:
            log_file = LOGS_DIR / f"{name}.log"
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger()


def check_system_resources(
    min_ram_mb: float = MIN_FREE_RAM_MB,
    min_disk_gb: float = MIN_FREE_DISK_GB,
    check_dir: Path = PROCESSED_DIR,
) -> Dict[str, float]:
    """
    Verifies that system RAM and disk space are sufficient.
    Raises MemoryError or RuntimeError if resources are critically low.
    """
    mem = psutil.virtual_memory()
    free_ram_mb = mem.available / (1024**2)
    total_ram_gb = mem.total / (1024**3)

    _, _, free_disk_bytes = shutil.disk_usage(check_dir)
    free_disk_gb = free_disk_bytes / (1024**3)

    logger.info(
        f"Resource Check: Available RAM = {free_ram_mb:.1f} MB (Total: {total_ram_gb:.2f} GB) | "
        f"Free Disk = {free_disk_gb:.2f} GB"
    )

    if free_ram_mb < min_ram_mb:
        msg = (
            f"CRITICAL: Available RAM ({free_ram_mb:.1f} MB) is below safe threshold "
            f"({min_ram_mb} MB). Halting to prevent Out-Of-Memory crash."
        )
        logger.error(msg)
        raise MemoryError(msg)

    if free_disk_gb < min_disk_gb:
        msg = (
            f"CRITICAL: Free disk space ({free_disk_gb:.2f} GB) is below safe threshold "
            f"({min_disk_gb} GB). Halting."
        )
        logger.error(msg)
        raise RuntimeError(msg)

    return {
        "free_ram_mb": free_ram_mb,
        "free_disk_gb": free_disk_gb,
    }


def load_identity_table(identity_path: Path, is_test: bool = False) -> pd.DataFrame:
    """
    Loads identity CSV into memory with dtype optimization.
    Since identity CSV is ~25MB, it loads cleanly into ~16MB RAM once downcasted.
    
    Ensures:
    1. TransactionID uniqueness.
    2. Zero nulls in TransactionID.
    3. Normalizes test identity headers ('-' to '_') strictly in-memory.
    """
    if not identity_path.exists():
        raise FileNotFoundError(f"Identity file not found: {identity_path}")

    logger.info(f"Loading identity data from {identity_path.name}...")
    df_id = pd.read_csv(identity_path)

    # In-memory header normalization for test identity
    if is_test:
        original_cols = list(df_id.columns)
        df_id.columns = [col.replace("-", "_") for col in df_id.columns]
        renamed_count = sum(1 for o, n in zip(original_cols, df_id.columns) if o != n)
        logger.info(f"Normalized {renamed_count} column headers in test identity (hyphens -> underscores).")

    # Integrity verification
    if ID_COL not in df_id.columns:
        raise ValueError(f"Required key '{ID_COL}' missing from {identity_path.name}")

    if df_id[ID_COL].isnull().any():
        raise ValueError(f"Integrity error: Found NULL values in {ID_COL} of {identity_path.name}")

    if not df_id[ID_COL].is_unique:
        raise ValueError(f"Integrity error: Duplicate {ID_COL} found in {identity_path.name}")

    # Downcast identity columns
    for col in df_id.select_dtypes(include=["float64"]).columns:
        df_id[col] = df_id[col].astype("float32")

    for col in df_id.select_dtypes(include=["int64"]).columns:
        df_id[col] = df_id[col].astype("int32")

    for col in df_id.select_dtypes(include=["object"]).columns:
        df_id[col] = df_id[col].astype(str).replace("nan", None)

    mem_usage_mb = df_id.memory_usage(deep=True).sum() / (1024**2)
    logger.info(
        f"Loaded {len(df_id):,} identity rows ({len(df_id.columns)} cols). "
        f"RAM footprint: {mem_usage_mb:.2f} MB"
    )
    return df_id


def optimize_chunk_dtypes(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Optimizes data types for a single chunk in-place.
    Float64 -> Float32
    Int64 -> Int32 (or Int8 for binary isFraud)
    Object -> string with null handling
    """
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")

    for col in df.select_dtypes(include=["int64"]).columns:
        if is_train and col == TARGET_COL:
            df[col] = df[col].astype("int8")
        else:
            df[col] = df[col].astype("int32")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string")

    return df


def process_dataset_incremental(
    transaction_path: Path,
    identity_path: Path,
    output_parquet_path: Path,
    is_train: bool = True,
    chunksize: int = CHUNK_SIZE,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Streams transaction CSV in chunks, merges with identity table via Left Join,
    and writes incrementally to Parquet on disk using PyArrow ParquetWriter.
    
    Never accumulates chunks in memory.
    """
    start_time = time.time()
    check_system_resources()

    if not transaction_path.exists():
        raise FileNotFoundError(f"Transaction file not found: {transaction_path}")

    logger.info("=" * 60)
    mode_str = "TRAIN" if is_train else "TEST"
    logger.info(f"Starting incremental processing for {mode_str} dataset")
    logger.info(f"Source Transaction: {transaction_path.name}")
    logger.info(f"Source Identity:    {identity_path.name}")
    logger.info(f"Target Output:      {output_parquet_path.name}")
    logger.info(f"Chunk Size:         {chunksize:,} rows | Max Rows: {max_rows or 'ALL'}")
    logger.info("=" * 60)

    # 1. Load pre-optimized identity table
    identity_df = load_identity_table(identity_path, is_test=not is_train)

    # 2. Setup chunk iterator
    csv_reader = pd.read_csv(
        transaction_path,
        chunksize=chunksize,
        nrows=max_rows,
        low_memory=False,
    )

    writer: Optional[pq.ParquetWriter] = None
    fixed_schema: Optional[pa.Schema] = None
    canonical_dtypes: Dict[str, Any] = {}

    total_rows_processed = 0
    total_chunks_processed = 0
    target_counts: Dict[int, int] = {0: 0, 1: 0}
    max_ram_used_mb = 0.0

    # Ensure parent output dir exists
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for chunk_idx, chunk in enumerate(csv_reader):
            chunk_start_time = time.time()
            chunk_len = len(chunk)

            # Left join on TransactionID
            merged = chunk.merge(identity_df, on=ID_COL, how="left")
            merged_len = len(merged)

            # Verification 1: Row count preservation
            if chunk_len != merged_len:
                raise ValueError(
                    f"Chunk {chunk_idx}: Row count mismatch after join! "
                    f"Before: {chunk_len}, After: {merged_len}"
                )

            # Verification 2: Key uniqueness
            if not merged[ID_COL].is_unique:
                raise ValueError(
                    f"Chunk {chunk_idx}: Duplicate {ID_COL} values detected after join!"
                )

            # Verification 3: Target column validation for train
            if is_train:
                if TARGET_COL not in merged.columns:
                    raise KeyError(f"Target column '{TARGET_COL}' missing in train chunk {chunk_idx}!")
                
                if merged[TARGET_COL].isnull().any():
                    raise ValueError(f"Chunk {chunk_idx}: Target '{TARGET_COL}' contains NULL values!")
                
                # Accumulate target distribution
                counts = merged[TARGET_COL].value_counts().to_dict()
                for k, v in counts.items():
                    target_counts[int(k)] = target_counts.get(int(k), 0) + v

            # Optimize dtypes
            merged = optimize_chunk_dtypes(merged, is_train=is_train)

            # Establish canonical dtypes and schema on first chunk
            if chunk_idx == 0:
                canonical_dtypes = {c: merged[c].dtype for c in merged.columns}
                table = pa.Table.from_pandas(merged, preserve_index=False)
                fixed_schema = table.schema
                writer = pq.ParquetWriter(
                    str(output_parquet_path),
                    fixed_schema,
                    compression="snappy",
                )
                logger.info(f"Initialized ParquetWriter with {len(fixed_schema)} columns.")
            else:
                # Enforce identical dtypes on subsequent chunks before conversion
                for col_name, dt in canonical_dtypes.items():
                    if col_name in merged.columns and merged[col_name].dtype != dt:
                        try:
                            merged[col_name] = merged[col_name].astype(dt)
                        except Exception:
                            # Fallback to string if object conversion differs
                            merged[col_name] = merged[col_name].astype("string")
                table = pa.Table.from_pandas(merged, preserve_index=False)
                table = table.cast(fixed_schema)

            # Write chunk to disk
            writer.write_table(table)

            total_rows_processed += merged_len
            total_chunks_processed += 1
            chunk_elapsed = time.time() - chunk_start_time

            # Log progress and RAM status
            mem = psutil.virtual_memory()
            used_ram_mb = (mem.total - mem.available) / (1024**2)
            if used_ram_mb > max_ram_used_mb:
                max_ram_used_mb = used_ram_mb

            logger.info(
                f"Chunk {chunk_idx:02d}: Processed & wrote {merged_len:,} rows in {chunk_elapsed:.2f}s | "
                f"Total: {total_rows_processed:,} | Avail RAM: {mem.available / (1024**2):.1f} MB"
            )

            # Check safety barrier
            if (mem.available / (1024**2)) < MIN_FREE_RAM_MB:
                raise MemoryError(
                    f"Safety threshold reached: Available RAM ({mem.available / (1024**2):.1f} MB) < {MIN_FREE_RAM_MB} MB"
                )

            # Clean up memory immediately
            del chunk, merged, table
            gc.collect()

    except Exception as e:
        logger.error(f"Error during incremental processing: {str(e)}", exc_info=True)
        if writer is not None:
            writer.close()
        if output_parquet_path.exists():
            output_parquet_path.unlink()
            logger.warning(f"Removed incomplete output file: {output_parquet_path}")
        raise
    finally:
        if writer is not None:
            writer.close()
            logger.info(f"Closed ParquetWriter for {output_parquet_path.name}")
        del identity_df
        gc.collect()

    total_time = time.time() - start_time
    output_size_mb = output_parquet_path.stat().st_size / (1024**2)

    logger.info("=" * 60)
    logger.info(f"Processing Complete for {mode_str} dataset!")
    logger.info(f"Total Rows Written:   {total_rows_processed:,}")
    logger.info(f"Total Chunks:         {total_chunks_processed}")
    logger.info(f"Parquet File Size:    {output_size_mb:.2f} MB")
    logger.info(f"Total Time Taken:     {total_time:.2f} seconds")
    if is_train:
        total_samples = sum(target_counts.values())
        fraud_ratio = (target_counts[1] / total_samples) * 100 if total_samples > 0 else 0
        logger.info(
            f"Target Distribution:  Class 0 = {target_counts[0]:,}, Class 1 = {target_counts[1]:,} "
            f"({fraud_ratio:.3f}% fraud)"
        )
    logger.info("=" * 60)

    return {
        "dataset_type": mode_str,
        "rows_processed": total_rows_processed,
        "chunks_processed": total_chunks_processed,
        "parquet_size_mb": output_size_mb,
        "elapsed_seconds": total_time,
        "peak_ram_used_mb": max_ram_used_mb,
        "target_distribution": target_counts if is_train else None,
        "output_path": str(output_parquet_path),
    }


def inspect_parquet_metadata(parquet_path: Path) -> Dict[str, Any]:
    """
    Inspects parquet file schema and metadata without loading full dataset into memory.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    parquet_file = pq.ParquetFile(str(parquet_path))
    metadata = parquet_file.metadata
    schema = parquet_file.schema

    return {
        "num_rows": metadata.num_rows,
        "num_columns": metadata.num_columns,
        "num_row_groups": metadata.num_row_groups,
        "column_names": schema.names,
        "file_size_mb": parquet_path.stat().st_size / (1024**2),
    }
