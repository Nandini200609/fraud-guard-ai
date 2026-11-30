"""
Configuration settings for FraudGuard AI.
Uses pathlib.Path for cross-platform, robust file path management.
"""

import os
from pathlib import Path

# Base Paths (dynamically resolved for cross-platform portability)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT.parent / "data"))

# Project Directory Structure
SRC_DIR = PROJECT_ROOT / "src"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DIR = PROJECT_ROOT / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure runtime directories exist
for directory in [SRC_DIR, ARTIFACTS_DIR, PROCESSED_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Raw Data Files
TRAIN_TRANSACTION_PATH = DATA_DIR / "train_transaction.csv"
TRAIN_IDENTITY_PATH = DATA_DIR / "train_identity.csv"
TEST_TRANSACTION_PATH = DATA_DIR / "test_transaction.csv"
TEST_IDENTITY_PATH = DATA_DIR / "test_identity.csv"

# Processed Parquet Output Files
PROCESSED_TRAIN_PARQUET = PROCESSED_DIR / "train_merged.parquet"
PROCESSED_TEST_PARQUET = PROCESSED_DIR / "test_merged.parquet"
SAMPLE_TRAIN_PARQUET = PROCESSED_DIR / "sample_train_merged.parquet"
SAMPLE_TEST_PARQUET = PROCESSED_DIR / "sample_test_merged.parquet"

# Data Processing Parameters
CHUNK_SIZE = 20000          # 10,000 to 25,000 rows per chunk to maintain < 100MB RAM footprint
MIN_FREE_RAM_MB = 350       # Safety barrier: stop if available RAM falls below 350 MB
MIN_FREE_DISK_GB = 2.0      # Safety barrier: stop if free disk space is less than 2 GB

# Column Definitions
ID_COL = "TransactionID"
TARGET_COL = "isFraud"
TIME_COL = "TransactionDT"

# Phase 5 Sample and Preprocessing Artifact Paths
TRAIN_SAMPLE_120K_PARQUET = PROCESSED_DIR / "train_sample_120k.parquet"
VAL_SAMPLE_30K_PARQUET = PROCESSED_DIR / "val_sample_30k.parquet"
CATEGORICAL_MAPPINGS_PATH = ARTIFACTS_DIR / "categorical_mappings.joblib"
SPLIT_INDICES_PATH = ARTIFACTS_DIR / "sample_split_indices.joblib"
PREPROCESSING_METADATA_PATH = ARTIFACTS_DIR / "preprocessing_metadata.json"

# Phase 6 Model Paths
MODEL_PATH = ARTIFACTS_DIR / "lightgbm_baseline.txt"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

# Phase 7 Reports and Feature Importance Paths
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_IMPORTANCE_CSV = ARTIFACTS_DIR / "feature_importance.csv"
FEATURE_IMPORTANCE_SUMMARY = ARTIFACTS_DIR / "feature_importance_summary.json"
FEATURE_IMPORTANCE_GAIN_PNG = REPORTS_DIR / "feature_importance_gain.png"
FEATURE_IMPORTANCE_SPLIT_PNG = REPORTS_DIR / "feature_importance_split.png"

# Phase 9 API Configuration (reads from environment for cloud deployment)
API_HOST = os.environ.get("HOST", "0.0.0.0")
API_PORT = int(os.environ.get("PORT", 8000))
API_DEFAULT_CHUNK_SIZE = int(os.environ.get("API_DEFAULT_CHUNK_SIZE", 5000))



