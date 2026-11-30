# FraudGuard AI — Credit Card Fraud Detection

FraudGuard AI is an end-to-end Machine Learning system for credit card fraud detection built on the IEEE-CIS Fraud Detection dataset. It is engineered specifically for production reliability, memory safety, and high-imbalance handling.

---

## Project Structure

```
fraud guard ai/
├── src/
│   ├── config.py              # Centralized paths, memory limits, and pipeline configuration
│   ├── data_loader.py         # Memory-safe, chunked incremental Parquet data loader
│   └── test_data_loader.py    # Verification test suite for data loader operations
├── processed/                 # Compressed, type-downcasted Parquet datasets
├── artifacts/                 # Serialized models, scalers, encoders, and schemas (Phases 4-5)
├── logs/                      # Execution logs with timestamps and RAM diagnostics
└── README.md                  # Project overview and execution instructions
```

---

## Memory-Safe Data Loader

The data loader solves the primary operational hurdle: processing over **1.2 GB of CSV records** under strict memory constraints (< 1 GB available RAM).

### Key Architectural Features:
1. **Zero Accumulation Streaming**: Reads transaction data in 20,000-row chunks. Each chunk is processed and written directly to disk before reading the next chunk.
2. **PyArrow Incremental Parquet Engine**: Uses `pyarrow.parquet.ParquetWriter` with Snappy compression to output compact, typed storage files.
3. **Lossless Left Join**: Merges `train_identity` and `test_identity` on `TransactionID` without discarding transactions or creating duplicate records.
4. **Header Normalization**: Automatically converts test identity headers (`id-01` $\rightarrow$ `id_01`) in-memory to maintain 100% feature schema alignment without modifying source files.
5. **Memory Downcasting**: Floats downcasted to `float32`, IDs and Timestamps to `int32`, and targets to `int8`, achieving a 60–70% reduction in memory usage.
6. **Safety Interlocks**: Dynamically tracks available RAM and free disk space, halting gracefully if memory approaches critical limits.

---

## How to Run

### 1. Run Sample Verification Test
To verify the pipeline on a 25,000-row sample:
```bash
python src/test_data_loader.py
```

### 2. Run Full Dataset Processing
To process the complete IEEE-CIS dataset into `processed/train_merged.parquet` and `processed/test_merged.parquet`:
```python
from pathlib import Path
from src.config import (
    TRAIN_TRANSACTION_PATH,
    TRAIN_IDENTITY_PATH,
    PROCESSED_TRAIN_PARQUET,
    TEST_TRANSACTION_PATH,
    TEST_IDENTITY_PATH,
    PROCESSED_TEST_PARQUET,
    CHUNK_SIZE
)
from src.data_loader import process_dataset_incremental

# Process full training dataset
process_dataset_incremental(
    transaction_path=TRAIN_TRANSACTION_PATH,
    identity_path=TRAIN_IDENTITY_PATH,
    output_parquet_path=PROCESSED_TRAIN_PARQUET,
    is_train=True,
    chunksize=CHUNK_SIZE
)

# Process full test dataset
process_dataset_incremental(
    transaction_path=TEST_TRANSACTION_PATH,
    identity_path=TEST_IDENTITY_PATH,
    output_parquet_path=PROCESSED_TEST_PARQUET,
    is_train=False,
    chunksize=CHUNK_SIZE
)
```

---

## Prediction Pipeline (Phase 8)

The reusable inference engine [`src/predict.py`](src/predict.py) provides a high-throughput, leakage-safe scoring interface:

```python
from src.predict import FraudPredictor
import pandas as pd

# 1. Initialize predictor (loads LightGBM booster & categorical mappings)
predictor = FraudPredictor()

# 2. Score a DataFrame of transactions
df_incoming = pd.read_parquet("processed/val_sample_30k.parquet").head(10)
results = predictor.predict(df_incoming, threshold=0.80)
print(results[["TransactionID", "fraud_probability", "is_fraud_predicted", "risk_level"]])

# 3. Score a single transaction (dict / JSON payload)
tx = df_incoming.iloc[0].to_dict()
score = predictor.predict_single(tx, threshold=0.80)
print(f"Risk Level: {score['risk_level']} (P={score['fraud_probability']:.4f})")
```

---

## FastAPI Backend (Phase 9)

FraudGuard AI provides a production-prototype REST API built with FastAPI and Uvicorn. It processes incoming transaction files out-of-core in streaming chunks (default: 5,000 rows/chunk), keeping memory consumption low on resource-constrained systems.

### 1. How to Start the API

Run the following command from the project root:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Once running, interactive API documentation is accessible at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 2. Available Endpoints

#### `GET /health`
Returns system health, model status, feature and tree counts, and default decision threshold.

**Sample Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_feature_count": 432,
  "model_tree_count": 327,
  "default_candidate_threshold": 0.80,
  "prototype_status": "FraudGuard AI Prototype - Phase 9 (Validation candidate threshold 0.80; not approved for production banking use)"
}
```

#### `POST /predict`
Uploads a CSV file of transactions via `multipart/form-data`, evaluates fraud probabilities in streaming chunks, and returns a downloadable CSV file.

**Parameters:**
- `file`: CSV file (required, multipart upload)
- `threshold`: Optional float between 0 and 1 (exclusive). Defaults to `0.80`.
- `chunk_size`: Optional integer between 1 and 50,000. Defaults to `5000` rows.

**Sample `curl` Command:**
```bash
# Score CSV with default threshold (0.80)
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@transactions.csv" \
     --output fraud_predictions.csv

# Score CSV with custom threshold (e.g., 0.50) and chunk size (2,500)
curl -X POST "http://127.0.0.1:8000/predict?threshold=0.50&chunk_size=2500" \
     -F "file=@transactions.csv" \
     --output fraud_predictions.csv
```

### 3. Output CSV Columns

| Column | Data Type | Description |
| :--- | :---: | :--- |
| `TransactionID` | Integer / String | Original transaction identifier (preserved if provided in input) |
| `fraud_probability` | Float | Model-estimated probability $P(\text{isFraud}=1) \in [0.0, 1.0]$ |
| `is_fraud_predicted` | Integer | Binary classification (`1` for fraud, `0` for non-fraud) based on the threshold |
| `risk_level` | String | Categorical risk band: `LOW` ($< 0.20$), `MEDIUM` ($0.20-0.50$), `HIGH` ($0.50-0.80$), `CRITICAL` ($\ge 0.80$) |
| `decision_threshold` | Float | The threshold used for binary classification |

### 4. Decision Threshold Explanation

The default threshold is **`0.80`**, which was derived from the Phase 6 validation sweep on 30,000 validation transactions. At $p=0.80$, the model attained an optimal $F_1$-score of **0.6157** (Precision: 69.54%, Recall: 55.24%) on the stratified sample.

> **Important Note:** `0.80` is a **validation-derived prototype candidate**, not a production-certified threshold. In commercial banking operations, the operational threshold must be tailored to business risk tolerance, monetary fraud loss trade-offs, and fraud investigation team capacities.

### 5. Prototype Limitations

1. **Experimental Prototype**: Built for research and prototyping on the IEEE-CIS dataset; not certified for financial production deployment.
2. **No Authentication / Rate Limiting**: The current prototype does not enforce API key or OAuth2 authentication.
3. **Training Sample**: Model was trained on a 120,000-row stratified prototype sample of the IEEE-CIS dataset.
4. **Schema Requirement**: Input CSVs must include at least 50% (216 of 432) of the expected model features to prevent ungrounded predictions.


