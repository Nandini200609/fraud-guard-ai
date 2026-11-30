"""
FraudGuard AI - Phase 9: FastAPI Backend for Fraud Prediction

Provides high-throughput, memory-safe REST endpoints:
- GET  /health   : Model status, tree/feature counts, candidate threshold, prototype disclaimer.
- POST /predict  : Multipart CSV upload with chunked streaming inference (default: 5,000 rows/chunk).
                   Returns downloadable CSV with probabilities, predictions, and risk bands.
                   Automatically cleans up temporary input and output files.
"""

import gc
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Add project root and src to sys.path
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
for p in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src import config as cfg
from src.data_loader import setup_logger
from src.predict import (
    DEFAULT_MIN_FEATURE_RATIO,
    VALIDATION_CANDIDATE_THRESHOLD,
    FraudPredictor,
    check_ram,
)

logger = setup_logger(name="api", log_file=cfg.LOGS_DIR / "api.log")

# Initialize FastAPI application
app = FastAPI(
    title="FraudGuard AI API",
    description=(
        "Production-prototype REST API for credit card fraud detection on the IEEE-CIS dataset. "
        "Engineered with out-of-core chunked processing and strict memory safety barriers."
    ),
    version="1.0.0",
)

# Allowed frontend development origins (strictly no wildcard "*")
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# Global predictor singleton (loaded once at startup)
_predictor: Optional[FraudPredictor] = None


def get_predictor() -> FraudPredictor:
    """Returns the shared FraudPredictor instance, initializing lazily if needed."""
    global _predictor
    if _predictor is None:
        logger.info("Initializing global FraudPredictor instance for API...")
        _predictor = FraudPredictor()
    return _predictor


def remove_temporary_file(file_path: Optional[str]) -> None:
    """Safe background cleanup utility for temporary files with retry for Windows file locks."""
    if file_path and os.path.exists(file_path):
        import time
        for _ in range(5):
            try:
                os.remove(file_path)
                logger.debug(f"Temporary file cleaned up: {file_path}")
                break
            except Exception:
                time.sleep(0.05)


_DASHBOARD_STATS_CACHE: Optional[Dict[str, Any]] = None


def get_dashboard_stats_data() -> Dict[str, Any]:
    """
    Loads and caches model metadata and validation benchmark metrics from artifacts.
    Guarantees no raw/parquet datasets are loaded and RAM impact is negligible (< 50 KB).
    """
    global _DASHBOARD_STATS_CACHE
    if _DASHBOARD_STATS_CACHE is not None:
        return _DASHBOARD_STATS_CACHE

    if not cfg.MODEL_METADATA_PATH.exists():
        logger.error(f"Model metadata file missing: {cfg.MODEL_METADATA_PATH}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model metadata artifact is unavailable.",
        )

    with open(cfg.MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    fi_data: Dict[str, Any] = {}
    if cfg.FEATURE_IMPORTANCE_SUMMARY.exists():
        with open(cfg.FEATURE_IMPORTANCE_SUMMARY, "r", encoding="utf-8") as f:
            fi_data = json.load(f)

    val_metrics = meta.get("validation_metrics", {})
    candidate_metrics = val_metrics.get("candidate_metrics", {})
    default_metrics = val_metrics.get("default_p0_50", {})

    top_features = [
        {
            "feature": f.get("feature"),
            "feature_type": f.get("feature_type"),
            "gain_importance": f.get("gain_importance"),
            "gain_percentage": f.get("gain_percentage"),
            "gain_rank": f.get("gain_rank"),
            "split_rank": f.get("split_rank"),
        }
        for f in fi_data.get("top_20_by_gain", [])[:10]
    ]

    _DASHBOARD_STATS_CACHE = {
        "status": "success",
        "evaluation_type": "Offline Held-Out Validation Benchmark",
        "validation_sample_size": 30000,
        "training_sample_size": 120000,
        "model_info": {
            "model_type": meta.get("model_type", "LightGBM Binary Classifier"),
            "lightgbm_version": meta.get("lightgbm_version", "4.7.0"),
            "tree_count": meta.get("best_iteration", 327),
            "feature_count": meta.get("total_features", 432),
            "numerical_features_count": meta.get("numerical_features_count", 401),
            "categorical_features_count": meta.get("categorical_features_count", 31),
            "scale_pos_weight": meta.get("hyperparameters", {}).get("scale_pos_weight", 27.578),
            "training_duration_seconds": meta.get("training_duration_seconds", 51.54),
            "dataset_used": meta.get("dataset_used", "train_sample_120k.parquet (120,000 rows)"),
            "validation_used": meta.get("validation_used", "val_sample_30k.parquet (30,000 rows)"),
            "production_status": meta.get(
                "production_status", "PROTOTYPE ONLY - NOT PRODUCTION READY"
            ),
        },
        "candidate_threshold": {
            "threshold": candidate_metrics.get("threshold", 0.8),
            "is_production_approved": False,
            "note": (
                "Candidate threshold 0.80 derived on held-out validation sample "
                "to balance precision and recall. Prototype only; not approved for production banking."
            ),
            "precision": candidate_metrics.get("precision", 0.6954),
            "recall": candidate_metrics.get("recall", 0.5524),
            "f1_score": candidate_metrics.get("f1_score", 0.6157),
            "confusion_matrix": {
                "true_negatives": candidate_metrics.get("true_negatives", 28696),
                "false_positives": candidate_metrics.get("false_positives", 254),
                "false_negatives": candidate_metrics.get("false_negatives", 470),
                "true_positives": candidate_metrics.get("true_positives", 580),
            },
        },
        "validation_metrics": {
            "roc_auc": val_metrics.get("roc_auc", 0.92734),
            "pr_auc": val_metrics.get("pr_auc", 0.64332),
            "default_threshold_0_50": default_metrics,
            "candidate_threshold_0_80": candidate_metrics,
        },
        "threshold_sweep": meta.get("threshold_sweep_summary", []),
        "top_features_by_gain": top_features,
    }
    return _DASHBOARD_STATS_CACHE


_MODEL_METRICS_CACHE: Optional[Dict[str, Any]] = None


def get_model_metrics_data() -> Dict[str, Any]:
    """
    Loads and caches genuine offline evaluation metrics, ROC/PR curves, confusion matrix,
    and model comparison benchmarks from existing model metadata artifacts.
    """
    global _MODEL_METRICS_CACHE
    if _MODEL_METRICS_CACHE is not None:
        return _MODEL_METRICS_CACHE

    stats = get_dashboard_stats_data()
    val = stats.get("validation_metrics", {})
    cand = stats.get("candidate_threshold", {})
    cm = cand.get("confusion_matrix", {})
    sweep = stats.get("threshold_sweep", [])

    # Derive genuine ROC (FPR vs TPR) and PR (Recall vs Precision) points from threshold sweep
    roc_curve = [{"fpr": 0.0, "tpr": 0.0}]
    pr_curve = []
    for pt in sorted(sweep, key=lambda p: p["threshold"], reverse=True):
        tn = pt.get("true_negatives", 0)
        fp = pt.get("false_positives", 0)
        fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
        tpr = round(pt.get("recall", 0.0), 4)
        roc_curve.append({"fpr": fpr, "tpr": tpr})
        pr_curve.append({
            "recall": round(pt.get("recall", 0.0), 4),
            "precision": round(pt.get("precision", 0.0), 4),
        })

    # Build genuine model comparison from baseline and candidate artifacts
    comparison = [
        {
            "model": "Baseline (scale_pos_weight=27.58, threshold=0.80)",
            "precision": cand.get("precision", 0.6954),
            "recall": cand.get("recall", 0.5524),
            "f1": cand.get("f1_score", 0.6157),
            "prAuc": val.get("pr_auc", 0.64332),
        }
    ]

    candidate_meta_path = cfg.ARTIFACTS_DIR / "model_metadata_candidate_e1.json"
    if candidate_meta_path.exists():
        try:
            with open(candidate_meta_path, "r", encoding="utf-8") as f:
                c_meta = json.load(f)
            c_val = c_meta.get("validation_metrics", {})
            c_opt = c_val.get("threshold_0_50_comparison", {})
            comparison.append({
                "model": "Candidate E1 (scale_pos_weight=5.25, threshold=0.50)",
                "precision": c_opt.get("precision", 0.7338),
                "recall": c_opt.get("recall", 0.5829),
                "f1": c_opt.get("f1_score", 0.6497),
                "prAuc": c_val.get("pr_auc", 0.6837),
            })
        except Exception as e:
            logger.warning(f"Could not load Candidate E1 metadata for comparison: {e}")

    _MODEL_METRICS_CACHE = {
        "precision": cand.get("precision", 0.6954),
        "recall": cand.get("recall", 0.5524),
        "f1": cand.get("f1_score", 0.6157),
        "prAuc": val.get("pr_auc", 0.64332),
        "confusion": [
            [cm.get("true_negatives", 28696), cm.get("false_positives", 254)],
            [cm.get("false_negatives", 470), cm.get("true_positives", 580)],
        ],
        "rocCurve": roc_curve,
        "prCurve": pr_curve,
        "comparison": comparison,
    }
    return _MODEL_METRICS_CACHE


@app.on_event("startup")
def startup_event():
    """Initializes model on startup, pre-caches dashboard stats, and performs memory preflight check."""
    check_ram(cfg.MIN_FREE_RAM_MB)
    get_predictor()
    get_dashboard_stats_data()
    get_model_metrics_data()
    logger.info("FastAPI backend startup complete, model ready, and dashboard stats cached.")


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> Dict[str, Any]:
    """
    Returns API health and model metadata without exposing local paths or sensitive data.
    """
    predictor = get_predictor()
    return {
        "status": "healthy",
        "model_loaded": predictor.booster is not None,
        "model_feature_count": len(predictor.feature_names),
        "model_tree_count": predictor.num_trees,
        "default_candidate_threshold": predictor.default_threshold,
        "prototype_status": (
            "FraudGuard AI Prototype - Phase 9 "
            "(Validation candidate threshold 0.80; not approved for production banking use)"
        ),
    }


@app.get("/stats", status_code=status.HTTP_200_OK)
def get_dashboard_stats() -> Dict[str, Any]:
    """
    Returns genuine model intelligence and offline validation benchmark statistics.
    All metrics represent held-out validation data (30,000 transactions) and are cached in memory.
    """
    return get_dashboard_stats_data()


@app.get("/metrics", status_code=status.HTTP_200_OK)
def get_model_metrics() -> Dict[str, Any]:
    """
    Returns genuine offline validation metrics, ROC/PR curves, confusion matrix,
    and model comparison data derived from verified model artifacts.
    """
    return get_model_metrics_data()


@app.get("/transactions", status_code=status.HTTP_200_OK)
def get_transactions() -> list:
    """
    Stateless prototype: returns an empty list of historical transactions.
    In the production prototype, past prediction history is not stored in a persistent database.
    """
    return []


@app.post("/predict")
async def predict_csv(
    file: UploadFile = File(..., description="CSV file containing transactions to evaluate"),
    threshold: Optional[float] = Query(
        None,
        description="Decision threshold between 0 and 1 (exclusive). Defaults to 0.80.",
    ),
    chunk_size: int = Query(
        cfg.API_DEFAULT_CHUNK_SIZE,
        ge=1,
        le=50000,
        description="Processing chunk size in rows to maintain low RAM footprint.",
    ),
    include_explanations: bool = Query(
        False,
        description="Include transaction-level TreeSHAP feature explanations in output CSV.",
    ),
    top_n_features: int = Query(
        3,
        ge=1,
        le=5,
        description="Number of top positive and negative feature explanations per transaction (1 to 5, default: 3).",
    ),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Accepts a multipart CSV upload, evaluates fraud probabilities in memory-safe chunks,
    and returns a downloadable CSV containing predictions, risk levels, and optional explanations.
    """
    check_ram(cfg.MIN_FREE_RAM_MB)
    predictor = get_predictor()

    # 1. Validate File Name & Extension
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Uploaded file must be a CSV file (.csv).",
        )

    # 2. Validate Threshold
    if threshold is not None:
        if not (0.0 < threshold < 1.0):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Decision threshold must be strictly greater than 0 and less than 1, got {threshold}",
            )
        effective_threshold = float(threshold)
    else:
        effective_threshold = predictor.default_threshold

    # 3. Stream upload directly to a temporary file on disk (never hold entire file in RAM)
    temp_input_fd, temp_input_path = tempfile.mkstemp(prefix="fg_input_", suffix=".csv")
    os.close(temp_input_fd)

    temp_output_fd, temp_output_path = tempfile.mkstemp(prefix="fg_output_", suffix=".csv")
    os.close(temp_output_fd)

    try:
        bytes_written = 0
        with open(temp_input_path, "wb") as buffer:
            while chunk := await file.read(65536):  # 64 KB streaming buffer
                buffer.write(chunk)
                bytes_written += len(chunk)

        if bytes_written == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded CSV file is empty (0 bytes).",
            )

        # 4. Stream & process CSV chunk by chunk (safe conservative chunk size for explanations)
        effective_chunk_size = chunk_size
        if include_explanations and effective_chunk_size > 2000:
            logger.info(
                f"Explanations enabled: clamping chunk_size from {chunk_size} to 2000 rows for memory safety."
            )
            effective_chunk_size = 2000

        total_rows_processed = 0
        try:
            chunk_iterator = pd.read_csv(temp_input_path, chunksize=effective_chunk_size)
        except pd.errors.EmptyDataError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded CSV file contains no readable columns or data.",
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Malformed CSV file or unable to parse CSV: {str(e)}",
            )

        base_output_columns = [
            "TransactionID",
            "fraud_probability",
            "is_fraud_predicted",
            "risk_level",
            "decision_threshold",
        ]
        if include_explanations:
            output_columns = base_output_columns + [
                "top_fraud_factors",
                "top_genuine_factors",
                "base_value",
            ]
        else:
            output_columns = base_output_columns

        try:
            for chunk_idx, chunk_df in enumerate(chunk_iterator):
                if chunk_df.empty:
                    continue

                try:
                    # Predictor validates schema completeness and excludes isFraud & TransactionID
                    pred_df = predictor.predict(
                        chunk_df,
                        threshold=effective_threshold,
                        return_details=True,
                        include_explanations=include_explanations,
                        top_n_features=top_n_features,
                    )
                except ValueError as ve:
                    # Catch predictor schema errors (e.g. excessively incomplete schema < 216 features)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Input validation error: {str(ve)}",
                    )

                # Filter only desired output columns
                cols_to_write = [c for c in output_columns if c in pred_df.columns]
                pred_chunk = pred_df[cols_to_write]

                # Write incrementally to output CSV
                pred_chunk.to_csv(
                    temp_output_path,
                    mode="a" if chunk_idx > 0 else "w",
                    header=(chunk_idx == 0),
                    index=False,
                )

                total_rows_processed += len(chunk_df)

                # Free chunk memory immediately
                del chunk_df, pred_df, pred_chunk
                gc.collect()
        finally:
            if hasattr(chunk_iterator, "close"):
                chunk_iterator.close()

        if total_rows_processed == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded CSV file contains no transaction data rows.",
            )

        logger.info(
            f"Successfully processed {total_rows_processed:,} transactions in chunks of {chunk_size:,} "
            f"with threshold {effective_threshold:.2f}."
        )

        # Schedule automatic background cleanup of temporary files upon response completion
        background_tasks.add_task(remove_temporary_file, temp_input_path)
        background_tasks.add_task(remove_temporary_file, temp_output_path)

        return FileResponse(
            path=temp_output_path,
            media_type="text/csv",
            filename="fraud_predictions.csv",
            background=background_tasks,
        )

    except HTTPException:
        # Clean up temporary files immediately upon known HTTP failure
        remove_temporary_file(temp_input_path)
        remove_temporary_file(temp_output_path)
        raise

    except Exception as exc:
        # Clean up temporary files on unexpected internal failure
        remove_temporary_file(temp_input_path)
        remove_temporary_file(temp_output_path)
        logger.error(f"Unexpected error during prediction processing: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal prediction processing error: {str(exc)}",
        )


# -------------------------------------------------------------------------
# Static Files & Single Page Application (SPA) Client-Side Route Fallback
# -------------------------------------------------------------------------
FRONTEND_DIST_DIR = cfg.PROJECT_ROOT / "frontend" / "dist"
ASSETS_DIR = FRONTEND_DIST_DIR / "assets"

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa_fallback(full_path: str):
    """
    Serves the React Single-Page Application (SPA).
    - Preserves explicit API routes (/health, /stats, /predict).
    - Returns 404 for missing static assets under /assets/.
    - Serves index.html for root (/) and client routes (/bulk, /dashboard) to support browser refreshes.
    """
    # Missing asset requests under assets/ must return 404 instead of serving HTML
    if full_path.startswith("assets/"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found.")

    # Serve specific static files in dist root if present (favicon, icons, etc.)
    static_file = FRONTEND_DIST_DIR / full_path
    if full_path and static_file.is_file():
        return FileResponse(static_file)

    # Serve index.html for root and client routes (e.g., /, /bulk, /dashboard)
    index_file = FRONTEND_DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Frontend distribution build not found. Run 'npm run build' in frontend/.",
    )


if __name__ == "__main__":
    import uvicorn
    print(f"Starting FraudGuard AI API on {cfg.API_HOST}:{cfg.API_PORT}...")
    uvicorn.run("src.api:app", host=cfg.API_HOST, port=cfg.API_PORT, reload=False)
