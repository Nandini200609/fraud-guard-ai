"""
FraudGuard AI - Phase 9: Automated API Test Suite
Tests all FastAPI backend endpoints and safety features:
1. Health endpoint returns correct model status, feature count, and disclaimer.
2. Valid small CSV upload returns a downloadable CSV.
3. Output contains expected prediction columns.
4. TransactionID is preserved when provided.
5. isFraud does not enter model feature matrix (leakage prevention).
6. Invalid thresholds are rejected with HTTP 422.
7. Empty CSV is rejected with HTTP 400.
8. Invalid file format (non-.csv) is rejected with HTTP 400.
9. Extremely incomplete schema (< 50% features) is rejected with HTTP 400.
10. Natural NaN values in incoming transactions are supported.
11. Multiple chunks are processed correctly across chunk boundaries.
12. Output row count strictly matches input row count.
13. Temporary files are cleaned up after successful completion and failure.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as cfg
from src.api import app, get_predictor
from src.predict import check_ram

client = TestClient(app)


def get_sample_csv_bytes(n_rows: int = 50, include_id: bool = True, include_target: bool = False) -> bytes:
    """Reads a small sample slice from validation Parquet and converts to in-memory CSV bytes."""
    val_table = pq.read_table(str(cfg.VAL_SAMPLE_30K_PARQUET))
    df = val_table.to_pandas().head(n_rows)
    if not include_id and "TransactionID" in df.columns:
        df = df.drop(columns=["TransactionID"])
    if not include_target and "isFraud" in df.columns:
        df = df.drop(columns=["isFraud"])
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def run_api_tests():
    print("=" * 80)
    print("FraudGuard AI - Phase 9: FastAPI Backend Test Suite")
    print("=" * 80)

    init_ram = check_ram(cfg.MIN_FREE_RAM_MB)
    print(f"[TEST SETUP] Available RAM: {init_ram:.1f} MB (Safety barrier >= {cfg.MIN_FREE_RAM_MB} MB)")

    # -------------------------------------------------------------------------
    # TEST 1: Health endpoint returns correct model status
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Testing GET /health...")
    resp = client.get("/health")
    assert resp.status_code == 200, f"Health check failed: {resp.status_code} {resp.text}"
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_feature_count"] == 432
    assert data["model_tree_count"] == 327
    assert data["default_candidate_threshold"] == 0.80
    assert "not approved for production banking use" in data["prototype_status"].lower()
    # Ensure no file paths or sensitive data exposed
    assert "C:\\" not in str(data) and "/" not in data["status"]
    print(f"  -> Health payload: {data}")
    print("  -> PASSED: Health endpoint verified.")

    # -------------------------------------------------------------------------
    # TEST 2: Valid small CSV upload returns downloadable CSV
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Testing POST /predict with valid small CSV upload...")
    csv_bytes = get_sample_csv_bytes(n_rows=25, include_id=True, include_target=False)
    resp = client.post(
        "/predict",
        files={"file": ("transactions.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200, f"Predict failed: {resp.status_code} {resp.text}"
    assert "text/csv" in resp.headers.get("content-type", "")
    assert "attachment" in resp.headers.get("content-disposition", "")
    print(f"  -> Response received: {len(resp.content):,} bytes of CSV")
    print("  -> PASSED: Valid CSV upload returns downloadable CSV.")

    # -------------------------------------------------------------------------
    # TEST 3: Output contains expected prediction columns
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Verifying expected prediction columns in output CSV...")
    out_df = pd.read_csv(io.StringIO(resp.text))
    expected_cols = {"TransactionID", "fraud_probability", "is_fraud_predicted", "risk_level", "decision_threshold"}
    assert expected_cols.issubset(set(out_df.columns)), f"Columns missing! Found: {list(out_df.columns)}"
    assert out_df["decision_threshold"].iloc[0] == 0.80, "Expected default threshold 0.80 in output"
    print(f"  -> Output columns: {list(out_df.columns)}")
    print("  -> PASSED: All expected prediction columns present.")

    # -------------------------------------------------------------------------
    # TEST 4: TransactionID is preserved when provided
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Verifying TransactionID is preserved in output...")
    # Read original IDs from input
    orig_df = pd.read_csv(io.BytesIO(csv_bytes))
    assert list(out_df["TransactionID"]) == list(orig_df["TransactionID"]), "TransactionIDs do not match!"
    print(f"  -> Sample IDs preserved: {list(out_df['TransactionID'].head(3))}")
    print("  -> PASSED: TransactionID preserved in exact order.")

    # -------------------------------------------------------------------------
    # TEST 5: isFraud does not enter model feature matrix (leakage check)
    # -------------------------------------------------------------------------
    print("\n[TEST 5] Testing prediction with isFraud in input CSV (leakage prevention)...")
    csv_with_target = get_sample_csv_bytes(n_rows=10, include_id=True, include_target=True)
    resp = client.post(
        "/predict",
        files={"file": ("transactions_labeled.csv", csv_with_target, "text/csv")},
    )
    assert resp.status_code == 200
    out_target_df = pd.read_csv(io.StringIO(resp.text))
    # Confirm output does not return raw isFraud as an input feature
    assert "is_fraud_predicted" in out_target_df.columns
    # Ensure predictor itself never has isFraud in feature_names
    predictor = get_predictor()
    assert "isFraud" not in predictor.feature_names
    print("  -> PASSED: Target column isFraud strictly handled without leakage.")

    # -------------------------------------------------------------------------
    # TEST 6: Invalid threshold is rejected (HTTP 422)
    # -------------------------------------------------------------------------
    print("\n[TEST 6] Testing rejection of invalid decision thresholds...")
    for bad_t in [0.0, 1.0, -0.2, 1.5]:
        resp = client.post(
            f"/predict?threshold={bad_t}",
            files={"file": ("transactions.csv", csv_bytes, "text/csv")},
        )
        assert resp.status_code == 422, f"Failed to reject threshold {bad_t}: got {resp.status_code}"
    print("  -> PASSED: Invalid thresholds strictly rejected with HTTP 422.")

    # -------------------------------------------------------------------------
    # TEST 7: Empty CSV is rejected (HTTP 400)
    # -------------------------------------------------------------------------
    print("\n[TEST 7] Testing rejection of empty CSV...")
    resp = client.post(
        "/predict",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert resp.status_code == 400, f"Expected 400 for empty file, got {resp.status_code}"
    assert "empty" in resp.json()["detail"].lower()
    print(f"  -> Caught expected error: {resp.json()['detail']}")
    print("  -> PASSED: Empty CSV rejected with HTTP 400.")

    # -------------------------------------------------------------------------
    # TEST 8: Invalid file format (non-.csv) is rejected (HTTP 400)
    # -------------------------------------------------------------------------
    print("\n[TEST 8] Testing rejection of non-CSV file extensions...")
    resp = client.post(
        "/predict",
        files={"file": ("malicious_payload.exe", b"binary_data", "application/octet-stream")},
    )
    assert resp.status_code == 400, f"Expected 400 for non-CSV, got {resp.status_code}"
    assert "must be a csv" in resp.json()["detail"].lower()
    print("  -> PASSED: Non-CSV file extension rejected with HTTP 400.")

    # -------------------------------------------------------------------------
    # TEST 9: Extremely incomplete schema (< 50% features) is rejected (HTTP 400)
    # -------------------------------------------------------------------------
    print("\n[TEST 9] Testing rejection of extremely incomplete schema...")
    tiny_df = pd.DataFrame({"TransactionID": [101, 102], "TransactionAmt": [50.0, 100.0], "ProductCD": ["W", "C"]})
    tiny_csv = tiny_df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/predict",
        files={"file": ("tiny_schema.csv", tiny_csv, "text/csv")},
    )
    assert resp.status_code == 400, f"Expected 400 for incomplete schema, got {resp.status_code}"
    assert "incomplete input schema" in resp.json()["detail"].lower()
    print(f"  -> Caught expected rejection: {resp.json()['detail'][:90]}...")
    print("  -> PASSED: Excessively incomplete schema rejected with HTTP 400.")

    # -------------------------------------------------------------------------
    # TEST 10: Natural NaN values are supported
    # -------------------------------------------------------------------------
    print("\n[TEST 10] Testing support for naturally missing NaN values...")
    val_table = pq.read_table(str(cfg.VAL_SAMPLE_30K_PARQUET))
    sample_df = val_table.to_pandas().head(30)
    # Transactions without identity features (393 features present > 216 min)
    id_cols = [c for c in sample_df.columns if c.startswith("id_") or c in ["DeviceType", "DeviceInfo"]]
    df_no_id = sample_df.drop(columns=id_cols)
    buf_nan = io.BytesIO()
    df_no_id.to_csv(buf_nan, index=False)
    resp = client.post(
        "/predict",
        files={"file": ("no_identity.csv", buf_nan.getvalue(), "text/csv")},
    )
    assert resp.status_code == 200, f"Failed on missing identity features: {resp.text}"
    out_nan_df = pd.read_csv(io.StringIO(resp.text))
    assert len(out_nan_df) == 30
    assert not out_nan_df["fraud_probability"].isna().any()
    print("  -> Successfully scored 30 rows with 39 missing identity columns.")
    print("  -> PASSED: Naturally missing values natively supported.")

    # -------------------------------------------------------------------------
    # TEST 11: Multiple chunks are processed correctly
    # -------------------------------------------------------------------------
    print("\n[TEST 11] Testing multiple chunks processing across chunk boundaries...")
    multi_chunk_csv = get_sample_csv_bytes(n_rows=75, include_id=True, include_target=False)
    # Force small chunk_size=20 so 75 rows span 4 chunks (20, 20, 20, 15)
    resp = client.post(
        "/predict?chunk_size=20",
        files={"file": ("multi_chunk.csv", multi_chunk_csv, "text/csv")},
    )
    assert resp.status_code == 200
    multi_out_df = pd.read_csv(io.StringIO(resp.text))
    assert len(multi_out_df) == 75, f"Expected 75 rows, got {len(multi_out_df)}"
    print(f"  -> Successfully streamed and concatenated 4 chunks to produce {len(multi_out_df)} rows.")
    print("  -> PASSED: Multiple chunk streaming verified.")

    # -------------------------------------------------------------------------
    # TEST 12: Output row count matches input row count
    # -------------------------------------------------------------------------
    print("\n[TEST 12] Verifying exact row count preservation...")
    for n in [1, 15, 60]:
        test_bytes = get_sample_csv_bytes(n_rows=n, include_id=True)
        resp = client.post("/predict", files={"file": ("check_count.csv", test_bytes, "text/csv")})
        assert resp.status_code == 200
        res_df = pd.read_csv(io.StringIO(resp.text))
        assert len(res_df) == n, f"Row count mismatch! Input {n}, Output {len(res_df)}"
    print("  -> Verified exact row counts for 1, 15, and 60 rows.")
    print("  -> PASSED: Output row count strictly matches input row count.")

    # -------------------------------------------------------------------------
    # TEST 13: Temporary files are cleaned up after completion and failure
    # -------------------------------------------------------------------------
    print("\n[TEST 13] Verifying temporary file cleanup...")
    # Check that no stray fg_input_ or fg_output_ files exist in temp directory
    temp_dir = Path(tempfile.gettempdir())
    stray_before = list(temp_dir.glob("fg_*.csv"))
    # Run a prediction
    resp = client.post("/predict", files={"file": ("cleanup_test.csv", csv_bytes, "text/csv")})
    assert resp.status_code == 200
    # Run a failed prediction to test failure cleanup
    resp_fail = client.post("/predict", files={"file": ("fail.csv", b"corrupted", "text/csv")})
    assert resp_fail.status_code in [400, 422, 500]
    import time
    time.sleep(0.15)
    stray_after = list(temp_dir.glob("fg_*.csv"))
    print(f"  -> Stray temp files before: {len(stray_before)}, after: {len(stray_after)}")
    assert len(stray_after) <= len(stray_before), f"Temp files leaked! Found: {stray_after}"
    print("  -> PASSED: Temporary files cleanly deleted on completion and error.")

    # -------------------------------------------------------------------------
    # TEST 14: Explanation-enabled API upload returns the 3 additional columns
    # -------------------------------------------------------------------------
    print("\n[TEST 14] Testing POST /predict with include_explanations=true...")
    exp_test_bytes = get_sample_csv_bytes(n_rows=10, include_id=True, include_target=False)
    resp_exp = client.post(
        "/predict?include_explanations=true&top_n_features=3",
        files={"file": ("exp_test.csv", exp_test_bytes, "text/csv")},
    )
    assert resp_exp.status_code == 200, f"Expected 200, got {resp_exp.status_code}: {resp_exp.text}"
    exp_df = pd.read_csv(io.StringIO(resp_exp.text))
    assert len(exp_df) == 10, f"Expected 10 rows, got {len(exp_df)}"
    expected_exp_cols = [
        "TransactionID",
        "fraud_probability",
        "is_fraud_predicted",
        "risk_level",
        "decision_threshold",
        "top_fraud_factors",
        "top_genuine_factors",
        "base_value",
    ]
    assert list(exp_df.columns) == expected_exp_cols, f"Columns mismatch: {list(exp_df.columns)}"
    assert not exp_df["top_fraud_factors"].isna().any(), "top_fraud_factors contains NaN"
    assert not exp_df["top_genuine_factors"].isna().any(), "top_genuine_factors contains NaN"
    assert not exp_df["base_value"].isna().any(), "base_value contains NaN"
    assert (exp_df["base_value"] == -2.186043).all(), f"Unexpected base_value: {exp_df['base_value'].iloc[0]}"
    print(f"  -> Returned columns: {list(exp_df.columns)}")
    print(f"  -> Sample fraud factor: {exp_df['top_fraud_factors'].iloc[0]}")
    print(f"  -> Sample genuine factor: {exp_df['top_genuine_factors'].iloc[0]}")
    print("  -> PASSED: Explanation-enabled API upload verified.")

    # -------------------------------------------------------------------------
    # TEST 15: Explanation-disabled API upload retains exact existing schema
    # -------------------------------------------------------------------------
    print("\n[TEST 15] Testing POST /predict with include_explanations=false (schema invariance)...")
    resp_no_exp = client.post(
        "/predict?include_explanations=false",
        files={"file": ("no_exp_test.csv", exp_test_bytes, "text/csv")},
    )
    assert resp_no_exp.status_code == 200
    no_exp_df = pd.read_csv(io.StringIO(resp_no_exp.text))
    expected_standard_cols = [
        "TransactionID",
        "fraud_probability",
        "is_fraud_predicted",
        "risk_level",
        "decision_threshold",
    ]
    assert list(no_exp_df.columns) == expected_standard_cols, f"Columns mismatch: {list(no_exp_df.columns)}"
    assert "top_fraud_factors" not in no_exp_df.columns
    assert "top_genuine_factors" not in no_exp_df.columns
    assert "base_value" not in no_exp_df.columns
    # Probabilities must match exactly
    np.testing.assert_allclose(no_exp_df["fraud_probability"], exp_df["fraud_probability"], rtol=1e-5)
    print("  -> PASSED: Default schema and probability invariance confirmed.")

    # -------------------------------------------------------------------------
    # TEST 16: Multi-chunk upload with explanations preserves row count and ordering
    # -------------------------------------------------------------------------
    print("\n[TEST 16] Testing multi-chunk upload with explanations enabled...")
    multi_exp_bytes = get_sample_csv_bytes(n_rows=45, include_id=True, include_target=False)
    resp_multi_exp = client.post(
        "/predict?include_explanations=true&chunk_size=15&top_n_features=3",
        files={"file": ("multi_exp.csv", multi_exp_bytes, "text/csv")},
    )
    assert resp_multi_exp.status_code == 200
    multi_exp_df = pd.read_csv(io.StringIO(resp_multi_exp.text))
    assert len(multi_exp_df) == 45, f"Expected 45 rows, got {len(multi_exp_df)}"
    assert list(multi_exp_df.columns) == expected_exp_cols
    print(f"  -> Successfully streamed 3 chunks of 15 rows with explanations (total: {len(multi_exp_df)} rows).")
    print("  -> PASSED: Multi-chunk streaming with explanations verified.")

    # -------------------------------------------------------------------------
    # TEST 17: Invalid top_n_features parameter bounds are rejected
    # -------------------------------------------------------------------------
    print("\n[TEST 17] Testing rejection of invalid top_n_features bounds...")
    for inv_top in [0, -1, 6, 10]:
        resp_inv = client.post(
            f"/predict?include_explanations=true&top_n_features={inv_top}",
            files={"file": ("inv.csv", exp_test_bytes, "text/csv")},
        )
        assert resp_inv.status_code == 422, f"Expected 422 for top_n_features={inv_top}, got {resp_inv.status_code}"
    print("  -> PASSED: Invalid top_n_features strictly rejected with HTTP 422.")

    # -------------------------------------------------------------------------
    # TEST 18: GET /stats returns HTTP 200 and genuine benchmark metrics
    # -------------------------------------------------------------------------
    print("\n[TEST 18] Testing GET /stats returns genuine offline validation benchmarks...")
    stats_resp = client.get("/stats")
    assert stats_resp.status_code == 200, f"Expected 200, got {stats_resp.status_code} {stats_resp.text}"
    stats_data = stats_resp.json()

    assert stats_data["status"] == "success"
    assert stats_data["evaluation_type"] == "Offline Held-Out Validation Benchmark"
    assert stats_data["validation_sample_size"] == 30000
    assert stats_data["training_sample_size"] == 120000

    # Model info checks
    model_info = stats_data["model_info"]
    assert model_info["tree_count"] == 327
    assert model_info["feature_count"] == 432
    assert model_info["numerical_features_count"] == 401
    assert model_info["categorical_features_count"] == 31
    assert "not production ready" in model_info["production_status"].lower()

    # Candidate threshold checks
    candidate = stats_data["candidate_threshold"]
    assert candidate["threshold"] == 0.80
    assert candidate["is_production_approved"] is False
    assert candidate["precision"] == 0.6954
    assert candidate["recall"] == 0.5524
    assert candidate["f1_score"] == 0.6157

    cm = candidate["confusion_matrix"]
    assert cm["true_negatives"] == 28696
    assert cm["false_positives"] == 254
    assert cm["false_negatives"] == 470
    assert cm["true_positives"] == 580

    # Validation metrics checks
    val_m = stats_data["validation_metrics"]
    assert val_m["roc_auc"] == 0.92734
    assert val_m["pr_auc"] == 0.64332

    # Threshold sweep and feature importance checks
    sweep = stats_data["threshold_sweep"]
    assert len(sweep) == 17, f"Expected 17 threshold sweep points, got {len(sweep)}"
    assert sweep[0]["threshold"] == 0.1
    assert sweep[-1]["threshold"] == 0.9

    top_feat = stats_data["top_features_by_gain"]
    assert len(top_feat) == 10, f"Expected 10 top features by gain, got {len(top_feat)}"
    assert top_feat[0]["feature"] == "V258"
    assert top_feat[0]["gain_rank"] == 1
    assert top_feat[1]["feature"] == "V91"
    print("  -> PASSED: GET /stats verified with exact ground truth artifact values.")

    # -------------------------------------------------------------------------
    # TEST 19: GET /stats caching invariance and memory check
    # -------------------------------------------------------------------------
    print("\n[TEST 19] Testing GET /stats cached response invariance...")
    cached_resp = client.get("/stats")
    assert cached_resp.status_code == 200
    assert cached_resp.json() == stats_data, "Cached response payload differs from initial payload"
    print("  -> PASSED: GET /stats caching invariance confirmed.")

    # -------------------------------------------------------------------------
    # TEST 20: GET /transactions returns valid empty list
    # -------------------------------------------------------------------------
    print("\n[TEST 20] Testing GET /transactions returns valid empty list...")
    tx_resp = client.get("/transactions")
    assert tx_resp.status_code == 200
    assert "application/json" in tx_resp.headers.get("content-type", "")
    assert tx_resp.json() == []
    print("  -> PASSED: GET /transactions returns empty list with application/json.")

    # -------------------------------------------------------------------------
    # TEST 21: GET /metrics returns genuine offline validation metrics & curves
    # -------------------------------------------------------------------------
    print("\n[TEST 21] Testing GET /metrics returns genuine evaluation metrics...")
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "application/json" in metrics_resp.headers.get("content-type", "")
    m_data = metrics_resp.json()

    assert m_data["precision"] == 0.6954
    assert m_data["recall"] == 0.5524
    assert m_data["f1"] == 0.6157
    assert m_data["prAuc"] == 0.64332

    # Confusion matrix checks: 2x2 [[TN, FP], [FN, TP]]
    cm = m_data["confusion"]
    assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2
    assert cm[0] == [28696, 254]
    assert cm[1] == [470, 580]

    # ROC curve checks
    roc = m_data["rocCurve"]
    assert len(roc) >= 17
    assert "fpr" in roc[0] and "tpr" in roc[0]

    # PR curve checks
    pr = m_data["prCurve"]
    assert len(pr) >= 17
    assert "recall" in pr[0] and "precision" in pr[0]

    # Model comparison checks
    comp = m_data["comparison"]
    assert len(comp) >= 1
    assert comp[0]["model"].startswith("Baseline")
    assert comp[0]["precision"] == 0.6954
    assert comp[0]["recall"] == 0.5524
    print("  -> PASSED: GET /metrics verified with genuine evaluation metrics and curves.")

    final_ram = check_ram(cfg.MIN_FREE_RAM_MB)
    print(f"\n[TEST COMPLETE] All 21 API tests passed successfully! Final available RAM: {final_ram:.1f} MB")
    print("=" * 80)


if __name__ == "__main__":
    run_api_tests()


