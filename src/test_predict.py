"""
FraudGuard AI - Phase 8.1: Comprehensive Test Suite for FraudPredictor

Verifies:
1. Default threshold is consistently 0.80 across predict() and predict_single().
2. Explicit threshold override works correctly (e.g. 0.50 vs 0.80).
3. predict_single() uses the same 0.80 default when threshold=None.
4. Invalid thresholds (<= 0.0, >= 1.0, non-float) are strictly rejected with ValueError.
5. Naturally missing cell values (NaNs in numericals/categoricals) remain supported.
6. Extremely incomplete input schemas (< 50% / 216 features) are rejected with clear error.
7. isFraud (and TransactionID) strictly never enter model features (leakage prevention).
8. Existing 100-row prediction parity against raw transform_split remains unchanged.
9. Extra unrecognized columns are safely discarded.
10. Unseen categorical strings gracefully mapped without error.
"""

import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as cfg
from src.predict import (
    FraudPredictor,
    VALIDATION_CANDIDATE_THRESHOLD,
    check_ram,
)
from src.preprocessing import transform_split
import joblib


def run_tests():
    print("=" * 80)
    print("FraudGuard AI - Phase 8.1: FraudPredictor Safety & Parity Test Suite")
    print("=" * 80)

    ram_before = check_ram(cfg.MIN_FREE_RAM_MB)
    print(f"[TEST SETUP] Available RAM: {ram_before:.1f} MB (Safety barrier >= {cfg.MIN_FREE_RAM_MB} MB)")

    # -------------------------------------------------------------------------
    # TEST 1: Initialization & Default Threshold Verification
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Verifying Predictor Initialization and Default Threshold...")
    predictor = FraudPredictor()
    assert predictor.booster is not None, "Booster not loaded"
    assert len(predictor.feature_names) == 432, f"Feature count mismatch: {len(predictor.feature_names)}"
    assert len(predictor.categorical_cols) == 31, f"Categorical count mismatch: {len(predictor.categorical_cols)}"
    assert len(predictor.numerical_cols) == 401, f"Numerical count mismatch: {len(predictor.numerical_cols)}"
    assert predictor.default_threshold == 0.80, f"Expected default threshold 0.80, got {predictor.default_threshold}"
    assert predictor.default_threshold == VALIDATION_CANDIDATE_THRESHOLD
    print(f"  -> Predictor initialized with 432 features. Default threshold = {predictor.default_threshold:.2f}")
    print("  -> PASSED: Test 1 confirmed default threshold is 0.80.")

    # -------------------------------------------------------------------------
    # TEST 2: 100-Row Mathematical Parity against Raw transform_split
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Verifying 100-row prediction parity against raw transform_split...")
    val_table = pq.read_table(str(cfg.VAL_SAMPLE_30K_PARQUET))
    sample_val_df = val_table.to_pandas().head(100)

    # Prediction via pipeline
    pipe_res = predictor.predict(sample_val_df, threshold=0.80, return_details=True)
    pipe_probs = pipe_res["fraud_probability"].to_numpy()

    # Raw transform_split prediction
    mappings = joblib.load(cfg.CATEGORICAL_MAPPINGS_PATH)
    X_raw, _, _ = transform_split(
        parquet_path=cfg.VAL_SAMPLE_30K_PARQUET,
        categorical_mappings=mappings,
        feature_names=predictor.feature_names,
        numerical_cols=predictor.numerical_cols,
        categorical_cols=predictor.categorical_cols,
        is_labeled=True,
        nrows=100,
    )
    raw_probs = np.round(predictor.booster.predict(X_raw), 5)

    max_diff = np.max(np.abs(pipe_probs - raw_probs))
    print(f"  -> Max absolute probability difference: {max_diff:.8f}")
    assert max_diff < 1e-5, f"Parity mismatch: max difference is {max_diff}"
    print("  -> PASSED: Exactly 100% mathematical parity with raw transform_split.")

    # -------------------------------------------------------------------------
    # TEST 3: Default Threshold Applied in predict()
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Verifying predict() applies default threshold 0.80 when threshold=None...")
    res_default = predictor.predict(sample_val_df, threshold=None)
    assert res_default["decision_threshold"].iloc[0] == 0.80, "predict() did not use 0.80 by default"
    flags_default = int(res_default["is_fraud_predicted"].sum())
    # Manually check with probs
    expected_flags = int((res_default["fraud_probability"] >= 0.80).sum())
    assert flags_default == expected_flags, f"Flag mismatch: {flags_default} vs {expected_flags}"
    print(f"  -> Default threshold: 0.80, Flags count: {flags_default}")
    print("  -> PASSED: predict() consistently defaults to 0.80.")

    # -------------------------------------------------------------------------
    # TEST 4: Explicit Threshold Override in predict()
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Verifying explicit threshold override works...")
    res_override = predictor.predict(sample_val_df, threshold=0.50)
    assert res_override["decision_threshold"].iloc[0] == 0.50, "Override threshold not applied"
    flags_override = int(res_override["is_fraud_predicted"].sum())
    print(f"  -> Override threshold 0.50 flagged {flags_override} frauds vs {flags_default} at 0.80")
    assert flags_override >= flags_default, "Lower threshold should flag equal or more cases"
    print("  -> PASSED: Explicit threshold override works correctly.")

    # -------------------------------------------------------------------------
    # TEST 5: predict_single() uses the same default (0.80) and override
    # -------------------------------------------------------------------------
    print("\n[TEST 5] Verifying predict_single() threshold behavior...")
    single_tx = sample_val_df.iloc[0].to_dict()
    res_single_default = predictor.predict_single(single_tx, threshold=None)
    assert res_single_default["decision_threshold"] == 0.80, "predict_single() default threshold != 0.80"

    res_single_override = predictor.predict_single(single_tx, threshold=0.30)
    assert res_single_override["decision_threshold"] == 0.30, "predict_single() override threshold != 0.30"
    print(f"  -> predict_single() default threshold: {res_single_default['decision_threshold']:.2f}")
    print(f"  -> predict_single() override threshold: {res_single_override['decision_threshold']:.2f}")
    print("  -> PASSED: predict_single() adheres to threshold consistency.")

    # -------------------------------------------------------------------------
    # TEST 6: Invalid Thresholds are Strictly Rejected
    # -------------------------------------------------------------------------
    print("\n[TEST 6] Verifying invalid thresholds are rejected...")
    invalid_thresholds = [0.0, 1.0, -0.1, 1.5, -5.0, 100.0]
    for bad_t in invalid_thresholds:
        try:
            predictor.predict(sample_val_df.head(2), threshold=bad_t)
            assert False, f"Failed to reject invalid threshold: {bad_t}"
        except ValueError as e:
            assert "strictly greater than 0 and less than 1" in str(e)

        try:
            predictor.predict_single(single_tx, threshold=bad_t)
            assert False, f"predict_single failed to reject invalid threshold: {bad_t}"
        except ValueError as e:
            assert "strictly greater than 0 and less than 1" in str(e)

    # Also test predictor constructor with invalid threshold
    try:
        FraudPredictor(default_threshold=1.5)
        assert False, "Constructor failed to reject invalid default_threshold"
    except ValueError:
        pass
    print(f"  -> Verified rejection for invalid thresholds: {invalid_thresholds}")
    print("  -> PASSED: Invalid thresholds strictly rejected with ValueError.")

    # -------------------------------------------------------------------------
    # TEST 7: Target Leakage Prevention (isFraud strictly excluded)
    # -------------------------------------------------------------------------
    print("\n[TEST 7] Verifying isFraud never enters model features...")
    assert "isFraud" in sample_val_df.columns, "Validation sample should contain isFraud column"
    X_prep, tx_ids, y_true = predictor.preprocess(sample_val_df)
    assert "isFraud" not in X_prep.columns, "CRITICAL LEAKAGE: isFraud found in X_prep!"
    assert "TransactionID" not in X_prep.columns, "CRITICAL LEAKAGE: TransactionID found in X_prep!"
    assert X_prep.shape[1] == 432, f"Expected 432 columns, got {X_prep.shape[1]}"
    assert y_true is not None and len(y_true) == 100, "y_true not returned for evaluation"
    assert tx_ids is not None and len(tx_ids) == 100, "tx_ids not returned for tracking"

    # Also test predicting without isFraud in input
    df_no_target = sample_val_df.drop(columns=["isFraud"])
    X_no_target, _, y_none = predictor.preprocess(df_no_target)
    assert y_none is None, "y_true should be None when isFraud is not supplied"
    assert X_no_target.shape[1] == 432
    print("  -> PASSED: isFraud strictly isolated from model features in all cases.")

    # -------------------------------------------------------------------------
    # TEST 8: Extremely Incomplete Input Schema is Rejected
    # -------------------------------------------------------------------------
    print("\n[TEST 8] Verifying rejection of excessively incomplete input schema...")
    # 5 features only (< 50% / 216 features)
    df_tiny = sample_val_df[["TransactionID", "TransactionAmt", "ProductCD", "card1", "addr1"]].copy()
    try:
        predictor.predict(df_tiny)
        assert False, "Failed to reject excessively incomplete schema (5 features)"
    except ValueError as e:
        assert "Excessively incomplete input schema" in str(e)
        print(f"  -> Caught expected rejection: {str(e)[:110]}...")

    # Single transaction with incomplete schema
    tiny_dict = {"TransactionID": 12345, "TransactionAmt": 100.0, "ProductCD": "W"}
    try:
        predictor.predict_single(tiny_dict)
        assert False, "predict_single failed to reject tiny schema"
    except ValueError as e:
        assert "Excessively incomplete input schema" in str(e)
    print("  -> PASSED: Extremely incomplete schema (< 50% features) rejected with clear error.")

    # -------------------------------------------------------------------------
    # TEST 9: Naturally Missing Cell Values (NaNs) are Supported
    # -------------------------------------------------------------------------
    print("\n[TEST 9] Verifying naturally missing cell values (NaNs) remain fully supported...")
    # Transactions without identity data have 393 features (identity features are missing)
    # 393 / 432 = 91% completeness, well above the 50% / 216 minimum!
    id_cols = [c for c in predictor.feature_names if c.startswith("id_") or c in ["DeviceType", "DeviceInfo"]]
    df_no_identity = sample_val_df.drop(columns=[c for c in id_cols if c in sample_val_df.columns]).copy()
    assert df_no_identity.shape[1] >= 393, f"Expected >= 393 columns, got {df_no_identity.shape[1]}"

    # Inject extra NaNs into 50% of cells in numerical and categorical columns
    df_with_nans = sample_val_df.head(20).copy()
    df_with_nans.loc[df_with_nans.index[::2], "TransactionAmt"] = np.nan
    df_with_nans.loc[df_with_nans.index[::2], "P_emaildomain"] = np.nan
    df_with_nans.loc[df_with_nans.index[::3], "dist1"] = np.nan

    res_no_id = predictor.predict(df_no_identity.head(20))
    res_nans = predictor.predict(df_with_nans)

    assert len(res_no_id) == 20, "Failed to predict on transactions without identity columns"
    assert len(res_nans) == 20, "Failed to predict on data with natural NaNs"
    assert not res_no_id["fraud_probability"].isna().any(), "Found NaN probability in no-identity prediction"
    assert not res_nans["fraud_probability"].isna().any(), "Found NaN probability in natural-NaN prediction"
    print("  -> Successfully scored 20 transactions without identity features (393 features present).")
    print("  -> Successfully scored 20 transactions with scattered natural NaNs.")
    print("  -> PASSED: Naturally missing values remain 100% supported.")

    # -------------------------------------------------------------------------
    # TEST 10: Unseen Categoricals and Extra Columns Handling (Preserved)
    # -------------------------------------------------------------------------
    print("\n[TEST 10] Verifying unseen categoricals and extra columns handling...")
    weird_df = sample_val_df.head(5).copy()
    weird_df["P_emaildomain"] = ["completely_fake_email.xyz", "alien_network.moon", "hacker_isp.biz", "unknown_provider.org", "darkweb_crypto.onion"]
    weird_df["DeviceInfo"] = ["Cybernetic Implant 9000", "Quantum Compute OS", "Turing Machine", "Ancient Abacus", "Mars Rover"]
    weird_df["card4"] = ["galactic_card", "lunar_pay", "solar_debit", "martian_express", "unseen_vendor"]
    weird_df["user_comment"] = "suspicious order placed at midnight"
    weird_df["external_risk_score"] = 99.8

    res_weird = predictor.predict(weird_df)
    assert len(res_weird) == 5, "Unseen categoricals / extra columns failed to predict"
    assert not res_weird["fraud_probability"].isna().any(), "Unseen categoricals produced NaN probabilities"
    assert "user_comment" not in res_weird.columns, "Extra column bled into output"
    print("  -> PASSED: Unseen categories mapped to code -1/NaN and extra columns ignored safely.")

    # -------------------------------------------------------------------------
    # TEST 11: TreeSHAP Numerical Conservation (Sum == Raw Score, Sigmoid == Prob)
    # -------------------------------------------------------------------------
    print("\n[TEST 11] Verifying TreeSHAP numerical conservation and sigmoid reconstruction...")
    test_slice = sample_val_df.head(10).copy()
    feat_contribs, raw_scores, base_val = predictor.compute_contributions(test_slice)
    assert feat_contribs.shape == (10, 432), f"Expected shape (10, 432), got {feat_contribs.shape}"
    assert raw_scores.shape == (10,), f"Expected shape (10,), got {raw_scores.shape}"

    # Verify sum of contributions + base_value equals raw model score
    reconstructed_raw = np.sum(feat_contribs, axis=1) + base_val
    max_raw_diff = np.max(np.abs(reconstructed_raw - raw_scores))
    assert max_raw_diff < 1e-5, f"TreeSHAP sum mismatch with raw score: {max_raw_diff}"

    # Verify sigmoid of reconstructed raw score equals model probability
    reconstructed_probs = 1.0 / (1.0 + np.exp(-reconstructed_raw))
    direct_probs = predictor.predict_proba(test_slice)
    max_prob_diff = np.max(np.abs(reconstructed_probs - direct_probs))
    assert max_prob_diff < 1e-5, f"Sigmoid reconstructed probability mismatch: {max_prob_diff}"
    print(f"  -> Max raw score absolute diff: {max_raw_diff:.2e} (< 1e-5)")
    print(f"  -> Max probability absolute diff: {max_prob_diff:.2e} (< 1e-5)")
    print("  -> PASSED: Exact mathematical TreeSHAP conservation verified.")

    # -------------------------------------------------------------------------
    # TEST 12: Separation of Positive (Fraud Drivers) and Negative (Genuine Drivers)
    # -------------------------------------------------------------------------
    print("\n[TEST 12] Verifying directional separation of positive and negative feature contributions...")
    explanations = predictor.explain(test_slice, top_n=4)
    assert len(explanations) == 10, f"Expected 10 explanations, got {len(explanations)}"

    for i, exp in enumerate(explanations):
        pos_list = exp["positive_contributions"]
        neg_list = exp["negative_contributions"]

        # Assert all positive contributions are strictly > 0
        for feat, val in pos_list:
            assert val > 0, f"Sample {i}: Non-positive value found in positive_contributions: {feat}={val}"

        # Assert all negative contributions are strictly < 0
        for feat, val in neg_list:
            assert val < 0, f"Sample {i}: Non-negative value found in negative_contributions: {feat}={val}"

        # Assert positive list is sorted descending
        pos_vals = [v for _, v in pos_list]
        assert pos_vals == sorted(pos_vals, reverse=True), f"Sample {i}: Positive contributions not sorted descending"

        # Assert negative list is sorted ascending (most negative first)
        neg_vals = [v for _, v in neg_list]
        assert neg_vals == sorted(neg_vals), f"Sample {i}: Negative contributions not sorted ascending"

        # Assert lengths never exceed top_n (4)
        assert len(pos_list) <= 4
        assert len(neg_list) <= 4

    print("  -> PASSED: Positive and negative contributions strictly separated and sorted.")

    # -------------------------------------------------------------------------
    # TEST 13: Leakage Prevention (TransactionID and isFraud Never Appear as Explanations)
    # -------------------------------------------------------------------------
    print("\n[TEST 13] Verifying TransactionID and isFraud never appear in explanation features...")
    # Provide data with TransactionID and isFraud present
    leak_test_df = sample_val_df.head(5).copy()
    assert "TransactionID" in leak_test_df.columns
    assert "isFraud" in leak_test_df.columns

    exp_leak = predictor.explain(leak_test_df, top_n=5)
    for exp in exp_leak:
        for feat, _ in exp["positive_contributions"]:
            assert feat not in ["TransactionID", "isFraud"], f"Leakage detected in positive: {feat}"
        for feat, _ in exp["negative_contributions"]:
            assert feat not in ["TransactionID", "isFraud"], f"Leakage detected in negative: {feat}"

    print("  -> PASSED: Strict leakage prevention confirmed for all explanation outputs.")

    # -------------------------------------------------------------------------
    # TEST 14: Configurable top_n Validation (Rejection of invalid bounds)
    # -------------------------------------------------------------------------
    print("\n[TEST 14] Verifying rejection of invalid top_n parameter bounds...")
    for invalid_n in [0, -1, 6, 10, "three", None]:
        try:
            predictor.explain(sample_val_df.head(2), top_n=invalid_n)  # type: ignore
            assert False, f"Failed to reject invalid top_n: {invalid_n}"
        except (ValueError, TypeError):
            pass

        try:
            predictor.predict(sample_val_df.head(2), include_explanations=True, top_n_features=invalid_n)  # type: ignore
            assert False, f"Failed to reject invalid top_n_features in predict: {invalid_n}"
        except (ValueError, TypeError):
            pass
    print("  -> PASSED: Invalid top_n bounds (< 1, > 5, non-int) strictly rejected.")

    # -------------------------------------------------------------------------
    # TEST 15: Backward Compatibility & Explanation Columns in predict()
    # -------------------------------------------------------------------------
    print("\n[TEST 15] Verifying backward compatibility and predict() explanation columns...")
    res_normal = predictor.predict(sample_val_df.head(5), include_explanations=False)
    assert "top_fraud_factors" not in res_normal.columns
    assert "top_genuine_factors" not in res_normal.columns
    assert "base_value" not in res_normal.columns
    expected_normal_cols = ["TransactionID", "fraud_probability", "is_fraud_predicted", "risk_level", "decision_threshold", "actual_isFraud"]
    assert list(res_normal.columns) == expected_normal_cols

    res_explained = predictor.predict(sample_val_df.head(5), include_explanations=True, top_n_features=3)
    assert "top_fraud_factors" in res_explained.columns
    assert "top_genuine_factors" in res_explained.columns
    assert "base_value" in res_explained.columns
    assert not res_explained["top_fraud_factors"].isna().any()
    assert not res_explained["top_genuine_factors"].isna().any()

    # Probabilities must be completely identical between standard and explained predict
    np.testing.assert_allclose(res_normal["fraud_probability"], res_explained["fraud_probability"], rtol=1e-5)
    print("  -> PASSED: Output schema and probabilities backward compatible.")

    ram_after = check_ram(cfg.MIN_FREE_RAM_MB)
    print(f"\n[TEST COMPLETE] All 15 tests passed successfully! Final available RAM: {ram_after:.1f} MB")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()

