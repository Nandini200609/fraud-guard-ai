"""
FraudGuard AI - Phase 8.1: Reusable Fraud Prediction Pipeline

Key Capabilities:
1. Reusable FraudPredictor class loading trained LightGBM model and preprocessing artifacts.
2. Exact parity with Phase 5/6 training preprocessing:
   - Preserves 432 model features in exact training order.
   - Strictly excludes TransactionID and isFraud from model input X.
   - Preserves numerical NaNs in float32 without imputation.
   - Applies training-learned pd.CategoricalDtype mappings for 31 categoricals.
   - Maps unseen categories and NaNs safely to NaN (LightGBM internal code -1).
3. Robust input validation:
   - Detects and rejects excessively incomplete input schemas (< 50% / 216 features).
   - Keeps naturally missing values (NaN) within present features intact.
   - Detects and drops extra unrecognized columns safely.
   - Handles single transactions (dict/Series) and batch DataFrames.
4. Threshold consistency:
   - Consistently defaults to 0.80 across predict() and predict_single().
   - Validates that threshold must satisfy 0.0 < threshold < 1.0.
   - Explicitly documents 0.80 as a validation-derived candidate prototype threshold.
"""

import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as cfg
from src.data_loader import setup_logger

logger = setup_logger(name="predict", log_file=cfg.LOGS_DIR / "predict.log")

# Sensible default minimum feature ratio: at least 50% (216 of 432) model features
# must be present in the schema to generate valid, grounded fraud predictions.
DEFAULT_MIN_FEATURE_RATIO: float = 0.50

# Candidate decision threshold derived from validation sweep in Phase 6.
# NOTE: 0.80 is a VALIDATION-DERIVED PROTOTYPE CANDIDATE threshold (selected for optimal
# F1-score of 0.6157 on the 30,000-row validation sample), NOT a production-approved threshold.
# In an operational banking environment, business risk appetite, fraud loss tolerance,
# and manual review team capacities would dictate the operational threshold.
VALIDATION_CANDIDATE_THRESHOLD: float = 0.80


def check_ram(min_free_mb: float = 300.0) -> float:
    """Verifies that available system RAM meets the safety threshold."""
    mem = psutil.virtual_memory()
    available_mb = mem.available / (1024 ** 2)
    if available_mb < min_free_mb:
        raise MemoryError(
            f"Available RAM ({available_mb:.1f} MB) is below safe threshold ({min_free_mb:.1f} MB)."
        )
    return available_mb


class FraudPredictor:
    """
    Production-ready, reusable prediction pipeline for FraudGuard AI.
    Loads the trained LightGBM booster and applies identical preprocessing
    learned during training.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        categorical_mappings_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
        model_metadata_path: Optional[Union[str, Path]] = None,
        default_threshold: float = VALIDATION_CANDIDATE_THRESHOLD,
        min_feature_ratio: float = DEFAULT_MIN_FEATURE_RATIO,
    ):
        """
        Initializes the predictor with model artifacts and configuration.

        Parameters:
            model_path: Path to serialized LightGBM booster text file.
            categorical_mappings_path: Path to joblib dictionary of category vocabularies.
            metadata_path: Path to preprocessing metadata JSON.
            model_metadata_path: Path to model training metadata JSON.
            default_threshold: Decision threshold for fraud classification.
                               Defaults to 0.80 (Phase 6 validation-derived candidate).
                               Must satisfy: 0.0 < default_threshold < 1.0.
            min_feature_ratio: Minimum fraction of the 432 model features that must be
                               present in the incoming schema (default: 0.50 = 216 features).
        """
        check_ram(cfg.MIN_FREE_RAM_MB)

        if not (0.0 < default_threshold < 1.0):
            raise ValueError(
                f"default_threshold must be strictly greater than 0 and less than 1, got {default_threshold}"
            )
        if not (0.0 < min_feature_ratio <= 1.0):
            raise ValueError(
                f"min_feature_ratio must be between 0 and 1, got {min_feature_ratio}"
            )

        self.model_path = Path(model_path or cfg.MODEL_PATH)
        self.categorical_mappings_path = Path(
            categorical_mappings_path or cfg.CATEGORICAL_MAPPINGS_PATH
        )
        self.metadata_path = Path(metadata_path or cfg.PREPROCESSING_METADATA_PATH)
        self.model_metadata_path = Path(model_metadata_path or cfg.MODEL_METADATA_PATH)
        self.default_threshold = float(default_threshold)
        self.min_feature_ratio = float(min_feature_ratio)

        self._validate_artifact_paths()
        self._load_artifacts()

        self.min_features_required = int(np.ceil(len(self.feature_names) * self.min_feature_ratio))

        logger.info(
            f"FraudPredictor initialized successfully! Model trees: {self.num_trees}, "
            f"Total input features: {len(self.feature_names)} "
            f"(Numerical: {len(self.numerical_cols)}, Categorical: {len(self.categorical_cols)}). "
            f"Default threshold: {self.default_threshold:.2f} (validation candidate), "
            f"Min schema features required: {self.min_features_required} ({self.min_feature_ratio*100:.0f}%)"
        )

    def _validate_artifact_paths(self) -> None:
        """Validates that all required artifact files exist on disk."""
        for name, path in [
            ("Model file", self.model_path),
            ("Categorical mappings", self.categorical_mappings_path),
            ("Preprocessing metadata", self.metadata_path),
        ]:
            if not path.exists():
                raise FileNotFoundError(f"{name} not found at {path}")

    def _load_artifacts(self) -> None:
        """Loads booster, categorical dictionaries, and metadata."""
        # 1. Load LightGBM Booster
        self.booster: lgb.Booster = lgb.Booster(model_file=str(self.model_path))
        self.num_trees: int = self.booster.num_trees()
        self.booster_features: List[str] = self.booster.feature_name()

        # 2. Load categorical mappings
        self.categorical_mappings: Dict[str, List[str]] = joblib.load(
            self.categorical_mappings_path
        )

        # 3. Load preprocessing metadata
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            prep_meta = json.load(f)
        self.feature_names: List[str] = prep_meta.get("feature_names", self.booster_features)
        self.categorical_cols: List[str] = prep_meta.get(
            "categorical_columns", list(self.categorical_mappings.keys())
        )
        self.numerical_cols: List[str] = prep_meta.get(
            "numerical_columns",
            [col for col in self.feature_names if col not in self.categorical_cols],
        )

        # Validate feature counts
        if len(self.feature_names) != 432:
            raise ValueError(f"Expected 432 features, got {len(self.feature_names)}")
        if len(self.categorical_cols) != 31:
            raise ValueError(f"Expected 31 categorical features, got {len(self.categorical_cols)}")
        if len(self.numerical_cols) != 401:
            raise ValueError(f"Expected 401 numerical features, got {len(self.numerical_cols)}")

    def validate_input(
        self, df: pd.DataFrame
    ) -> Tuple[List[str], List[str], List[str], bool, bool]:
        """
        Validates the input DataFrame against the model's required 432 features.

        Returns:
            Tuple of:
            - present_model_features (list)
            - missing_model_features (list)
            - extra_unrecognized_columns (list)
            - has_transaction_id (bool)
            - has_is_fraud (bool)
        """
        cols = set(df.columns)
        has_tx_id = cfg.ID_COL in cols
        has_is_fraud = cfg.TARGET_COL in cols

        model_feat_set = set(self.feature_names)
        non_feature_cols = {cfg.ID_COL, cfg.TARGET_COL}

        present_features = [col for col in self.feature_names if col in cols]
        missing_features = [col for col in self.feature_names if col not in cols]
        extra_cols = [col for col in df.columns if col not in model_feat_set and col not in non_feature_cols]

        return present_features, missing_features, extra_cols, has_tx_id, has_is_fraud

    def preprocess(
        self, df: pd.DataFrame, copy: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
        """
        Applies exact preprocessing pipeline matching training:
        1. Separates TransactionID for tracking.
        2. Strictly excludes isFraud (if present) from model features to prevent target leakage.
        3. Enforces minimum schema completeness rule (at least min_features_required features).
        4. Fills missing features with NaN while preserving naturally missing cell values (NaN).
        5. Excludes extra unrecognized columns with an informative log.
        6. Reorders columns strictly to match the model's 432 features.
        7. Casts numerical columns to float32 (preserving NaNs).
        8. Casts categorical columns to pd.CategoricalDtype with training categories
           (unseen categories and missing values map cleanly to NaN / code -1).

        Returns:
            Tuple of (X_preprocessed, transaction_ids, true_labels)
        """
        check_ram(cfg.MIN_FREE_RAM_MB)

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df)}")

        if len(df) == 0:
            raise ValueError("Input DataFrame is empty.")

        (
            present_features,
            missing_features,
            extra_cols,
            has_tx_id,
            has_is_fraud,
        ) = self.validate_input(df)

        # CORRECTION 2: Enforce sensible minimum schema completeness rule
        if len(present_features) < self.min_features_required:
            raise ValueError(
                f"Excessively incomplete input schema: Found only {len(present_features)} of "
                f"{len(self.feature_names)} required model features "
                f"({len(present_features)/len(self.feature_names)*100:.1f}%). "
                f"A minimum of {self.min_features_required} features ({self.min_feature_ratio*100:.0f}%) "
                f"must be present in the schema to generate valid fraud predictions. "
                f"(Naturally missing cell values [NaN] within present features remain fully supported)."
            )

        # Extract TransactionID for tracking
        tx_ids: Optional[pd.Series] = df[cfg.ID_COL].copy() if has_tx_id else None

        # CORRECTION 3: Strict Target Leakage Prevention
        # If 'isFraud' is supplied in the input DataFrame, it is strictly extracted/removed
        # and NEVER included in the feature matrix X passed to the model.
        if has_is_fraud:
            logger.info(
                "Target column 'isFraud' detected in input. Strictly excluded from model feature matrix X to prevent data leakage."
            )
            y_true: Optional[pd.Series] = df[cfg.TARGET_COL].copy()
        else:
            y_true = None

        if missing_features:
            logger.warning(
                f"Input data is missing {len(missing_features)} model features. "
                f"Filling missing features with NaN. Sample missing: {missing_features[:5]}"
            )

        if extra_cols:
            logger.info(
                f"Input data contains {len(extra_cols)} extra columns not in model features. "
                f"Dropping extra columns. Sample extra: {extra_cols[:5]}"
            )

        # Create clean feature matrix matching exact 432 columns
        # df.reindex handles missing features with NaN and excludes extra columns in a single vectorized step
        X = df.reindex(columns=self.feature_names, copy=copy)

        # Explicit safety assertion against target leakage
        assert cfg.TARGET_COL not in X.columns, "CRITICAL ERROR: isFraud leaked into feature matrix X!"
        assert cfg.ID_COL not in X.columns, "CRITICAL ERROR: TransactionID leaked into feature matrix X!"

        # Numerical columns: cast to float32 while preserving NaNs
        for col in self.numerical_cols:
            if col != cfg.TIME_COL and not col.startswith("card1"):
                if X[col].dtype != "float32":
                    X[col] = X[col].astype("float32")

        # Categorical columns: apply pd.CategoricalDtype from training mappings
        for col in self.categorical_cols:
            train_cats = self.categorical_mappings[col]
            cat_type = pd.CategoricalDtype(categories=train_cats, ordered=False)
            X[col] = X[col].astype(cat_type)

        return X, tx_ids, y_true

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Computes raw fraud probabilities P(isFraud = 1) for the input transactions.

        Parameters:
            df: pandas DataFrame containing transaction features.

        Returns:
            1D numpy array of probabilities with shape (len(df),).
        """
        X, _, _ = self.preprocess(df)
        probs: np.ndarray = self.booster.predict(X)
        return probs

    def assign_risk_band(self, prob: float) -> str:
        """
        Assigns human-interpretable risk band based on predicted probability.
        - LOW: p < 0.20
        - MEDIUM: 0.20 <= p < 0.50
        - HIGH: 0.50 <= p < 0.80
        - CRITICAL: p >= 0.80
        """
        if prob < 0.20:
            return "LOW"
        elif prob < 0.50:
            return "MEDIUM"
        elif prob < 0.80:
            return "HIGH"
        else:
            return "CRITICAL"

    def compute_contributions(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Computes exact per-feature TreeSHAP contributions and base value using native LightGBM.

        Parameters:
            df: Input transactions DataFrame.

        Returns:
            Tuple of:
            - feature_contributions: np.ndarray of shape (N, 432) in log-odds space
            - raw_scores: np.ndarray of shape (N,)
            - base_value: float (dataset expected log-odds bias, constant across samples)
        """
        check_ram(cfg.MIN_FREE_RAM_MB)
        X, _, _ = self.preprocess(df)
        contribs: np.ndarray = self.booster.predict(X, pred_contrib=True)
        feature_contribs = contribs[:, :-1]
        base_value = float(contribs[0, -1])
        raw_scores = np.sum(contribs, axis=1)
        del X
        del contribs
        gc.collect()
        return feature_contribs, raw_scores, base_value

    def explain(
        self,
        df: pd.DataFrame,
        top_n: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Extracts structured top positive (fraud drivers) and top negative (genuine drivers)
        TreeSHAP contributions for each transaction.

        Parameters:
            df: Input transactions DataFrame.
            top_n: Number of top features to return for positive and negative directions (1 to 5, default 3).

        Returns:
            List of dictionaries per transaction containing:
            - transaction_id: TransactionID if present in input, else None
            - fraud_probability: Model predicted probability
            - raw_score: Raw log-odds model score (sum of contributions + base value)
            - base_value: Model base value (bias)
            - positive_contributions: List of (feature_name, contribution_value) sorted descending
            - negative_contributions: List of (feature_name, contribution_value) sorted ascending
        """
        if not isinstance(top_n, int) or not (1 <= top_n <= 5):
            raise ValueError(f"top_n must be an integer between 1 and 5, got {top_n}")

        X, tx_ids, _ = self.preprocess(df)
        contribs: np.ndarray = self.booster.predict(X, pred_contrib=True)
        feature_contribs = contribs[:, :-1]
        base_value = float(contribs[0, -1])
        raw_scores = np.sum(contribs, axis=1)
        probs = 1.0 / (1.0 + np.exp(-raw_scores))

        n_samples = len(df)
        results = []

        for i in range(n_samples):
            row_contribs = feature_contribs[i]

            # Genuinely positive contributions (pushing toward fraud: contrib > 0)
            pos_indices = np.where(row_contribs > 0)[0]
            if len(pos_indices) > 0:
                sorted_pos = pos_indices[np.argsort(-row_contribs[pos_indices])]
                top_pos_idx = sorted_pos[:top_n]
                pos_list = [(self.feature_names[idx], float(row_contribs[idx])) for idx in top_pos_idx]
            else:
                pos_list = []

            # Genuinely negative contributions (pushing toward genuine: contrib < 0)
            neg_indices = np.where(row_contribs < 0)[0]
            if len(neg_indices) > 0:
                sorted_neg = neg_indices[np.argsort(row_contribs[neg_indices])]
                top_neg_idx = sorted_neg[:top_n]
                neg_list = [(self.feature_names[idx], float(row_contribs[idx])) for idx in top_neg_idx]
            else:
                neg_list = []

            results.append({
                "transaction_id": tx_ids.iloc[i] if tx_ids is not None else None,
                "fraud_probability": round(float(probs[i]), 5),
                "raw_score": float(raw_scores[i]),
                "base_value": round(base_value, 6),
                "positive_contributions": pos_list,
                "negative_contributions": neg_list,
            })

        del X
        del contribs
        del feature_contribs
        gc.collect()

        return results

    def predict(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
        return_details: bool = True,
        include_explanations: bool = False,
        top_n_features: int = 3,
    ) -> pd.DataFrame:
        """
        Generates fraud predictions, probabilities, risk bands, and optional TreeSHAP explanations.

        Parameters:
            df: Input transactions DataFrame.
            threshold: Probability threshold for classification.
                       Defaults to self.default_threshold (0.80, validation-derived prototype candidate).
                       Must satisfy: 0.0 < threshold < 1.0.
            return_details: If True, includes TransactionID, risk band, and threshold.
            include_explanations: If True, computes and appends top positive and negative TreeSHAP
                                 feature contributions per transaction.
            top_n_features: Number of top features to include in explanations (1 to 5, default: 3).

        Returns:
            pandas DataFrame containing predictions, probabilities, and optional explanations.
        """
        thresh = self.default_threshold if threshold is None else float(threshold)
        if not (0.0 < thresh < 1.0):
            raise ValueError(
                f"Decision threshold must be strictly greater than 0 and less than 1, got {thresh}"
            )

        if include_explanations:
            if not isinstance(top_n_features, int) or not (1 <= top_n_features <= 5):
                raise ValueError(
                    f"top_n_features must be an integer between 1 and 5, got {top_n_features}"
                )

        X, tx_ids, y_true = self.preprocess(df)

        if include_explanations:
            contribs = self.booster.predict(X, pred_contrib=True)
            feature_contribs = contribs[:, :-1]
            base_value = float(contribs[0, -1])
            raw_scores = np.sum(contribs, axis=1)
            probs = 1.0 / (1.0 + np.exp(-raw_scores))
        else:
            probs = self.booster.predict(X)

        binary_preds = (probs >= thresh).astype(int)

        results = pd.DataFrame(index=df.index)

        if tx_ids is not None:
            results["TransactionID"] = tx_ids

        results["fraud_probability"] = np.round(probs, 5)
        results["is_fraud_predicted"] = binary_preds

        if return_details:
            results["risk_level"] = [self.assign_risk_band(p) for p in probs]
            results["decision_threshold"] = round(thresh, 2)

        if include_explanations:
            top_fraud_list = []
            top_genuine_list = []
            for i in range(len(df)):
                row_c = feature_contribs[i]

                pos_idx = np.where(row_c > 0)[0]
                if len(pos_idx) > 0:
                    sorted_pos = pos_idx[np.argsort(-row_c[pos_idx])][:top_n_features]
                    top_fraud_str = "; ".join(
                        f"{self.feature_names[idx]} ({row_c[idx]:+.4f})" for idx in sorted_pos
                    )
                else:
                    top_fraud_str = ""
                top_fraud_list.append(top_fraud_str)

                neg_idx = np.where(row_c < 0)[0]
                if len(neg_idx) > 0:
                    sorted_neg = neg_idx[np.argsort(row_c[neg_idx])][:top_n_features]
                    top_genuine_str = "; ".join(
                        f"{self.feature_names[idx]} ({row_c[idx]:+.4f})" for idx in sorted_neg
                    )
                else:
                    top_genuine_str = ""
                top_genuine_list.append(top_genuine_str)

            results["top_fraud_factors"] = top_fraud_list
            results["top_genuine_factors"] = top_genuine_list
            results["base_value"] = round(base_value, 6)

            del contribs
            del feature_contribs

        if return_details and y_true is not None:
            results["actual_isFraud"] = y_true

        del X
        gc.collect()

        return results

    def predict_single(
        self,
        transaction: Dict[str, Any],
        threshold: Optional[float] = None,
        include_explanations: bool = False,
        top_n_features: int = 3,
    ) -> Dict[str, Any]:
        """
        Convenience method for scoring a single transaction (e.g., from API payload).

        Parameters:
            transaction: Dictionary mapping feature names to values.
            threshold: Decision threshold for classification.
                       Defaults to self.default_threshold (0.80, validation-derived candidate).
                       Must satisfy: 0.0 < threshold < 1.0.
            include_explanations: If True, includes TreeSHAP feature explanations.
            top_n_features: Number of top features for explanations (1 to 5, default: 3).

        Returns:
            Dictionary containing prediction results for that transaction.
        """
        single_df = pd.DataFrame([transaction])
        res_df = self.predict(
            single_df,
            threshold=threshold,
            return_details=True,
            include_explanations=include_explanations,
            top_n_features=top_n_features,
        )
        return res_df.iloc[0].to_dict()


def get_default_predictor() -> FraudPredictor:
    """Helper to get an instantiated predictor with default configuration."""
    return FraudPredictor()


if __name__ == "__main__":
    print("Testing FraudPredictor initialization and basic health...")
    predictor = FraudPredictor()
    print("FraudPredictor successfully loaded and verified.")
