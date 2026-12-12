"""Train-only preprocessing and held-out evaluation for subset search.

The MoE rank split is reused for *selection*, not independent confirmation.
No MoE is retrained here and the test partition is read for scoring only when
save_selected(..., evaluate_test=True) is explicitly requested.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import numbers
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from .MoE import GenericMoE, MoEConfig, _onehot, _positive_probability
    from .data_contract import dataset_fingerprint
else:
    from MoE import GenericMoE, MoEConfig, _onehot, _positive_probability
    from data_contract import dataset_fingerprint

SPLIT_NAMES = ("train", "gate", "rank", "test")


def load_split_indices(path: str | Path) -> dict[str, np.ndarray]:
    """Load positional indices without allowing pickled objects."""
    with np.load(Path(path), allow_pickle=False) as saved:
        if set(saved.files) != set(SPLIT_NAMES):
            raise ValueError(f"Split file must contain exactly {SPLIT_NAMES}")
        return {name: saved[name].copy() for name in SPLIT_NAMES}


@dataclass
class EvaluationConfig:
    max_train_rows: int | None = None
    random_state: int = 42
    model_params: dict[str, Any] = field(default_factory=dict)
    max_fpr: float = .002

    def __post_init__(self) -> None:
        if self.max_train_rows is not None and (
            isinstance(self.max_train_rows, bool)
            or not isinstance(self.max_train_rows, numbers.Integral)
            or self.max_train_rows < 2
        ):
            raise ValueError("max_train_rows must be null or an integer of at least 2")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, numbers.Integral):
            raise ValueError("random_state must be an integer")
        if not 0 <= self.random_state <= 2**32 - 1:
            raise ValueError("random_state must be between 0 and 2**32-1")
        if isinstance(self.max_fpr, bool) or not isinstance(self.max_fpr, numbers.Real) or not np.isfinite(self.max_fpr) or not 0 <= self.max_fpr <= 1:
            raise ValueError("max_fpr must be finite and between 0 and 1")
        if not isinstance(self.model_params, dict) or any(not isinstance(k, str) for k in self.model_params):
            raise ValueError("model_params must be a parameter mapping")
        if "random_state" in self.model_params and self.model_params["random_state"] != self.random_state:
            raise ValueError("Use EvaluationConfig.random_state for a fixed candidate model seed")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "EvaluationConfig":
        if not isinstance(values, dict):
            raise ValueError("Evaluation configuration must be a JSON object")
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown evaluation settings: {sorted(unknown)}")
        return cls(**values)


def select_threshold(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Choose max calibration recall under FPR <= limit; ties favor higher t.

    Predictions use score >= t. A finite t > 1 represents the all-normal rule,
    including when the DT returns only 0/1 leaf probabilities.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores) or not len(y):
        raise ValueError("Calibration labels and scores must be matching nonempty vectors")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Calibration requires both normal and attack labels")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Calibration scores must be finite probabilities in [0, 1]")
    if not np.isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    # Evaluate only after every member of a tied-score group is predicted positive.
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    tp = np.cumsum(sorted_y == 1)
    fp = np.cumsum(sorted_y == 0)
    negatives = int(np.sum(y == 0))
    best_threshold, best_tp = float(np.nextafter(1., np.inf)), 0
    for end in ends:
        if fp[end] / negatives <= max_fpr and int(tp[end]) > best_tp:
            best_threshold = float(sorted_scores[end])
            best_tp = int(tp[end])
    return best_threshold


@dataclass
class FittedSubsetModel:
    """Small checkpoint needing only selected original columns for inference."""
    features: list[str]
    frequency_columns: list[str]
    categorical_columns: list[str]
    numeric_columns: list[str]
    frequency_maps: dict[str, dict]
    pipeline: Pipeline
    threshold: float = float(np.nextafter(1., np.inf))

    def encode_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError("Prediction input must have unique DataFrame columns")
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing selected features: {sorted(missing)}")
        out = frame.loc[:, self.features].copy()
        for col in self.frequency_columns:
            strings = out[col].astype("string").fillna("__MISSING__")
            out[col] = strings.map(self.frequency_maps[col]).fillna(0).astype("float32")
        for col in self.categorical_columns:
            out[col] = out[col].astype("string").fillna("__MISSING__").astype(str)
        for col in self.numeric_columns:
            values = out[col]
            if not pd.api.types.is_numeric_dtype(values):
                values = values.astype("string").str.replace(r"\s*ms$", "", regex=True, case=False)
            out[col] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float64")
        return out

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        score = _positive_probability(self.pipeline, self.encode_frame(frame))
        return np.column_stack([1-score, score])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame)[:, 1] >= self.threshold).astype(np.int8)


class SubsetEvaluator:
    """Evaluate one subset with one DT, fixed rows, and no test feedback."""

    def __init__(
        self, data: pd.DataFrame, moe_config: MoEConfig,
        config: EvaluationConfig | None = None,
        split_indices: dict[str, np.ndarray] | None = None,
    ):
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig")
        self.config.__post_init__()
        # Reuse schema normalization only. This never calls GenericMoE.fit.
        schema = GenericMoE(moe_config)
        self.X_, self.y_ = schema._validate_data(data)
        self.features_ = list(schema.features_)
        self.frequency_columns_ = list(schema.frequency_columns_)
        self.categorical_columns_ = list(schema.categorical_columns_)
        self.numeric_columns_ = list(schema.numeric_columns_)
        if __package__:
            from .host_splits import identity_hash_frame,source_host_splits,assert_source_host_disjoint
        else:
            from host_splits import identity_hash_frame,source_host_splits,assert_source_host_disjoint
        identity=identity_hash_frame(self.X_,data,moe_config)
        self.row_groups_ = pd.util.hash_pandas_object(identity, index=False).to_numpy(dtype=np.uint64)
        if split_indices is None:
            if moe_config.split_strategy=='source_host':
                split_indices,_=source_host_splits(data,self.y_,moe_config.host_column,moe_config.random_state,moe_config.host_fold)
                split_source='reproduced_source_host_partitions'
            else:
                split_indices = schema._split(self.X_, self.y_)
                split_source = "reproduced_MoE_group_splits"
        else:
            split_source = "provided_positional_indices"
        self.split_indices_ = self._validate_splits(split_indices)
        if moe_config.split_strategy=='source_host':
            assert_source_host_disjoint(data,self.split_indices_,moe_config.host_column)
        self.train_indices_ = self._sample_train(self.split_indices_["train"])
        self.fit_count_ = 0
        self._test_evaluated = False
        self.metadata_ = {
            "n_rows": len(self.X_), "n_features": len(self.features_),
            "features": list(self.features_),
            "split_counts": {k: len(v) for k, v in self.split_indices_.items()},
            "split_source": split_source,
            "split_indices_are_positional": True,
            "data_fingerprint": dataset_fingerprint(self.X_, self.y_),
            "fingerprint_algorithm": "SHA256 ordered schema + pandas row hashes + normalized int8 y; v1",
            "n_train_used": len(self.train_indices_),
            "max_train_rows": self.config.max_train_rows,
            "test_evaluated": False,
            "selection_split": "rank", "threshold_calibration_split": "gate",
            "notes": [
                "gate/rank partitions may already have been used upstream by MoE; rank is selection data, not independent confirmation.",
                "Saved selected model uses the fixed search-training rows, not a combined full-development refit or two-stage cascade.",
                "Positional split indices require the identical dataset row order; an external ranking's provenance must be checked separately.",
            ],
        }
        if moe_config.split_strategy=='source_host':
            self.metadata_['host_fingerprint']=dataset_fingerprint(data[[moe_config.host_column]],self.y_)
            self.metadata_['host_column']=moe_config.host_column
            self.metadata_['source_host_overlap']=False

    def _validate_splits(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if not isinstance(values, dict) or set(values) != set(SPLIT_NAMES):
            raise ValueError(f"Splits must contain exactly {SPLIT_NAMES}")
        n = len(self.X_)
        owners = np.full(n, -1, dtype=np.int8)
        output = {}
        for owner, name in enumerate(SPLIT_NAMES):
            idx = np.asarray(values[name])
            if idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer) or np.issubdtype(idx.dtype, np.bool_):
                raise ValueError(f"Split {name} must be a nonempty integer vector")
            if np.any(idx < 0) or np.any(idx >= n):
                raise ValueError(f"Split {name} contains out-of-range indices")
            if len(np.unique(idx)) != len(idx) or np.any(owners[idx] != -1):
                raise ValueError("Split indices contain duplicated or overlapping rows")
            output[name] = idx.astype(np.int64, copy=True)
            owners[idx] = owner
            if name in ("train", "gate", "rank") and len(np.unique(self.y_[idx])) != 2:
                raise ValueError(f"Split {name} must contain both target classes")
        if np.any(owners == -1):
            raise ValueError("Splits must cover every input row exactly once")
        order = np.argsort(self.row_groups_, kind="stable")
        groups, group_owners = self.row_groups_[order], owners[order]
        if np.any((groups[1:] == groups[:-1]) & (group_owners[1:] != group_owners[:-1])):
            raise ValueError("Identical full-input rows may not cross split boundaries")
        return output

    def _sample_train(self, train: np.ndarray) -> np.ndarray:
        limit = self.config.max_train_rows
        if limit is None or limit >= len(train):
            return train.copy()
        try:
            sampled, _ = train_test_split(
                train, train_size=int(limit), random_state=self.config.random_state,
                stratify=self.y_[train],
            )
        except ValueError as error:
            raise ValueError(f"Cannot create the fixed stratified training subset: {error}") from error
        if len(np.unique(self.y_[sampled])) != 2:
            raise ValueError("Fixed training subset must contain both target classes")
        return np.asarray(sampled, dtype=np.int64)

    def _features(self, features: list[str]) -> list[str]:
        if not isinstance(features, (list, tuple)) or not features or any(not isinstance(c, str) for c in features):
            raise ValueError("features must be a nonempty list of original column names")
        if len(set(features)) != len(features):
            raise ValueError("Subset contains duplicate feature names")
        unknown = set(features) - set(self.features_)
        if unknown:
            raise ValueError(f"Unknown subset features: {sorted(unknown)}")
        # Equivalent subsets always use the same column order and model seed.
        chosen = set(features)
        return [c for c in self.features_ if c in chosen]

    def _fit_subset(self, features: list[str]) -> FittedSubsetModel:
        params = {
            "max_depth": 20, "min_samples_leaf": 2, "class_weight": "balanced",
            **self.config.model_params, "random_state": self.config.random_state,
        }
        model = self._fit_detector(features, self.train_indices_, DecisionTreeClassifier(**params))
        gate = self.split_indices_["gate"]
        model.threshold = select_threshold(
            self.y_[gate], model.predict_proba(self.X_.iloc[gate])[:, 1], self.config.max_fpr,
        )
        return model

    def _fit_detector(self, features, train, estimator, *, categorical_encoder=None) -> FittedSubsetModel:
        """Fit the shared encoder and classifier on explicit development rows."""
        features = self._features(features)
        freq = [c for c in features if c in self.frequency_columns_]
        cats = [c for c in features if c in self.categorical_columns_]
        nums = [c for c in features if c not in cats]
        plain_nums = [c for c in features if c in self.numeric_columns_]
        maps = {
            c: self.X_.iloc[train][c].astype("string").fillna("__MISSING__").value_counts(normalize=True).to_dict()
            for c in freq
        }
        transformers = []
        if cats:
            step = ("onehot", _onehot()) if categorical_encoder is None else ("encoder", categorical_encoder)
            transformers.append(("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                step,
            ]), cats))
        if nums:
            transformers.append(("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ]), nums))
        pipeline = Pipeline([
            ("preprocess", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("model", estimator),
        ])
        model = FittedSubsetModel(features, freq, cats, plain_nums, maps, pipeline)
        pipeline.fit(model.encode_frame(self.X_.iloc[train]), self.y_[train])
        self.fit_count_ += 1
        return model

    def _metrics(self, model: FittedSubsetModel, indices: np.ndarray) -> dict:
        y = self.y_[indices]
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Metric evaluation requires both target classes")
        scores = model.predict_proba(self.X_.iloc[indices])[:, 1]
        predicted = scores >= model.threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        tn = int(np.sum(~predicted & (y == 0)))
        fn = int(np.sum(~predicted & (y == 1)))
        recall = tp/(tp+fn)
        fpr = fp/(fp+tn)
        precision = tp/(tp+fp) if tp+fp else 0.
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
        return {
            "recall": float(recall), "fpr": float(fpr),
            "precision": float(precision), "f1": float(f1),
            "ap": float(average_precision_score(y, scores)),
            "threshold": float(model.threshold),
            "node_count": int(model.pipeline.named_steps["model"].tree_.node_count),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n_train": len(self.train_indices_), "n_evaluated": len(indices),
        }

    def __call__(self, features: list[str]) -> dict:
        if self._test_evaluated:
            raise ValueError("Test was evaluated; this evaluator is frozen against further search")
        model = self._fit_subset(features)
        return self._metrics(model, self.split_indices_["rank"])

    def save_selected(
        self, features: list[str], output_dir: str | Path,
        evaluate_test: bool = False,
    ) -> dict:
        if not isinstance(evaluate_test, bool):
            raise TypeError("evaluate_test must be a boolean")
        if self._test_evaluated:
            raise ValueError("Test was already evaluated; this evaluator is frozen")
        model = self._fit_subset(features)
        validation = self._metrics(model, self.split_indices_["rank"])
        test_metrics = None
        if evaluate_test:
            test_metrics = self._metrics(model, self.split_indices_["test"])
            self._test_evaluated = True
            self.metadata_["test_evaluated"] = True
        metadata = {
            "features": model.features, "n_features": len(model.features),
            "model_type": "DecisionTreeClassifier", "threshold": float(model.threshold),
            "validation_metrics": validation, "test_metrics": test_metrics,
            "test_evaluated": bool(evaluate_test),
            "n_train": len(self.train_indices_),
            "training_scope": "fixed search training rows, not combined full-development refit",
            "data_fingerprint": self.metadata_["data_fingerprint"],
            "fit_count_including_selected_refit": self.fit_count_,
            "two_stage_detector": False,
        }
        # Complete fitting/evaluation before writing anything to the result path.
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path/"selected_model.joblib")
        (path/"selected_model_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
        )
        return metadata
