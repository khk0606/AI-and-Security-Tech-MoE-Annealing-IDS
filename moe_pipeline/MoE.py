"""Shared configuration/factory and the preserved grouped-expert baseline.

GenericMoE preserves the notebook's DT+HGB baseline. create_moe(config) can
instantiate the new dense soft-gated AdaptiveMoE in adaptive_moe.py.
Importing this module never loads data, trains a model, or writes a file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
import json
import numbers

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

if __package__:
    from .data_contract import dataset_fingerprint
else:
    from data_contract import dataset_fingerprint


RANKING_COLUMNS = ["순위", "변수", "전문가 그룹", "AP 감소량"]


def _name_list(value: Any, name: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{name} must be a list of nonempty column names")
    if len(value) != len(set(value)):
        raise ValueError(f"{name} contains duplicate column names")


@dataclass
class MoEConfig:
    target: str
    positive_label: Any = 1
    exclude_columns: list[str] = field(default_factory=list)
    feature_columns: list[str] | None = None
    feature_groups: dict[str, list[str]] | None = None
    frequency_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(default_factory=list)
    random_state: int = 42
    n_repeats: int = 1
    expert_params: dict[str, Any] = field(default_factory=dict)
    gate_params: dict[str, Any] = field(default_factory=dict)
    architecture: str = 'grouped_legacy'
    split_strategy: str = 'row_groups'
    host_column: str | None = None
    host_fold: int = 0
    adaptive_experts: list[str] = field(default_factory=lambda:['linear','tree','extra_trees'])
    min_experts: int = 2
    max_experts: int = 3
    expert_selection_ap_tolerance: float = .002
    adaptive_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("target must be a nonempty column name")
        if self.positive_label is None or not isinstance(
            self.positive_label, (str, numbers.Real, bool)
        ):
            raise ValueError("positive_label must be a string, boolean, or finite number")
        if isinstance(self.positive_label, numbers.Real) and not np.isfinite(self.positive_label):
            raise ValueError("positive_label must be finite")
        for name in ("exclude_columns", "frequency_columns", "categorical_columns", "numeric_columns"):
            _name_list(getattr(self, name), name)
        _name_list(self.feature_columns, "feature_columns", nullable=True)
        if self.feature_columns is not None and not self.feature_columns:
            raise ValueError("feature_columns must not be empty")
        type_names = self.frequency_columns + self.categorical_columns + self.numeric_columns
        if len(type_names) != len(set(type_names)):
            raise ValueError("frequency/categorical/numeric overrides must be disjoint")
        if self.feature_groups is not None:
            if not isinstance(self.feature_groups, dict) or not self.feature_groups:
                raise ValueError("feature_groups must be a nonempty mapping or null")
            for group, columns in self.feature_groups.items():
                if not isinstance(group, str) or not group.strip():
                    raise ValueError("expert group names must be nonempty strings")
                _name_list(columns, f"feature_groups[{group}]")
        for name in ("random_state", "n_repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.random_state <= 2**32 - 3:
            raise ValueError("random_state must be between 0 and 2**32-3")
        if self.n_repeats < 1:
            raise ValueError("n_repeats must be at least 1")
        for name in ("expert_params", "gate_params"):
            value = getattr(self, name)
            if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
                raise ValueError(f"{name} must be a mapping with string parameter names")
        if self.architecture not in {'grouped_legacy','adaptive'}:
            raise ValueError('Unknown MoE architecture')
        if self.split_strategy not in {'row_groups','source_host'}:
            raise ValueError('Unknown split strategy')
        if self.split_strategy=='source_host' and (not isinstance(self.host_column,str) or not self.host_column.strip()):
            raise ValueError('source_host splitting requires host_column')
        if isinstance(self.host_fold,bool) or not isinstance(self.host_fold,numbers.Integral) or not 0<=self.host_fold<4:
            raise ValueError('host_fold must be 0, 1, 2, or 3')
        _name_list(self.adaptive_experts,'adaptive_experts')
        if set(self.adaptive_experts)-{'linear','tree','extra_trees'}:
            raise ValueError('Unsupported adaptive expert family')
        if any(isinstance(v,bool) or not isinstance(v,numbers.Integral) for v in [self.min_experts,self.max_experts]) or not 1<=self.min_experts<=self.max_experts<=len(self.adaptive_experts):
            raise ValueError('Invalid adaptive expert-count bounds')
        if not isinstance(self.expert_selection_ap_tolerance,numbers.Real) or isinstance(self.expert_selection_ap_tolerance,bool) or not np.isfinite(self.expert_selection_ap_tolerance) or not 0<=self.expert_selection_ap_tolerance<=1:
            raise ValueError('Invalid expert-selection AP tolerance')
        if not isinstance(self.adaptive_params,dict):raise ValueError('adaptive_params must be a mapping')

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "MoEConfig":
        if not isinstance(values, dict):
            raise ValueError("MoE configuration must be a JSON object")
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unknown MoE configuration keys: {unknown}")
        if "target" not in values:
            raise ValueError("MoE configuration requires target")
        return cls(**values)


def _positive_probability(model: Any, frame: Any) -> np.ndarray:
    """Use the fitted class order, never assume the positive column is index 1."""
    classes = np.asarray(model.classes_)
    matches = np.flatnonzero(classes == 1)
    if len(matches) != 1:
        raise ValueError("Fitted classifier does not contain normalized attack class 1")
    return model.predict_proba(frame)[:, int(matches[0])]


def _onehot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:  # scikit-learn before 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class GenericMoE:
    """Rank any configured binary-classification table's original columns.

    Supplying semantic expert groups is recommended for network traffic. If no
    groups are supplied, experts are generated from numeric/frequency versus
    categorical types. This fallback does not infer business/network meaning.
    Original rows are kept only in the live object for permutation ranking;
    saved checkpoints omit them and support prediction but not re-ranking.
    """

    def __init__(self, config: MoEConfig | dict[str, Any]):
        self.config = MoEConfig.from_dict(config) if isinstance(config, dict) else config
        if not isinstance(self.config, MoEConfig):
            raise TypeError("config must be MoEConfig or a configuration dictionary")
        self.config.__post_init__()

    def _check_fitted(self) -> None:
        if not hasattr(self, "gate_"):
            raise NotFittedError("Call fit(data) before using GenericMoE")

    def _validate_data(self, data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if data.empty:
            raise ValueError("Input dataset is empty")
        if data.columns.has_duplicates:
            raise ValueError("Input dataset contains duplicate column names")
        if any(not isinstance(c, str) or not c.strip() for c in data.columns):
            raise ValueError("All input column names must be nonempty strings")
        cfg = self.config
        if cfg.target not in data:
            raise ValueError(f"Missing target column: {cfg.target}")
        unknown_exclusions = sorted(set(cfg.exclude_columns) - set(data.columns))
        if unknown_exclusions:
            raise ValueError(f"Unknown excluded columns: {unknown_exclusions}")
        if data[cfg.target].isna().any():
            raise ValueError("Target column contains missing values")
        unique_labels = pd.unique(data[cfg.target])
        if len(unique_labels) != 2:
            raise ValueError("Exactly two target classes are required for attack/normal ranking")
        if not any(label == cfg.positive_label for label in unique_labels):
            raise ValueError(f"positive_label {cfg.positive_label!r} is absent from the target")
        self.original_labels_ = list(unique_labels)
        y = data[cfg.target].eq(cfg.positive_label).to_numpy(dtype=np.int8)
        forbidden = {cfg.target, *cfg.exclude_columns}
        chosen = cfg.feature_columns
        if chosen is None:
            chosen = [c for c in data.columns if c not in forbidden]
        missing = sorted(set(chosen) - set(data.columns))
        leaked = sorted(set(chosen) & forbidden)
        if missing:
            raise ValueError(f"Missing configured features: {missing}")
        if leaked:
            raise ValueError(f"Target or excluded columns cannot be features: {leaked}")
        if not chosen:
            raise ValueError("No input features remain after exclusions")
        # Keep original data order, just like the supplied notebook.
        self.features_ = [c for c in data.columns if c in set(chosen)]
        overrides = set(cfg.frequency_columns + cfg.categorical_columns + cfg.numeric_columns)
        if overrides - set(self.features_):
            raise ValueError(f"Type overrides reference unselected columns: {sorted(overrides - set(self.features_))}")
        X = data.loc[:, self.features_].copy()
        forced_numeric = set(cfg.numeric_columns)
        forced_frequency = set(cfg.frequency_columns)
        forced_categorical = set(cfg.categorical_columns)
        inferred_categorical = {
            c for c in self.features_
            if c not in forced_numeric | forced_frequency
            and not pd.api.types.is_numeric_dtype(X[c])
        }
        self.frequency_columns_ = [c for c in self.features_ if c in forced_frequency]
        self.categorical_columns_ = [c for c in self.features_ if c in forced_categorical | inferred_categorical]
        self.numeric_columns_ = [c for c in self.features_ if c not in set(self.frequency_columns_ + self.categorical_columns_)]
        if cfg.feature_groups is None:
            groups = {
                "수치_빈도": [c for c in self.features_ if c not in self.categorical_columns_],
                "범주": list(self.categorical_columns_),
            }
        else:
            groups = {name: list(columns) for name, columns in cfg.feature_groups.items()}
        groups = {name: cols for name, cols in groups.items() if cols}
        flat = [c for cols in groups.values() for c in cols]
        duplicates = sorted({c for c in flat if flat.count(c) > 1})
        unknown = sorted(set(flat) - set(self.features_))
        uncovered = sorted(set(self.features_) - set(flat))
        if duplicates or unknown or uncovered:
            raise ValueError(
                "Expert groups must cover every selected original feature exactly once; "
                f"duplicates={duplicates}, unknown={unknown}, uncovered={uncovered}"
            )
        self.feature_groups_ = groups
        self.group_names_ = list(groups)
        return X, y

    def _split(self, X: pd.DataFrame, y: np.ndarray) -> dict[str, np.ndarray]:
        row_groups = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)
        # A hash collision can only co-locate unrelated rows, not leak duplicates.
        if len(np.unique(row_groups)) < 10:
            raise ValueError("At least 10 distinct input-row groups are needed for four disjoint splits")
        seed = self.config.random_state
        dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(X, y, row_groups))
        tr, temp = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed + 1).split(X.iloc[dev], y[dev], row_groups[dev]))
        train = dev[tr]
        temp = dev[temp]
        ga, ra = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed + 2).split(X.iloc[temp], y[temp], row_groups[temp]))
        splits = {"train": train, "gate": temp[ga], "rank": temp[ra], "test": test}
        for name in ("train", "gate", "rank"):
            if len(np.unique(y[splits[name]])) != 2:
                raise ValueError(
                    f"The {name} split contains only one class. Use more class-balanced data "
                    "or a separately chosen development split; do not select a seed from test performance."
                )
        self.row_groups_ = row_groups
        return splits

    def encode_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted training-only encodings to arbitrary input rows."""
        if not hasattr(self, "frequency_maps_"):
            raise NotFittedError("Encodings have not been fitted")
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError("Prediction input must be a DataFrame with unique column names")
        missing = sorted(set(self.features_) - set(frame.columns))
        if missing:
            raise ValueError(f"Prediction data is missing features: {missing}")
        encoded = frame.loc[:, self.features_].copy()
        for c in self.frequency_columns_:
            strings = encoded[c].astype("string").fillna("__MISSING__")
            encoded[c] = strings.map(self.frequency_maps_[c]).fillna(0).astype("float32")
        for c in self.categorical_columns_:
            encoded[c] = encoded[c].astype("string").fillna("__MISSING__").astype(str)
        for c in self.numeric_columns_:
            values = encoded[c]
            if not pd.api.types.is_numeric_dtype(values):
                values = values.astype("string").str.replace(r"\s*ms$", "", regex=True, case=False)
            encoded[c] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float64")
        return encoded

    def _expert_probabilities(self, encoded: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            _positive_probability(self.experts_[group], encoded[self.feature_groups_[group]])
            for group in self.group_names_
        ])

    def fit(self, data: pd.DataFrame) -> "GenericMoE":
        if self.config.architecture!='grouped_legacy':
            raise ValueError('Use create_moe(config) for adaptive MoE')
        # Re-fitting an object replaces all learned state, including previous rankings.
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        X, y = self._validate_data(data)
        if self.config.split_strategy=='source_host':
            if __package__:
                from .host_splits import source_host_splits
            else:
                from host_splits import source_host_splits
            self.split_indices_,host_metadata=source_host_splits(data,y,self.config.host_column,self.config.random_state,self.config.host_fold)
        else:
            self.split_indices_ = self._split(X, y)
            host_metadata=None
        train = self.split_indices_["train"]
        self.frequency_maps_ = {
            c: X.iloc[train][c].astype("string").fillna("__MISSING__").value_counts(normalize=True).to_dict()
            for c in self.frequency_columns_
        }
        encoded = self.encode_frame(X)
        expert_params = {
            "max_depth": 20, "min_samples_leaf": 2, "class_weight": "balanced",
            "random_state": self.config.random_state,
            **self.config.expert_params,
        }
        gate_params = {
            "max_iter": 100, "max_leaf_nodes": 15, "learning_rate": .05,
            "l2_regularization": 1.0, "random_state": self.config.random_state,
            **self.config.gate_params,
        }
        self.experts_ = {}
        for group, cols in self.feature_groups_.items():
            cats = [c for c in cols if c in self.categorical_columns_]
            nums = [c for c in cols if c not in self.categorical_columns_]
            transformers = []
            if cats:
                transformers.append(("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", _onehot()),
                ]), cats))
            if nums:
                transformers.append(("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ]), nums))
            expert = Pipeline([
                ("preprocess", ColumnTransformer(transformers=transformers, remainder="drop")),
                ("model", DecisionTreeClassifier(**expert_params)),
            ])
            expert.fit(encoded.iloc[train][cols], y[train])
            self.experts_[group] = expert
        gate_idx = self.split_indices_["gate"]
        self.gate_ = HistGradientBoostingClassifier(**gate_params)
        self.gate_.fit(
            self._expert_probabilities(encoded.iloc[gate_idx]), y[gate_idx],
            sample_weight=compute_sample_weight(class_weight="balanced", y=y[gate_idx]),
        )
        rank_idx = self.split_indices_["rank"]
        self.baseline_ap_ = float(average_precision_score(
            y[rank_idx], _positive_probability(self.gate_, self._expert_probabilities(encoded.iloc[rank_idx]))
        ))
        self.X_raw_ = X
        self.y_ = y
        self.metadata_ = {
            "architecture": "grouped DecisionTree experts + HistGradientBoosting meta-classifier (stacking-style)",
            "config": _jsonable(asdict(self.config)),
            "n_rows": len(X), "n_features": len(self.features_),
            "data_fingerprint": dataset_fingerprint(X, y),
            "features": list(self.features_), "feature_groups": self.feature_groups_,
            "effective_types": {"frequency": self.frequency_columns_, "categorical": self.categorical_columns_, "numeric": self.numeric_columns_},
            "original_labels": _jsonable(self.original_labels_),
            "normalized_classes": {"0": "normal/non-positive", "1": "attack/positive"},
            "split_counts": {k: len(v) for k, v in self.split_indices_.items()},
            "split_seeds": [self.config.random_state + i for i in range(3)],
            "split_strategy": "full-original-input-row hash groups; 60/10/10/20 of groups, approximate row fractions",
            "baseline_rank_ap": self.baseline_ap_, "test_evaluated": False,
            "sklearn_version": sklearn.__version__,
            "expert_parameters": _jsonable(expert_params), "gate_parameters": _jsonable(gate_params),
            "ranking_columns": RANKING_COLUMNS,
        }
        if host_metadata is not None:
            self.metadata_['split_strategy']='source_host'
            self.metadata_['source_host_split']=host_metadata
            self.metadata_['host_fingerprint']=dataset_fingerprint(data[[self.config.host_column]],y)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        encoded = self.encode_frame(frame)
        p = _positive_probability(self.gate_, self._expert_probabilities(encoded))
        return np.column_stack([1 - p, p])

    def rank_features(self) -> pd.DataFrame:
        self._check_fitted()
        if not hasattr(self, "X_raw_") or not hasattr(self, "y_"):
            raise ValueError("This checkpoint contains no training rows; fit(data) again to re-rank")
        rank_idx = self.split_indices_["rank"]
        raw_rank = self.X_raw_.iloc[rank_idx]
        rank_y = self.y_[rank_idx]
        rank_input = self._expert_probabilities(self.encode_frame(raw_rank))
        baseline_ap = float(average_precision_score(rank_y, _positive_probability(self.gate_, rank_input)))
        rng = np.random.default_rng(self.config.random_state)
        group_by_feature = {c: g for g, cols in self.feature_groups_.items() for c in cols}
        rows = []
        deviations = {}
        for col in self.features_:
            group = group_by_feature[col]
            group_pos = self.group_names_.index(group)
            decreases = []
            for _ in range(self.config.n_repeats):
                changed = raw_rank.copy()
                changed[col] = rng.permutation(changed[col].to_numpy())
                encoded = self.encode_frame(changed)
                changed_input = rank_input.copy()
                changed_input[:, group_pos] = _positive_probability(
                    self.experts_[group], encoded[self.feature_groups_[group]]
                )
                ap = average_precision_score(rank_y, _positive_probability(self.gate_, changed_input))
                decreases.append(baseline_ap - float(ap))
            rows.append({"변수": col, "전문가 그룹": group, "AP 감소량": float(np.mean(decreases))})
            deviations[col] = float(np.std(decreases))
        ranking = pd.DataFrame(rows).sort_values("AP 감소량", ascending=False, kind="stable").reset_index(drop=True)
        ranking.insert(0, "순위", np.arange(1, len(ranking) + 1))
        self.ranking_ = ranking[RANKING_COLUMNS]
        self.baseline_ap_ = baseline_ap
        self.metadata_["baseline_rank_ap"] = baseline_ap
        self.metadata_["permutation_repeats"] = self.config.n_repeats
        self.metadata_["importance_std"] = deviations
        self.metadata_["tie_rule"] = "original input-column order"
        return self.ranking_.copy()

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        for name in ("X_raw_", "y_", "row_groups_"):
            state.pop(name, None)
        return state

    def save(self, output_dir: str | Path) -> None:
        """Save prediction state and positional split indices, never raw rows.

        Indices refer to exactly the row order passed to fit. Keep that data and
        its provenance separately. Only load joblib files from trusted sources.
        """
        self._check_fitted()
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")
        np.savez_compressed(path / "split_indices.npz", **self.split_indices_)
        (path / "metadata.json").write_text(
            json.dumps(_jsonable(self.metadata_), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )


def create_moe(config):
    """Explicit factory: legacy remains available without overwriting old models."""
    config=MoEConfig.from_dict(config) if isinstance(config,dict) else config
    if config.architecture=='adaptive':
        if __package__:
            from .adaptive_moe import AdaptiveMoE
        else:
            from adaptive_moe import AdaptiveMoE
        return AdaptiveMoE(config)
    return GenericMoE(config)
