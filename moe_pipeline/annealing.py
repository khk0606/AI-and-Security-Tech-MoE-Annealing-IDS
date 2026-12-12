"""Budgeted feature-subset search with annealed Gaussian proposals.

The search borrows cost-weighted proposal updates and decreasing proposal noise
from sampling-based annealing. It is not DIAL-MPC itself, a trained diffusion
model, or a proof of global optimality. The best evaluated mask is archived;
MoE rank is only an initialization, never a permanent feature exclusion.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import numbers
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable

import numpy as np
import pandas as pd

if __package__:
    from .ranking_io import load_feature_ranking, validate_ranking
else:
    from ranking_io import load_feature_ranking, validate_ranking


@dataclass
class AnnealingConfig:
    initial_k: int
    max_evaluations: int = 100
    batch_size: int = 16
    sigma_start: float = 1.0
    sigma_end: float = .2
    center_strength: float = .5
    learning_rate: float = .5
    best_anchor: float = .5
    temperature: float = 1.0
    probability_floor: float = .02
    max_proposals_multiplier: int = 20
    min_features: int = 1
    max_features: int | None = None
    random_state: int = 42
    max_recall_drop: float = .005
    max_fpr: float = .002
    min_recall: float | None = None

    def __post_init__(self):
        for key in ("initial_k", "max_evaluations", "batch_size", "max_proposals_multiplier", "min_features"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.max_features is not None and (
            isinstance(self.max_features, bool)
            or not isinstance(self.max_features, numbers.Integral)
            or self.max_features < self.min_features
        ):
            raise ValueError("max_features must be null or an integer >= min_features")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, numbers.Integral) or not 0 <= self.random_state <= 2**32 - 1:
            raise ValueError("random_state must be an integer between 0 and 2**32-1")
        positive = ("sigma_start", "sigma_end", "center_strength", "temperature")
        for key in positive:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        if self.sigma_end > self.sigma_start:
            raise ValueError("sigma_end must not exceed sigma_start")
        for key in ("learning_rate", "best_anchor", "max_recall_drop", "max_fpr"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be a finite number in [0, 1]")
        if self.learning_rate == 0:
            raise ValueError("learning_rate must be greater than zero")
        value = self.probability_floor
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value) or not 0 < value < .5:
            raise ValueError("probability_floor must be between 0 and 0.5")
        if self.min_recall is not None and (
            isinstance(self.min_recall, bool) or not isinstance(self.min_recall, numbers.Real)
            or not np.isfinite(self.min_recall) or not 0 <= self.min_recall <= 1
        ):
            raise ValueError("min_recall must be null or a finite number in [0, 1]")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AnnealingConfig":
        if not isinstance(value, dict):
            raise ValueError("Annealing configuration must be a JSON object")
        unknown = sorted(set(value) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown annealing configuration keys: {unknown}")
        if "initial_k" not in value:
            raise ValueError("initial_k must be explicitly configured; 15 is not a default")
        return cls(**value)


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _metrics(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Evaluator must return a metrics dictionary")
    if not {"recall", "fpr"} <= set(value):
        raise ValueError("Evaluator metrics must include recall and fpr, not AP alone")
    result = _plain(value)
    for key in ("recall", "fpr", "precision", "f1", "ap"):
        if key not in result:
            continue
        v = result[key]
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"Evaluator metric {key} must be a finite proportion in [0, 1]")
        result[key] = float(v)
    if "threshold" in result and result["threshold"] is not None:
        v = result["threshold"]
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
            raise ValueError("Evaluator threshold must be null or a finite number")
        result["threshold"] = float(v)
    if result.get("node_count") is not None:
        v = result["node_count"]
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) or v < 0 or int(v) != v:
            raise ValueError("Evaluator node_count must be null or a nonnegative integer")
        result["node_count"] = int(v)
    # Extras may carry diagnostics, but must still be valid JSON (no NaN/Inf).
    try:
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Evaluator returned non-JSON or nonfinite diagnostic values") from exc
    return result


@dataclass
class AnnealingResult:
    status: str
    selected_features: list[str] | None
    selected_metrics: dict | None
    baseline_metrics: dict
    required_recall: float
    history: list[dict]
    summary: dict
    config: dict

    def to_dict(self) -> dict:
        return _plain(asdict(self))

    def save(self, output_dir: str | Path) -> None:
        """Persist evaluated results; an empty selection file means no feasible mask."""
        payload = self.to_dict()
        # Validate before writing partial files.
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        path = Path(output_dir)
        own_files = ("annealing_result.json", "selected_features.csv", "search_history.csv", "selected_model.joblib")
        if any((path / name).exists() for name in own_files):
            raise FileExistsError("Existing annealing artifacts found; choose a fresh output directory")
        path.mkdir(parents=True, exist_ok=True)
        (path / "annealing_result.json").write_text(serialized, encoding="utf-8")
        rank_by_feature = {name: i + 1 for i, name in enumerate(self.summary["ranked_features"])}
        selected = pd.DataFrame([
            {"변수": name, "MoE 순위": rank_by_feature[name]}
            for name in (self.selected_features or [])
        ], columns=["변수", "MoE 순위"])
        selected.to_csv(path / "selected_features.csv", index=False, encoding="utf-8-sig")
        rows = []
        for item in self.history:
            flat = {k: v for k, v in item.items() if k != "metrics"}
            flat["features"] = json.dumps(item["features"], ensure_ascii=False)
            flat.update(item["metrics"])
            rows.append(flat)
        pd.DataFrame(rows).to_csv(path / "search_history.csv", index=False, encoding="utf-8-sig")


class AnnealingSelector:
    """Search actual feature identities and counts using a bounded evaluation budget.

    The callback must train/evaluate without using its final test partition.
    This selector never reads a test score. Cached duplicate masks reuse the
    same callback result. A duplicate-heavy batch may trigger an explicit
    add/drop/swap rescue around the best archived candidate; this engineering
    heuristic is not included in the Gaussian weighted update.
    """

    def __init__(self, config: AnnealingConfig | dict):
        self.config = AnnealingConfig.from_dict(config) if isinstance(config, dict) else config
        if not isinstance(self.config, AnnealingConfig):
            raise TypeError("config must be AnnealingConfig or a configuration dictionary")
        self.config.__post_init__()

    def fit(self, ranking: pd.DataFrame | str | Path,
            evaluator: Callable[[list[str]], dict]) -> AnnealingResult:
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        ranking = load_feature_ranking(ranking) if isinstance(ranking, (str, Path)) else validate_ranking(ranking)
        names = ranking["변수"].tolist()
        d, cfg = len(names), self.config
        high = d if cfg.max_features is None else cfg.max_features
        if not cfg.min_features <= cfg.initial_k <= high <= d:
            raise ValueError(f"Expected 1 <= min_features <= initial_k <= max_features <= {d}")
        rng = np.random.default_rng(cfg.random_state)
        cache: dict[tuple[int, ...], dict] = {}
        history: list[dict] = []
        required_recall: float | None = None
        proposals = cache_hits = invalid = rescue_proposals = 0
        max_proposals = cfg.max_evaluations * cfg.max_proposals_multiplier
        finite_space = sum(math.comb(d, k) for k in range(cfg.min_features, high + 1)) if d <= 24 else None
        initial_mask = np.arange(d) < cfg.initial_k
        mu = np.where(initial_mask, cfg.center_strength, -cfg.center_strength).astype(float)
        c = -NormalDist().inv_cdf(cfg.probability_floor)
        gaussian_round = 0

        def sigma() -> float:
            progress = len(history) / cfg.max_evaluations
            return float(math.exp(math.log(cfg.sigma_start) + progress * (math.log(cfg.sigma_end) - math.log(cfg.sigma_start))))

        def valid_mask(mask) -> bool:
            return cfg.min_features <= int(np.sum(mask)) <= high

        def key(mask) -> tuple[int, ...]:
            return tuple(int(i) for i in np.flatnonzero(mask))

        def violation(m: dict) -> float:
            return (max(0., required_recall - m["recall"]) / max(cfg.max_recall_drop, 1e-6)
                    + max(0., m["fpr"] - cfg.max_fpr) / max(cfg.max_fpr, 1e-6))

        def order(item: dict):
            metrics = item["metrics"]
            nodes = metrics.get("node_count")
            if item["feasible"]:
                return (0, item["n_features"], nodes if nodes is not None else math.inf,
                        -metrics["recall"], metrics["fpr"], tuple(item["feature_indices"]))
            return (1, item["violation"], item["n_features"],
                    -metrics["recall"], metrics["fpr"], tuple(item["feature_indices"]))

        def best_in_bounds() -> dict | None:
            eligible = [item for item in history if item["within_feature_bounds"]]
            return min(eligible, key=order) if eligible else None

        def evaluate(mask: np.ndarray, reason: str, sample_sigma: float) -> dict | None:
            nonlocal proposals, cache_hits, invalid, required_recall
            if proposals >= max_proposals:
                return None
            proposals += 1
            mask_key = key(mask)
            if reason != "full_baseline" and not valid_mask(mask):
                invalid += 1
                return None
            if mask_key in cache:
                cache_hits += 1
                return cache[mask_key]
            if len(history) >= cfg.max_evaluations:
                return None
            chosen = [names[i] for i in mask_key]
            values = _metrics(evaluator(chosen))
            if required_recall is None:
                required_recall = max(0., values["recall"] - cfg.max_recall_drop,
                                      cfg.min_recall if cfg.min_recall is not None else 0.)
            v = float(violation(values))
            in_bounds = valid_mask(mask)
            performance_feasible = values["recall"] >= required_recall and values["fpr"] <= cfg.max_fpr
            feasible = bool(in_bounds and performance_feasible)
            cost = len(chosen) / d if feasible else 1. + v + (0. if in_bounds else 1.)
            previous = best_in_bounds()
            item = {
                "evaluation": len(history) + 1, "features": chosen,
                "feature_indices": list(mask_key), "n_features": len(chosen),
                "cost": float(cost), "violation": v, "feasible": feasible,
                "performance_feasible": bool(performance_feasible),
                "within_feature_bounds": bool(in_bounds),
                "sigma": float(sample_sigma), "budget_progress": (len(history) + 1) / cfg.max_evaluations,
                "reason": reason, "round": gaussian_round,
                "metrics": values,
            }
            item["new_best"] = bool(in_bounds and (previous is None or order(item) < order(previous)))
            history.append(item)
            cache[mask_key] = item
            return item

        # Reference model is always counted, even if outside requested search bounds.
        full = evaluate(np.ones(d, dtype=bool), "full_baseline", cfg.sigma_start)
        baseline_metrics = full["metrics"].copy()
        if key(initial_mask) not in cache and len(history) < cfg.max_evaluations:
            evaluate(initial_mask, "initial_rank_prefix", sigma())

        def exhausted() -> bool:
            return finite_space is not None and sum(item["within_feature_bounds"] for item in history) >= finite_space

        def rescue_mask() -> np.ndarray:
            """Discrete neighborhood fallback, centered at the best evaluated mask."""
            incumbent = best_in_bounds()
            current = initial_mask.copy() if incumbent is None else np.isin(np.arange(d), incumbent["feature_indices"])
            chosen, outside = np.flatnonzero(current), np.flatnonzero(~current)
            width = max(1, int(math.ceil(d * .25 * sigma() / cfg.sigma_start)))
            lo, hi = max(cfg.min_features, len(chosen) - width), min(high, len(chosen) + width)
            target = int(rng.integers(lo, hi + 1))
            if target < len(chosen):
                current[rng.choice(chosen, len(chosen) - target, replace=False)] = False
            elif target > len(chosen):
                current[rng.choice(outside, target - len(chosen), replace=False)] = True
            elif len(chosen) and len(outside):
                swaps = min(width, len(chosen), len(outside))
                swaps = int(rng.integers(1, swaps + 1))
                current[rng.choice(chosen, swaps, replace=False)] = False
                current[rng.choice(outside, swaps, replace=False)] = True
            return current

        while len(history) < cfg.max_evaluations and proposals < max_proposals and not exhausted():
            gaussian_round += 1
            s = sigma()
            mu = np.clip(mu, -c * s, c * s)
            zs, records = [], []
            seen_before = len(history)
            attempts = 0
            # Fixed upper bound keeps duplicate-dominated batches from hanging.
            while len(zs) < cfg.batch_size and attempts < 2 * cfg.batch_size:
                if proposals >= max_proposals or len(history) >= cfg.max_evaluations or exhausted():
                    break
                z = mu + s * rng.normal(size=d)
                if cfg.min_features == high:
                    # In a fixed-K experiment, project continuous samples onto
                    # the highest K coordinates instead of discarding wrong sizes.
                    mask = np.zeros(d, dtype=bool)
                    mask[np.argsort(-z, kind="stable")[:high]] = True
                else:
                    mask = z > 0
                record = evaluate(mask, "gaussian", s)
                attempts += 1
                if record is not None:
                    # Preserve individual samples even if they decode to a cached mask.
                    zs.append(z)
                    records.append(record)
            if zs:
                costs = np.asarray([item["cost"] for item in records])
                spread = float(np.std(costs))
                if spread < 1e-12:
                    weights = np.full(len(costs), 1. / len(costs))
                else:
                    logits = -(costs - costs.min()) / max(cfg.temperature * spread, 1e-12)
                    weights = np.exp(logits - logits.max())
                    weights /= weights.sum()
                weighted = np.average(np.asarray(zs), axis=0, weights=weights)
                mu = (1 - cfg.learning_rate) * mu + cfg.learning_rate * weighted
            if len(history) == seen_before and proposals < max_proposals and len(history) < cfg.max_evaluations and not exhausted():
                rescue_proposals += 1
                evaluate(rescue_mask(), "discrete_rescue", s)
            incumbent = best_in_bounds()
            if incumbent is not None and cfg.best_anchor:
                mask = np.isin(np.arange(d), incumbent["feature_indices"])
                anchor = np.where(mask, cfg.center_strength, -cfg.center_strength)
                mu = (1 - cfg.best_anchor) * mu + cfg.best_anchor * anchor
            new_sigma = sigma()
            mu = np.clip(mu, -c * new_sigma, c * new_sigma)

        feasible = [item for item in history if item["feasible"]]
        best = min(feasible, key=order) if feasible else None
        if best is None:
            status = "no_feasible_subset"
        elif best["n_features"] == d:
            status = "full_features_only"
        else:
            status = "feasible_subset_found"
        stop_reason = "evaluation_budget" if len(history) >= cfg.max_evaluations else (
            "search_space_exhausted" if exhausted() else "proposal_limit")
        warnings = []
        if baseline_metrics["recall"] == 0:
            warnings.append("Full-feature recall is zero; a relative recall constraint alone is uninformative. Configure min_recall or revise development conditions.")
        if baseline_metrics["fpr"] > cfg.max_fpr:
            warnings.append("Full-feature reference violates the FPR constraint on selection validation.")
        result = AnnealingResult(
            status=status, selected_features=best["features"].copy() if best else None,
            selected_metrics=best["metrics"].copy() if best else None,
            baseline_metrics=baseline_metrics, required_recall=float(required_recall),
            history=history,
            summary={
                "algorithm": "annealed_gaussian_subset_search_with_best_archive_anchor",
                "ranked_features": names, "n_input_features": d,
                "initial_features": [names[i] for i in key(initial_mask)],
                "selected_k": best["n_features"] if best else None,
                "unique_evaluations": len(history), "actual_proposals": proposals,
                "cache_hits": cache_hits, "invalid_proposals": invalid,
                "discrete_rescue_proposals": rescue_proposals,
                "gaussian_rounds": gaussian_round, "stop_reason": stop_reason,
                "evaluation_budget": cfg.max_evaluations, "proposal_limit": max_proposals,
                "final_sigma": sigma(), "test_evaluated": False,
                "test_used_during_search": False,
                "warnings": warnings,
                "method_scope": "DIAL-inspired weighted sampling/noise schedule; best anchoring, finite-budget stopping and discrete rescue are added heuristics. No learned diffusion, MPC equivalence or global optimality guarantee.",
            },
            config=_plain(asdict(cfg)),
        )
        self.result_ = result
        return result


def run_annealing(ranking: pd.DataFrame | str | Path,
                  evaluator: Callable[[list[str]], dict],
                  config: AnnealingConfig | dict) -> AnnealingResult:
    return AnnealingSelector(config).fit(ranking, evaluator)
