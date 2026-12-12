"""Run the variable-size MoE and annealing experiments without archived models."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from moe_pipeline.adaptive_moe import AdaptiveMoE
from moe_pipeline.annealing import AnnealingConfig, AnnealingSelector
from moe_pipeline.calibration import (
    CALIBRATION_FPR, choose_route, compact_hgb, fast_tree, thresholds_by_split,
)
from moe_pipeline.cascade import classification_metrics
from moe_pipeline.evaluation import MoEConfig, SubsetEvaluator
from moe_pipeline.search_baselines import backward_candidates, choose_candidate, random_candidates
from moe_pipeline.selective_detector import SelectiveDetector

CONFIG = Path(__file__).resolve().parent / "moe_pipeline/configs"
BUDGET = 16
SEED = 42
LR = dict(loss="log_loss", penalty="l2", alpha=.0001, class_weight="balanced",
          average=True, max_iter=25, tol=None, learning_rate="constant", eta0=.005,
          random_state=SEED)
RF = dict(n_estimators=32, max_depth=14, min_samples_leaf=8, n_jobs=1,
          max_samples=.5, class_weight="balanced_subsample", random_state=SEED)


def bounded_scaled_features(matrix):
    if sparse.issparse(matrix):
        bounded = matrix.copy()
        bounded.data = np.clip(bounded.data, -8., 8.)
        return bounded
    return np.clip(matrix, -8., 8.)


def calibrate(model, frame, truth):
    scores = model.predict_proba(frame)[:, 1]
    model.threshold = thresholds_by_split([truth], [scores], CALIBRATION_FPR)
    return classification_metrics(truth, scores >= model.threshold)


def fit_cascade(evaluator, ranking, hgb, train, gate, *, version, destination, method="annealing", fold=3):
    frame, truth = evaluator.X_.iloc[gate], evaluator.y_[gate]
    detailed = [hgb.predict_proba(frame)[:, 1]]
    fitted = {}
    evaluated = {}

    def evaluate(names):
        key = frozenset(names)
        if key in evaluated:
            return evaluated[key]
        basic = fast_tree(evaluator, {"train": train}, names)
        scores = [basic.predict_proba(frame)[:, 1]]
        threshold = thresholds_by_split([truth], scores, CALIBRATION_FPR)
        route, _ = choose_route([truth], scores, detailed, {"threshold": threshold},
                                roles=("gate",), fpr_limit=CALIBRATION_FPR)
        direct = classification_metrics(truth, scores[0] >= threshold)
        # The v2 protocol retains the tree if deferral does not improve recall.
        if version == "v2" and (route is None or route["recall"] <= direct["recall"]):
            basic.threshold = threshold
            fitted[key] = basic
            metrics = dict(recall=direct["recall"], fpr=direct["fpr"], route_fraction=0.)
        elif route is None:
            metrics = {"recall": 0.0, "fpr": 0.0, "route_fraction": 0.0}
        else:
            metrics = {"recall": route["recall"], "fpr": route["fpr"],
                       "route_fraction": route["route_fraction"]["gate"]}
            fitted[key] = SelectiveDetector(
                basic, hgb, route["low"], route["high"], route["detail_threshold"],
            )
        print(f"Annealing candidate K={len(names)}: gate recall {metrics['recall']:.2%}, "
              f"route {metrics['route_fraction']:.2%}", flush=True)
        evaluated[key] = metrics
        return metrics

    if method != "annealing":
        pool = ranking.head(20)["변수"].tolist()

        def candidate(features):
            return dict(features=features, k=len(features), **evaluate(features))

        reference = candidate(pool)
        if method == "random":
            rows = random_candidates(pool, BUDGET - 1, 4, SEED + fold - 1, candidate)
        else:
            rows = backward_candidates(pool, BUDGET - 1, 4, candidate)
        limits = dict(recall_min=.95, fpr_max=CALIBRATION_FPR)
        winner, count = choose_candidate(rows, limits)
        (destination / "search.json").write_text(json.dumps([reference, *rows], indent=2))
        return fitted[frozenset(winner["features"])], {
            **winner, "method": method, "feasible": bool(count), "n_features": winner["k"],
        }

    valid = []
    starts = (19, 4) if version == "v3" else (19,)
    for initial in starts:
        search = AnnealingSelector(AnnealingConfig(
            initial_k=initial,
            min_features=4,
            max_features=19,
            max_evaluations=BUDGET, batch_size=4, max_fpr=CALIBRATION_FPR,
            max_recall_drop=1.0, min_recall=.95,
        )).fit(ranking.head(20), evaluate)
        search.save(destination / f"annealing_start_{initial}")
        valid.extend({**row, "initial_k": initial} for row in search.history
                     if row["within_feature_bounds"] and frozenset(row["features"]) in fitted)
    if not valid:
        raise ValueError("No examined subset produced a feasible two-stage routing policy")
    feasible = [row for row in valid if row["feasible"]]
    if feasible:
        selected = min(feasible, key=lambda row: (
            row["n_features"], row["metrics"]["route_fraction"],
            -row["metrics"]["recall"], row["metrics"]["fpr"],
        ))
    else:
        selected = max(valid, key=lambda row: (
            row["metrics"]["recall"], -row["n_features"],
            -row["metrics"]["route_fraction"], -row["metrics"]["fpr"],
        ))
    return fitted[frozenset(selected["features"])], selected


def score(models, frame, truth):
    results = {}
    for name, model in models.items():
        if isinstance(model, SelectiveDetector):
            pred, routed = model.predict_with_route(frame)
            route = float(routed.mean())
        else:
            pred, route = model.predict(frame), None
        results[name] = {**classification_metrics(truth, pred), "route_fraction": route}
    return results


def rank_source_features(data, config, splits=None):
    moe = AdaptiveMoE(config).fit(data)
    if splits is not None:
        assert all(np.array_equal(moe.split_indices_[key], splits[key]) for key in splits)
    return moe.rank_features()


def read_frame(path, columns, sample_rate):
    """Project the 34 inputs, retaining source hosts for partitioning."""
    src, dst = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
    fields = columns + [src, "Label"]
    if sample_rate is None:
        return pd.read_csv(path, usecols=fields, encoding="utf-8-sig")[fields]
    start, end = "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"
    extra = [dst, start, end]
    types = json.loads((CONFIG / "netflow_dtypes.json").read_text())
    rng = np.random.default_rng(SEED)
    chunks = []
    with ZipFile(path) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".csv")
                   and Path(m).name.lower() != "netflow_v3_features.csv"
                   and not m.startswith("__MACOSX/")]
        if len(members) != 1:
            raise ValueError("Provide one NetFlow CSV per v3 archive")
        with z.open(members[0]) as file:
            for part in pd.read_csv(file, usecols=fields + extra, dtype=types, chunksize=400_000):
                sampled = rng.random(len(part)) < sample_rate
                first = pd.to_numeric(part[start], errors="coerce")
                last = pd.to_numeric(part[end], errors="coerce")
                valid = (first >= 946684800000) & (last >= first) & (last < 2208988800000)
                valid &= part[src].notna() & part[dst].notna()
                rows = part.loc[valid & sampled, fields]
                matrix = rows[columns].to_numpy(dtype=float)
                overflow = np.isfinite(matrix) & (np.abs(matrix) > np.finfo(np.float32).max)
                chunks.append(rows.loc[~overflow.any(axis=1)])
    return pd.concat(chunks, ignore_index=True)


def load_source(args):
    spec = json.loads((CONFIG / "nf_unsw_adaptive34.json").read_text())
    spec.update(host_fold=args.fold - 1, exclude_columns=["IPV4_SRC_ADDR"])
    frame = read_frame(args.source, spec["feature_columns"], .35 if args.version == "v3" else None)
    return frame, MoEConfig.from_dict(spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v2", "v3"], required=True)
    parser.add_argument("--source", type=Path, required=True, help="NF-UNSW v2 CSV or v3 ZIP")
    parser.add_argument("--fold", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--external", type=Path, action="append", default=[], help="Optional external v3 ZIP")
    parser.add_argument("--method", choices=["annealing", "random", "backward"], default="annealing")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    if args.version == "v3" and args.method != "annealing":
        parser.error("Search baselines use the v2 protocol")
    if args.external and args.version != "v3":
        parser.error("--external is for v3 ZIPs only")
    args.out.mkdir(parents=True, exist_ok=False)
    frame, config = load_source(args)
    evaluator = SubsetEvaluator(frame, config)
    columns = list(evaluator.features_)
    splits = evaluator.split_indices_
    print("Split counts", evaluator.metadata_["split_counts"], flush=True)
    ranking = rank_source_features(frame, config, splits)
    ranking.to_csv(args.out / "moe_ranking.csv", index=False)
    del frame
    train = np.sort(np.r_[splits["train"], splits["rank"]])
    gate, test = splits["gate"], splits["test"]
    hgb = compact_hgb(evaluator, {"train": train}, columns)
    models = {
        "DT": fast_tree(evaluator, {"train": train}, columns),
        "RF": evaluator._fit_detector(columns, train, RandomForestClassifier(**{**RF, "n_jobs": 2})),
        "LR": evaluator._fit_detector(columns, train, make_pipeline(
            StandardScaler(with_mean=False), FunctionTransformer(bounded_scaled_features, accept_sparse=True),
            SGDClassifier(**LR),
        )),
        "HGB": hgb,
    }
    for model in models.values():
        calibrate(model, evaluator.X_.iloc[gate], evaluator.y_[gate])
    label = "Proposed two-stage" if args.method == "annealing" else args.method
    models[label], chosen = fit_cascade(
        evaluator, ranking, hgb, train, gate, version=args.version, destination=args.out,
        method=args.method, fold=args.fold)
    print("Selected subset", chosen["features"], "Feasible", chosen["feasible"], flush=True)
    (args.out / "selected.json").write_text(json.dumps(chosen, indent=2))
    joblib.dump(models[label], args.out / "detector.joblib", compress=3)
    rows = []

    def report(dataset, data, truth):
        for name, m in score(models, data, truth).items():
            rate = m["route_fraction"] or 0.
            k = chosen["n_features"] if name == label else len(columns)
            rows.append(dict(dataset=dataset, model=name, flows=len(truth),
                             detection_rate=m["recall"], miss_rate=1 - m["recall"],
                             false_positive_rate=m["fpr"], route_fraction=rate,
                             mean_features=k + (len(columns) - k) * rate))
        pd.DataFrame(rows).to_csv(args.out / "comparison.csv", index=False)
        print(dataset, rows[-1], flush=True)

    report("NF-UNSW-NB15-" + args.version, evaluator.X_.iloc[test], evaluator.y_[test])
    del evaluator
    for path in args.external:
        external = read_frame(path, columns, .015)
        report(path.stem, external[columns], external["Label"].to_numpy())


if __name__ == "__main__":
    main()
