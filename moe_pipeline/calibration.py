"""Decision tree, HGB and selective routing used by the top-20 experiments."""
from statistics import mean

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from .cascade import classification_metrics

CALIBRATION_FPR = .0015
ROUTE_CAP = .15
SEED = 42
ROLES = ("gate", "rank")
HGB = {
    "max_iter": 70, "learning_rate": .15, "max_leaf_nodes": 24, "max_depth": 7,
    "min_samples_leaf": 24, "l2_regularization": 1., "early_stopping": False,
    "class_weight": "balanced", "random_state": SEED,
}


def limit_threshold(negative_scores, quota):
    """Lowest score threshold respecting the integer quota, keeping ties intact."""
    if len(negative_scores) <= quota:
        return 0.0
    position = len(negative_scores) - quota - 1
    boundary = np.partition(negative_scores, position)[position]
    return float(np.nextafter(boundary, np.inf))


def thresholds_by_split(labels, predictions, max_fpr, already_predicted=None, routed=None):
    """Calibrate one threshold using the total false-positive allowance per split."""
    thresholds = []
    for i, (y, scores) in enumerate(zip(labels, predictions, strict=True)):
        normals = y == 0
        quota = int(np.floor(max_fpr * normals.sum()))
        if already_predicted is not None:
            quota -= np.count_nonzero(already_predicted[i] & normals)
            if quota < 0:
                return None
        active = normals if routed is None else normals & routed[i]
        thresholds.append(limit_threshold(scores[active], quota))
    return max(thresholds)


def dev_metrics(labels, decisions, roles=ROLES):
    by_split = [classification_metrics(y, pred) for y, pred in zip(labels, decisions, strict=True)]
    return {
        "recall": min(row["recall"] for row in by_split),
        "fpr": max(row["fpr"] for row in by_split),
        "mean_recall": mean(row["recall"] for row in by_split),
        "by_split": dict(zip(roles, by_split, strict=True)),
    }


def fast_tree(ev, indices, features):
    model = DecisionTreeClassifier(
        max_depth=20, min_samples_leaf=2, class_weight="balanced", random_state=SEED,
    )
    return ev._fit_detector(features, indices["train"], model)


def compact_hgb(ev, indices, features):
    categories = set(features) & set(ev.categorical_columns_)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=64)
    model = HistGradientBoostingClassifier(
        **HGB, categorical_features=list(range(len(categories))) or None,
    )
    return ev._fit_detector(features, indices["train"], model, categorical_encoder=encoder)


def routing_cutoffs(labels, basic_scores, baseline_cutoff):
    joint_labels = np.concatenate(labels)
    joint_scores = np.concatenate(basic_scores)
    quantiles = [0, .025, .05, .10, .20, .45, .65, .80, .90, .94, .95, .96,
                 .97, .975, .98, .985, .99, .995, .999, 1]
    attack_quantiles = [0, .01, .03, .05, .10, .20, .35, .50, .70, .90, .99, 1]
    return np.unique(np.r_[
        np.quantile(joint_scores, quantiles, method="inverted_cdf"),
        np.quantile(joint_scores[joint_labels == 1], attack_quantiles, method="inverted_cdf"),
        baseline_cutoff, 0.0, np.nextafter(1., np.inf),
    ])


def choose_route(labels, basic_scores, detail_scores, baseline, *, roles=ROLES, fpr_limit=CALIBRATION_FPR):
    cuts = routing_cutoffs(labels, basic_scores, baseline["threshold"])
    n_attacks = [int(np.count_nonzero(y == 1)) for y in labels]
    best = None
    best_key = None
    evaluated = 0
    for high in cuts:
        confident = [s >= high for s in basic_scores]
        if any((p & (y == 0)).sum() / (y == 0).sum() > fpr_limit
               for p, y in zip(confident, labels, strict=True)):
            continue
        for low in cuts[cuts < high][::-1]:
            masks = [(s >= low) & ~p for s, p in zip(basic_scores, confident, strict=True)]
            fractions = [float(mask.mean()) for mask in masks]
            if max(fractions) > ROUTE_CAP:
                break
            if max(fractions) == 0:
                continue
            upper = min(int(np.count_nonzero((p | mask) & (y == 1))) / n for
                        p, mask, y, n in zip(confident, masks, labels, n_attacks, strict=True))
            if best_key is not None and upper < best_key[0]:
                continue
            threshold = thresholds_by_split(labels, detail_scores, fpr_limit, confident, masks)
            pred = [p | (mask & (s >= threshold))
                    for p, mask, s in zip(confident, masks, detail_scores, strict=True)]
            summary = dev_metrics(labels, pred, roles)
            evaluated += 1
            key = (summary["recall"], summary["mean_recall"], -max(fractions), -summary["fpr"])
            if best_key is None or key > best_key:
                best_key = key
                best = {"low": float(low), "high": float(high), "detail_threshold": threshold,
                        "route_fraction": dict(zip(roles, fractions, strict=True)),
                        **summary}
    return best, evaluated
