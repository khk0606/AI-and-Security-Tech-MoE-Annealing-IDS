"""Budget-matched v2 search methods."""
import numpy as np


def choose_candidate(rows, limits):
    feasible = [r for r in rows if r['recall'] >= limits['recall_min'] and r['fpr'] <= limits['fpr_max']]
    if feasible:
        chosen = min(feasible, key=lambda r: (r['k'], r['route_fraction'], -r['recall'], r['fpr']))
    else:
        chosen = min(rows, key=lambda r: (-r['recall'], r['k'], r['route_fraction'], r['fpr']))
    return chosen, len(feasible)


def random_candidates(features, count, minimum, seed, evaluate):
    rng = np.random.default_rng(seed)
    pool = np.array(features)
    sizes = np.arange(minimum, len(features) - 1)
    if count - 1 > len(sizes):
        raise ValueError('The stratified random design requires at least one size per draw')
    rows = [evaluate(features[:-1])]
    for k in rng.permutation(sizes)[:count - 1]:
        keep = sorted(rng.choice(len(pool), size=int(k), replace=False))
        rows.append(evaluate(pool[keep].tolist()))
    return rows


def backward_candidates(features, count, minimum, evaluate):
    rows, incumbent = [], features
    while len(rows) < count and len(incumbent) > minimum:
        # Preserve MoE order. Probe removing either of the two lowest-ranked
        # remaining features, then keep the better-scoring reduced subset.
        scores = []
        for index in range(len(incumbent) - 1, len(incumbent) - 3, -1):
            if len(rows) == count:
                break
            result = evaluate(incumbent[:index] + incumbent[index + 1:])
            rows.append(result)
            scores.append(result)
        incumbent = max(scores, key=lambda r: (r['recall'], -r['route_fraction'], -r['fpr']))['features']
    if len(rows) != count:
        raise ValueError('Backward search did not fill the shared evaluation budget')
    return rows
