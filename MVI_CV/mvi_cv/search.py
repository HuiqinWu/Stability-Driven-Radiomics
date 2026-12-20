"""Nested RF search. Prepared arrays are reused only within the same split."""

from __future__ import annotations

from itertools import product
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .selection import SEED, N_FOLDS, splits, prepare_fold

KEYS = ("n_estimators", "min_samples_split", "max_features", "max_depth")


def grid():
    """Keep the original grid as an explicit alternative."""
    for n, s, m, d in product(range(1, 8), range(2, 8), range(1, 9), range(1, 8)):
        yield dict(zip(KEYS, (n, s, m / 10, d)))


def forest(params):
    return RandomForestClassifier(**params, random_state=SEED, n_jobs=1)


def score_candidate(params, prepared):
    """The list is local to ONE combination. No scores from earlier candidates."""
    fold_scores = []
    for part in prepared:
        rf = forest(params).fit(part.x_train, part.y_train)
        pred = rf.predict(part.x_valid)
        fold_scores.append(float(f1_score(part.y_valid, pred, zero_division=0)))
    if len(fold_scores) != N_FOLDS:
        raise ValueError("每组超参数必须在全部五个内折上评估")
    return {
        **params,
        **{f"inner_{i}_f1": s for i, s in enumerate(fold_scores)},
        "mean_f1": float(np.mean(fold_scores)),
    }


def rf_grid_f1(prepared, candidates=None):
    rows = [score_candidate(p, prepared) for p in (grid() if candidates is None else candidates)]
    return choose(rows)


def choose(rows):
    if not rows:
        raise ValueError("没有可用的候选参数")
    # A score of zero is valid, and ties are resolved in proposal order.
    best = max(rows, key=lambda r: r["mean_f1"])
    return {key: best[key] for key in KEYS}, rows


def rf_bayesian_f1(prepared, trials):
    from skopt import Optimizer
    from skopt.space import Integer

    if trials < 2:
        raise ValueError("贝叶斯搜索至少需要两次评估")
    # New reanalysis bounds. The original archive did not include the BO logs.
    opt = Optimizer(
        [Integer(50, 250), Integer(2, 8), Integer(1, 8), Integer(2, 7)],
        base_estimator="GP",
        n_initial_points=min(5, trials - 1),
        acq_func="EI",
        acq_optimizer="sampling",
        random_state=SEED,
    )
    rows = []
    for _ in range(trials):
        point = opt.ask()
        n, s, m, d = map(int, point)
        params = dict(zip(KEYS, (n, s, m / 10, d)))
        row = score_candidate(params, prepared)
        rows.append(row)
        opt.tell(point, -row["mean_f1"])
    return choose(rows)


def tune(data, outer_training_ids, search, trials):
    parts = []
    for i, (ids, held) in enumerate(splits(data.y.loc[outer_training_ids])):
        try:
            parts.append(prepare_fold(data, ids, held))
        except ValueError as err:
            raise ValueError(f"内折 {i}，{err}") from err
    if search == "bayes":
        best, results = rf_bayesian_f1(parts, trials)
    elif search == "grid":
        best, results = rf_grid_f1(parts)
    else:
        raise ValueError(f"未知调参方法 {search}")
    info = [
        dict(
            inner=i,
            **part.audit(),
            features=part.selection.names,
            valid_ids=part.valid_ids.tolist(),
        )
        for i, part in enumerate(parts)
    ]
    return best, results, info
