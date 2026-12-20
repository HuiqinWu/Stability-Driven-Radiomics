"""All data-dependent screening is local to the supplied training patient IDs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from mrmr import mrmr_classif
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .data import Cohort

N_FOLDS = 5
SEED = 2024


def splits(y: pd.Series):
    """One row per patient. All branches share the clinical spreadsheet's ID order."""
    if not y.index.is_unique or y.nunique() != 2 or y.value_counts().min() < N_FOLDS:
        raise ValueError("五折划分需要唯一的患者 ID，每类至少 5 位患者")
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for t, v in splitter.split(np.zeros(len(y)), y.to_numpy()):
        yield y.index.take(t), y.index.take(v)


def icc21(z):
    """Balanced two-way random, absolute agreement, single measures.
    Axis order: patients, masks, features. Algebraically the ICC2 row of Pingouin.
    """
    n, k, _ = z.shape
    if n < 2 or k < 2:
        raise ValueError("ICC(2,1) 需要至少两个受试者和两种掩膜")
    grand = z.mean(axis=(0, 1))
    subjects = z.mean(axis=1)
    variants = z.mean(axis=0)
    ms_subject = k * ((subjects - grand) ** 2).sum(axis=0) / (n - 1)
    ms_variant = n * ((variants - grand) ** 2).sum(axis=0) / (k - 1)
    residual = z - subjects[:, None, :] - variants[None, :, :] + grand
    mse = (residual**2).sum(axis=(0, 1)) / ((n - 1) * (k - 1))
    den = ms_subject + (k - 1) * mse + (k / n) * (ms_variant - mse)
    return np.divide(ms_subject - mse, den, out=np.full_like(den, np.nan), where=den > 0)


def icc_filter(data: Cohort, train_ids):
    """Recompute the original per-VOI z-scoring and strict ICC > 0.90 inside this split."""
    if not data.masks:
        return list(data.x.columns), {}
    names = [c for c in data.x if "shape" not in c.lower()]
    shapes = [c for c in data.x if "shape" in c.lower()]
    matrices = [
        StandardScaler().fit_transform(table.loc[train_ids, names])
        for table in (data.x, *data.masks.values())
    ]
    scores = icc21(np.stack(matrices, axis=1))
    selected = [name for name, s in zip(names, scores) if np.isfinite(s) and s > 0.90]
    return selected + shapes, {
        name: float(s) if np.isfinite(s) else None for name, s in zip(names, scores)
    }


def u_test(x, y):
    # ID is already the index. The first numeric column is a real feature.
    pv = mannwhitneyu(
        x.loc[y == 0].to_numpy(), x.loc[y == 1].to_numpy(), axis=0, alternative="two-sided"
    ).pvalue
    return list(x.columns[np.asarray(pv) < 0.05])


def univariate_analysis(x, y):
    kept = []
    for name in x.columns:
        values = x[[name]].to_numpy()
        model = LogisticRegression(max_iter=1000).fit(values, y)
        if roc_auc_score(y, model.predict_proba(values)[:, 1]) > 0.60:
            kept.append(name)
    return kept


def ensure_kept(names, stage):
    if not len(names):
        raise ValueError(
            f"{stage} 未保留任何特征。请核对这一折的输入和研究方案，未回退到全队列特征。"
        )


@dataclass
class Selection:
    names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    alpha: float
    counts: dict
    icc: dict

    def transform(self, frame):
        x = frame.loc[:, self.names].to_numpy(dtype=float)
        return (x - self.mean) / self.scale

    def record(self):
        return {
            "features": self.names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "lasso_alpha": self.alpha,
            "counts": self.counts,
            "icc": self.icc,
        }


def select(data: Cohort, train_ids: Sequence[str]):
    """Never fit on augmented rows, held-out patients or a global feature list."""
    ids = pd.Index(train_ids)
    if not ids.is_unique:
        raise ValueError("筛选阶段每位患者只能有一行原始记录")
    y = data.y.loc[ids]
    candidates, iccs = icc_filter(data, ids)
    ensure_kept(candidates, "ICC")
    raw = data.x.loc[ids, candidates]
    scaler = StandardScaler().fit(raw)
    scaled = pd.DataFrame(scaler.transform(raw), index=ids, columns=candidates)
    u = u_test(scaled, y)
    ensure_kept(u, "Mann–Whitney U")
    auc = univariate_analysis(scaled[u], y)
    ensure_kept(auc, "单变量 AUC")
    # mRMR operates on matched, training-only rows, with identical positional indices.
    subset = scaled[auc].reset_index(drop=True)
    labels = y.reset_index(drop=True)
    pool = mrmr_classif(X=subset, y=labels, K=min(50, len(auc)), n_jobs=1, show_progress=False)
    ensure_kept(pool, "mRMR")
    # LassoCV is an internal estimator. No outer validation or RF tuning-validation
    # observation is supplied to fit(), even when this function runs inside tuning.
    folds = list(splits(labels))
    lasso = LassoCV(
        cv=[(a.to_numpy(), b.to_numpy()) for a, b in folds], max_iter=20000, random_state=2023
    )
    lasso.fit(subset[pool].to_numpy(), labels.to_numpy())
    names = [f for f, b in zip(pool, lasso.coef_) if b != 0]
    ensure_kept(names, "LASSO")
    take = raw.columns.get_indexer(names)
    counts = {
        "raw": data.x.shape[1],
        "after_icc_with_shape": len(candidates),
        "u": len(u),
        "univariate": len(auc),
        "mrmr": len(pool),
        "lasso": len(names),
    }
    return Selection(
        names, scaler.mean_[take], scaler.scale_[take], float(lasso.alpha_), counts, iccs
    )


@dataclass
class Fold:
    selection: Selection
    train_ids: pd.Index
    valid_ids: pd.Index
    x_train: np.ndarray
    y_train: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray

    def audit(self):
        return {
            "n_train_patients": len(self.train_ids),
            "n_train_rows": len(self.y_train),
            "n_validation_patients": len(self.valid_ids),
            "n_validation_rows": len(self.y_valid),
            "id_overlap": len(self.train_ids.intersection(self.valid_ids)),
            "n_selected": len(self.selection.names),
            "lasso_alpha": self.selection.alpha,
        }


def prepare_fold(data, train_ids, valid_ids):
    train_ids, valid_ids = pd.Index(train_ids), pd.Index(valid_ids)
    if not train_ids.is_unique or not valid_ids.is_unique or len(train_ids.intersection(valid_ids)):
        raise ValueError("训练与验证患者必须各自唯一且没有交集")
    selection = select(data, train_ids)
    # Look up each copy by patient ID. No row sampling and no augmented validation rows.
    train = [selection.transform(frame.loc[train_ids]) for frame in (data.x, *data.aug.values())]
    x = np.concatenate(train, axis=0)
    y = np.tile(data.y.loc[train_ids].to_numpy(), len(train))
    return Fold(
        selection,
        train_ids,
        valid_ids,
        x,
        y,
        selection.transform(data.x.loc[valid_ids]),
        data.y.loc[valid_ids].to_numpy(),
    )
