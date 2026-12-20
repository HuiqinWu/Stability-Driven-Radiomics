"""Per-fold evaluation and files compatible with the old results readers."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def probability(model, x):
    pos = np.flatnonzero(model.classes_ == 1)
    if len(pos) != 1:
        raise ValueError("训练折缺少 MVI 阳性类别")
    return model.predict_proba(x)[:, pos[0]].astype(float)


def youden(y, p):
    fpr, tpr, thresholds = roc_curve(y, p, pos_label=1)
    valid = np.isfinite(thresholds) & (thresholds <= 1) & (thresholds >= 0)
    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


def save_split(folder, fold, mode, ids, y, prob, cut, versions=None):
    if len(ids) != len(y) or len(prob) != len(ids):
        raise ValueError("预测与患者 ID 数量不符")
    pred = (prob >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    def div(a, b):
        return float(a / b) if b else 0.0

    values = {
        "AUC": float(roc_auc_score(y, prob)) if np.unique(y).size > 1 else float("nan"),
        "ACC": div(tp + tn, len(y)),
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, fp + tn),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
    }
    (folder / f"fold_{fold}_{mode}.txt").write_text(
        "".join(f"{k}: {v}\n" for k, v in values.items()), encoding="utf-8"
    )
    np.save(folder / f"y_pred_{mode}_fold_{fold}.npy", prob)
    np.save(folder / f"y_true_{mode}_fold_{fold}.npy", y)
    rows = pd.DataFrame(
        {
            "ID": ids,
            "fold": fold,
            "variant": "original" if versions is None else versions,
            "MVI": y,
            "probability": prob,
            "threshold": cut,
            "prediction": pred,
        }
    )
    rows.to_csv(folder / f"predictions_{mode}_fold_{fold}.csv", index=False, encoding="utf-8-sig")
    return {
        "fold": fold,
        "split": mode,
        "n_rows": len(rows),
        "n_patients": rows.ID.nunique(),
        "threshold": cut,
        **values,
    }


def save_test_summary(out, y, probabilities):
    table = pd.DataFrame({"ID": y.index, "MVI": y.to_numpy()})
    for i, p in enumerate(probabilities):
        table[f"p_fold_{i}"] = p
    table["p_mean"] = np.mean(probabilities, axis=0)
    table.to_csv(out / "external_predictions.csv", index=False, encoding="utf-8-sig")
