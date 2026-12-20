"""A-only nested CV, followed by an optional locked external evaluation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import __version__
from .data import development, external, model_name
from .evaluation import probability, save_split, save_test_summary, write_json, youden
from .search import forest, tune
from .selection import prepare_fold, splits, select, SEED, N_FOLDS


def env_versions():
    return {
        key: version(key) for key in ["numpy", "scipy", "pandas", "scikit-learn", "mrmr-selection"]
    }


def features_only(root, out, phase, method, mask_root=None):
    """Original selector entry points now produce one listing per training split."""
    data = development(root, phase, method, False, mask_root)
    folder = out / phase / method
    folder.mkdir(parents=True, exist_ok=True)
    for fold, (tr, va) in enumerate(splits(data.y)):
        fitted = select(data, tr)
        write_json(
            folder / f"selection_fold_{fold}.json",
            dict(train_ids=tr.tolist(), valid_ids=va.tolist(), **fitted.record()),
        )
        rows = pd.DataFrame(fitted.transform(data.x.loc[tr]), index=tr, columns=fitted.names)
        rows.to_csv(
            folder / f"fold_{fold}_selected_features.csv", index_label="ID", encoding="utf-8-sig"
        )
    return folder


def new_folder(out, phase, method, augment):
    tag = ("augment" if augment else "original") if method == "original" else method
    folder = out / phase / tag / datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def use_plan(path, signature):
    path = Path(path)
    if path.is_dir():
        path = path / "plan.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["signature"] != signature or len(frozen["folds"]) != N_FOLDS:
        raise ValueError("已有训练方案与中心 A 数据、建模设置或软件版本不符，不能用于本次评估")
    return frozen


def fit_one(data, tr, va, fold, folder, search, trials, from_plan):
    if from_plan is None:
        params, scores, inner = tune(data, tr, search, trials)
        pd.DataFrame(scores).to_csv(folder / f"search_fold_{fold}.csv", index=False)
    else:
        prior = from_plan["folds"][fold]
        if prior["train_ids"] != tr.tolist() or prior["valid_ids"] != va.tolist():
            raise ValueError("折次或患者 ID 与原训练方案不符")
        params, inner = prior["params"], prior["inner"]
    part = prepare_fold(data, tr, va)
    if from_plan and prior["selection"] != part.selection.record():
        raise ValueError("重新拟合所得特征或标准化参数与原方案不一致，请核查输入和运行环境")
    model = forest(params).fit(part.x_train, part.y_train)
    p_train = probability(model, part.x_train)
    cut = youden(part.y_train, p_train)
    if from_plan and not np.isclose(cut, prior["threshold"], rtol=1e-12, atol=1e-12):
        raise ValueError("复跑阈值与训练方案不一致")
    count = len(data.aug) + 1
    ids = np.tile(tr.to_numpy(), count)
    types = np.repeat(["original", *data.aug.keys()], len(tr))
    rows = [
        save_split(folder, fold, "train", ids, part.y_train, p_train, cut, types),
        save_split(folder, fold, "valid", va, part.y_valid, probability(model, part.x_valid), cut),
    ]
    detail = dict(
        fold=fold,
        train_ids=tr.tolist(),
        valid_ids=va.tolist(),
        **part.audit(),
        selection=part.selection.record(),
        inner=inner,
        params=params,
        threshold=cut,
    )
    write_json(folder / f"selection_fold_{fold}.json", part.selection.record())
    write_json(folder / f"best_params_fold_{fold}.json", params)
    return detail, rows, (model, part.selection, cut)


def evaluate_external(root, phase, dev_ids, models, folder):
    # Called only after every A-only fold has been tuned, refit and locked.
    required = list(dict.fromkeys(c for _, fitted, _ in models for c in fitted.names))
    x, y = external(root, phase, dev_ids, required)
    reports, probs = [], []
    for i, (model, fitted, threshold) in enumerate(models):
        p = probability(model, fitted.transform(x))
        reports.append(save_split(folder, i, "test", x.index, y.to_numpy(), p, threshold))
        probs.append(p)
    save_test_summary(folder, y, probs)
    return reports


def run(
    root,
    out,
    phase,
    method,
    augment,
    *,
    test=True,
    search="bayes",
    trials=20,
    plan=None,
    mask_root=None,
):
    root, out = Path(root), Path(out)
    data = development(root, phase, method, augment, mask_root)
    key = model_name(phase, method, augment)
    signature = {
        "model": key,
        "dev_sha256": data.digest(),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "version": __version__,
        "packages": env_versions(),
    }
    saved = use_plan(plan, signature) if plan else None
    if saved is not None:
        settings = saved["search"]
    else:
        settings = {"method": search, "trials": trials if search == "bayes" else 2352}
        if search == "bayes":
            settings["scikit-optimize"] = version("scikit-optimize")
    folder = new_folder(out, phase, method, augment)
    print(f"{key} -> {folder}", flush=True)
    reports, models, folds = [], [], []
    with threadpool_limits(limits=1):
        for i, (tr, va) in enumerate(splits(data.y)):
            print(f"{key}  outer fold {i + 1}/{N_FOLDS}", flush=True)
            try:
                detail, train_valid, model = fit_one(data, tr, va, i, folder, search, trials, saved)
            except ValueError as exc:
                raise ValueError(f"{key} 外折 {i}，{exc}") from exc
            folds.append(detail)
            models.append(model)
            reports.extend(train_valid)
    frozen = {"signature": signature, "search": settings, "folds": folds}
    write_json(folder / "plan.json", frozen)
    write_json(folder / "best_params_dict.txt", {str(k): v["params"] for k, v in enumerate(folds)})
    pd.DataFrame(reports).to_csv(folder / "metrics.csv", index=False)
    if test:
        reports.extend(evaluate_external(root, phase, data.y.index, models, folder))
        pd.DataFrame(reports).to_csv(folder / "metrics.csv", index=False)
    write_json(
        folder / "complete.json",
        {"model": key, "external": test, "n_folds": len(folds), "reused_plan": bool(plan)},
    )
    return folder
