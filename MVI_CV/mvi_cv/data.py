"""Load the original feature layout and join tables using explicit patient IDs."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

PHASES = ("A", "P", "Gd")
PHASE_NAMES = {"A": "AP", "P": "PVP", "Gd": "HBP"}
METHODS = {"original": "", "dilate": "D", "erode": "E", "random": "R", "all": "All"}
D = tuple(f"fill_mask_RegionDilate-{i}.00mm" for i in range(1, 6))
E = tuple(f"fill_mask_RegionErode-{i}.00mm" for i in range(1, 4))
R = ("mask_0.6", "mask_0.7", "mask_0.8")
VARIANTS = {"original": (), "dilate": D, "erode": E, "random": R, "all": D + E + R}
AUG = (
    "noise_sigma5",
    "noise_sigma10",
    "noise_sigma15",
    "noise_sigma20",
    "smooth_sigma1",
    "smooth_sigma1p5",
    "smooth_sigma2",
)


def model_name(phase, method, augment):
    label = PHASE_NAMES[phase]
    if method == "original":
        return label + ("_aug" if augment else "_baseline")
    return label + ("_aug_" if augment else "_") + METHODS[method]


def check_ids(frame, field, source):
    if field not in frame:
        raise ValueError(f"{source} 缺少 {field} 列")
    ids = frame[field].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{source} 存在空 ID 或重复 ID，请核对每位患者是否只有一行")
    clean = frame.drop(columns=[field]).copy()
    clean.index = pd.Index(ids.tolist(), name="ID")
    return clean


def clinical(path: Path, extra=()):
    cols = ["patient", "MVI", *extra]
    if not path.is_file():
        raise FileNotFoundError(f"找不到临床文件 {path}")
    table = pd.read_excel(
        path, engine="openpyxl", usecols=cols, dtype={"patient": str}, keep_default_na=False
    )
    table = check_ids(table, "patient", path)
    y = pd.to_numeric(table["MVI"], errors="raise")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"{path} 需要同时有 0、1 两类 MVI 标签")
    table["MVI"] = y.astype(int)
    return table


def feature_file(folder, stem):
    files = [folder / (stem + ext) for ext in (".csv", ".cvs")]
    found = [f for f in files if f.is_file()]
    if not found:
        raise FileNotFoundError(f"缺少 {folder / stem}（支持 .csv 或原代码中的 .cvs）")
    if len(found) == 2 and found[0].read_bytes() != found[1].read_bytes():
        raise ValueError(f"{folder / stem} 有两个内容不同的版本，请只保留正确的一份")
    return found[0]


def features(folder, stem, ids, columns=None):
    path = feature_file(folder, stem)
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    if not header or len(set(header)) != len(header) or not all(header):
        raise ValueError(f"{path} 表头缺失或重名")
    raw = pd.read_csv(path, dtype={"ID": str}, keep_default_na=False, encoding="utf-8-sig")
    x = check_ids(raw, "ID", path)
    if set(x.index) != set(ids):
        raise ValueError(
            f"{path} 与临床表的患者 ID 不一致，缺 {len(set(ids) - set(x.index))}，"
            f"多 {len(set(x.index) - set(ids))}。请核对 ID 类型及前导零"
        )
    bad = {"mvi", "mvi_grade", "name", "patient", "label", "target", "outcome", "fold", "case_id"}
    if any(
        c.strip().lower() in bad or c.lower().startswith(("diagnostics_", "unnamed:"))
        for c in x.columns
    ):
        raise ValueError(f"{path} 含标签、索引或元数据列。仅允许 ID 及特征")
    if columns is not None:
        missing = set(columns) - set(x.columns)
        if missing:
            raise ValueError(f"{path} 缺 {len(missing)} 个必要特征，请核查提取设置")
        x = x.loc[:, list(columns)]
    x = x.loc[ids].astype(float)
    if x.shape[1] == 0 or not np.isfinite(x.to_numpy()).all():
        raise ValueError(f"{path} 含空特征或非有限值，请先核对原始特征表")
    return x


@dataclass
class Cohort:
    y: pd.Series
    x: pd.DataFrame
    masks: dict[str, pd.DataFrame]
    aug: dict[str, pd.DataFrame]

    def digest(self):
        """Bind an optional refit plan to the exact development data and column order."""
        h = hashlib.sha256()
        for key, block in [
            ("labels", self.y),
            ("base", self.x),
            *self.masks.items(),
            *self.aug.items(),
        ]:
            h.update(str((key, list(getattr(block, "columns", [])))).encode())
            h.update(pd.util.hash_pandas_object(block, index=True).to_numpy().tobytes())
        return h.hexdigest()


def development(root, phase, method, augment, mask_root=None):
    """Select by ID before splitting. Do not inspect external data here."""
    y = clinical(root / "clinic_HN.xlsx")["MVI"]
    folder = root / "features" / "Hunan" / phase
    x = features(folder, "fill_mask", y.index)
    non_shape = [c for c in x if "shape" not in c.lower()]
    mask_folder = Path(mask_root) / "features" / "Hunan" / phase if mask_root else folder
    masks = (
        {k: features(mask_folder, k, y.index, non_shape) for k in VARIANTS[method]}
        if non_shape
        else {}
    )
    aug = {k: features(folder, f"{phase}_{k}", y.index, x.columns) for k in AUG} if augment else {}
    return Cohort(y, x, masks, aug)


def external(root, phase, dev_ids, selected):
    y = clinical(root / "clinic_ZS.xlsx")["MVI"]
    if len(y.index.intersection(dev_ids)):
        raise ValueError("两中心出现相同患者 ID。请核查重复患者或统一全局唯一编号")
    folder = root / "features" / "Zhongshan" / phase
    return features(folder, "fill_mask", y.index, selected), y
