"""临床探索性单变量筛选。每个外折只检查本折的训练患者。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvi_cv.data import clinical
from mvi_cv.selection import splits, univariate_analysis

COLUMNS = [
    "age",
    "gender",
    "tumor_size",
    "s4",
    "HBV",
    "differentiation",
    "nonsmooth_margin",
    "enhancing_capsule",
    "intertumoral_A",
    "A_peritumoral_enhancement",
    "HBP_peritumoral_hypo",
]


def main():
    root = Path(__file__).resolve().parent
    out = root / "selected_features" / "folds"
    out.mkdir(parents=True, exist_ok=True)
    table = clinical(root / "clinic_HN.xlsx", COLUMNS)
    for fold, (tr, _) in enumerate(splits(table.MVI)):
        x = table.loc[tr, COLUMNS].astype(float).copy()
        for name in ["age", "tumor_size"]:
            x[name] = (x[name] - x[name].mean()) / (x[name].std() or 1.0)
        names = univariate_analysis(x, table.loc[tr, "MVI"])
        x[names].to_csv(
            out / f"fold_{fold}_selected_features.csv", index_label="ID", encoding="utf-8-sig"
        )
        print(f"fold {fold} kept {len(names)} variables")


if __name__ == "__main__":
    main()
