"""四变量临床参照模型，使用固定的随机森林参数。"""

from pathlib import Path
import sys
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvi_cv.data import clinical
from mvi_cv.selection import SEED, splits
from mvi_cv.evaluation import probability, save_split, save_test_summary, youden, write_json

COLUMNS = ["tumor_size", "s4", "differentiation", "nonsmooth_margin"]


def transform(table, mean, scale):
    x = table[COLUMNS].astype(float).copy()
    x["tumor_size"] = (x["tumor_size"] - mean) / scale
    return x.to_numpy()


def main():
    root = Path(__file__).resolve().parent
    folder = root / "clinic_output" / datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    a = clinical(root / "clinic_HN.xlsx", COLUMNS)
    all_rows, models, details = [], [], []
    for i, (tr, va) in enumerate(splits(a.MVI)):
        train = a.loc[tr]
        mean = float(train.tumor_size.mean())
        scale = float(train.tumor_size.std()) or 1.0
        x = transform(train, mean, scale)
        model = RandomForestClassifier(
            n_estimators=3, min_samples_split=5, max_features=0.8, max_depth=5, random_state=SEED
        )
        model.fit(x, train.MVI)
        p = probability(model, x)
        cut = youden(train.MVI, p)
        all_rows.append(save_split(folder, i, "train", tr, train.MVI.to_numpy(), p, cut))
        pv = probability(model, transform(a.loc[va], mean, scale))
        all_rows.append(save_split(folder, i, "valid", va, a.loc[va, "MVI"].to_numpy(), pv, cut))
        models.append((model, mean, scale, cut))
        details.append(
            dict(
                fold=i,
                train_ids=tr.tolist(),
                valid_ids=va.tolist(),
                mean=mean,
                scale=scale,
                threshold=cut,
            )
        )
    write_json(folder / "folds.json", details)
    b = clinical(root / "clinic_ZS.xlsx", COLUMNS)
    if len(a.index.intersection(b.index)):
        raise ValueError("两中心出现相同患者 ID，请核对")
    probs = []
    for i, (model, mean, scale, cut) in enumerate(models):
        p = probability(model, transform(b, mean, scale))
        all_rows.append(save_split(folder, i, "test", b.index, b.MVI.to_numpy(), p, cut))
        probs.append(p)
    save_test_summary(folder, b.MVI, probs)
    pd.DataFrame(all_rows).to_csv(folder / "metrics.csv", index=False)
    print(f"完成 {folder.resolve()}")


if __name__ == "__main__":
    main()
