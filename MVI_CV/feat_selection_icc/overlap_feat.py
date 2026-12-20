"""按外层折次比较特征集合。两个方案必须使用完全相同的患者分折。"""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    if (path / "plan.json").is_file():
        return read(path / "plan.json")["folds"]
    return [read(path / f"selection_fold_{i}.json") for i in range(5)]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("baseline", type=Path, help="基线训练结果或分折筛选目录")
    cli.add_argument("others", nargs="+", type=Path, help="同一期相的其他训练结果或分折筛选目录")
    args = cli.parse_args()
    base = load(args.baseline)
    for folder in args.others:
        other = load(folder)
        if len(base) != 5 or len(other) != 5:
            raise ValueError("需要全部五个外折")
        for i, (a, b) in enumerate(zip(base, other)):
            if set(a["train_ids"]) != set(b["train_ids"]) or set(a["valid_ids"]) != set(
                b["valid_ids"]
            ):
                raise ValueError("外层患者分折不一致，无法逐折比较")
            orig = set(a.get("selection", a)["features"])
            comp = set(b.get("selection", b)["features"])
            print(folder, i, len(orig), len(comp), len(orig & comp))


if __name__ == "__main__":
    main()
