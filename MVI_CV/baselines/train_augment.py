"""基线与训练折增强。仅在中心 A 嵌套调参并训练，输出五折计划供评估复用。
示例：python train_augment.py --phase Gd
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvi_cv.cli import entry


if __name__ == "__main__":
    entry(
        __file__,
        "train",
        augment=True,
        perturb=False,
        default_phase="Gd",
        default_method="original",
    )
