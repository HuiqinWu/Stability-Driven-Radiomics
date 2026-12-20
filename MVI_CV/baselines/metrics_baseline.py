"""基线。自动调参和评估，也可通过 --plan 复用本方法的训练计划。
示例：python metrics_baseline.py --phase Gd
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvi_cv.cli import entry


if __name__ == "__main__":
    entry(
        __file__,
        "metrics",
        augment=False,
        perturb=False,
        default_phase="Gd",
        default_method="original",
    )
