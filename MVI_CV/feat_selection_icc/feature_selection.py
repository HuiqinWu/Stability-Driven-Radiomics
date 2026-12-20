"""扰动筛选。仅导出外层各折训练患者的特征和参数，建模时自动重算。
示例：python feature_selection.py --phase Gd --method erode
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvi_cv.cli import entry


if __name__ == "__main__":
    entry(
        __file__, "select", augment=False, perturb=True, default_phase="Gd", default_method="erode"
    )
