"""Shared command-line entry points for the existing experiment folders."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import METHODS, PHASES
from .pipeline import features_only, run


def entry(script, action, *, augment, perturb, default_phase="Gd", default_method="erode"):
    here = Path(script).resolve().parent
    parser = argparse.ArgumentParser(description="HCC MVI 影像组学，患者级嵌套五折")
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=PHASES,
        default=[default_phase],
        help="A 动脉期，P 门静脉期，Gd 肝胆期",
    )
    if perturb:
        parser.add_argument(
            "--method", nargs="+", choices=list(METHODS)[1:], default=[default_method]
        )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=here,
        help="包含 features 和临床 Excel 的目录，默认使用脚本所在目录",
    )
    parser.add_argument("--mask-root", type=Path, help="独立存放掩膜特征时指定其 features 的父目录")
    parser.add_argument(
        "--output",
        type=Path,
        default=here / ("selected_features" if action == "select" else "output"),
    )
    if action != "select":
        parser.add_argument("--search", choices=["bayes", "grid"], default="bayes")
        parser.add_argument(
            "--trials", type=int, default=20, help="贝叶斯候选数，原网格固定 2352 组"
        )
    if action == "metrics":
        parser.add_argument(
            "--plan", type=Path, help="同一设置的 train 输出目录或 plan.json，复用逐折最佳参数"
        )
    args = parser.parse_args()
    methods = args.method if perturb else ["original"]
    plan = getattr(args, "plan", None)
    if plan and len(args.phase) * len(methods) != 1:
        parser.error("--plan 每次只能用于一个期相和一种方法")
    for phase in args.phase:
        for method in methods:
            if action == "select":
                folder = features_only(args.data_root, args.output, phase, method, args.mask_root)
            else:
                folder = run(
                    args.data_root,
                    args.output,
                    phase,
                    method,
                    augment,
                    test=action == "metrics",
                    search=args.search,
                    trials=args.trials,
                    plan=plan,
                    mask_root=args.mask_root,
                )
            print(f"完成 {folder.resolve()}", flush=True)
