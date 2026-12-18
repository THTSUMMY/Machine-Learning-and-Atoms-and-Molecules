# -*- coding: utf-8 -*-
"""分组口径（整分子留出）的残差对照，只跑登记了解析基线的目标。

主流程 ``control`` / ``group`` 要跑 5 折 × 5 模型 × 7 目标（20 分钟以上），
这里只跑 Cp / S 两个目标，作为诊断表里的分组口径来源，约 7 分钟。
产物是独立 CSV，**不覆盖** ``metrics_group_kfold.csv``；正式产物刷新后
``stage_residual`` 会自动优先读正式表。

用法::

    E:/VS/ml-env/Scripts/python.exe tools/probe_group_residual.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (config as C, feature_builder,  # noqa: E402
                              model_zoo, trainer)


def main() -> int:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)
    metrics, preds, _ = trainer.run_benchmark(
        df, X, cols, models=model_zoo.available(),
        targets=list(C.RESIDUAL_BASELINE),
        protocol="group", verbose=True)
    out = C.METRIC_DIR / "residual_group_probe.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n-> {out}  ({len(metrics)} 行, {len(preds)} 条 OOF 预测)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
