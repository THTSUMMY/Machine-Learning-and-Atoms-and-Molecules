# -*- coding: utf-8 -*-
"""分组口径的**逐目标断点续跑**驱动。

为什么单独写这个脚本
--------------------
``run_pipeline.py group`` 会把 7 个目标 × 5 模型 × 5 折的估计器**同时**留在
内存里再统一落盘。RF 单折约 60 MB，7 个目标叠起来峰值可达数 GB；长跑时
一旦被系统回收，进程会直接消失，日志里连 traceback 都没有（本机 11-19
就是这样在 52 分钟后中断的）。

这里改成**逐目标**：训练 → 立刻落盘 → 用刚拟合的折模型算该目标的按折置换
重要性 → 保存该目标最优模型 → 释放 fitted。中断只损失正在跑的那一个目标，
重跑时已完成的自动跳过（parts 目录下三个文件齐全即视为完成）。

合并完成后调用 ``run_pipeline.stage_group``（此时缓存命中，只作图与报告）。

用法::

    python tools/group_stepwise.py            # 续跑（已完成的目标跳过）
    python tools/group_stepwise.py --restart  # 清空 parts 重来
"""
from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # 让 import run_pipeline 找到项目根
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (config as C, evaluator, feature_builder,  # noqa: E402
                              interpreter, trainer)
from triatomic_thermo.data_splitter import fold_molecules, group_kfold  # noqa: E402

PARTS = C.METRIC_DIR_G / "_parts"
LOG_PATH = C.OUT_DIR / "pipeline_log.txt"


def log(msg: str = "") -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(str(msg) + "\n")


def _paths(tgt: str) -> tuple[Path, Path, Path]:
    short = C.TARGETS[tgt]["short"]
    return (PARTS / f"metrics_{short}.csv",
            PARTS / f"preds_{short}.csv",
            PARTS / f"imp_{short}.csv")


def train_one(df, X, cols, mol, splits, y_all, tgt: str) -> None:
    mp, pp, ip = _paths(tgt)
    if mp.exists() and pp.exists() and ip.exists():
        log(f"  [skip] {tgt:<14s} 已有完整 parts")
        return

    t0 = time.perf_counter()
    log(f"  [train] {tgt}")
    m, p, fitted = trainer.run_benchmark(
        df, X, cols, protocol="group", keep_folds=True,
        targets=[tgt], verbose=True, logger=log)

    m.to_csv(mp, index=False, encoding="utf-8-sig")
    p.to_csv(pp, index=False, encoding="utf-8-sig")

    # 该目标的按折置换重要性：用刚拟合好的折模型，避免二次训练
    imp = interpreter.permutation_importance_folds(
        fitted, X, y_all, splits, molecules=mol, df=df, columns=cols)
    imp.to_csv(ip, index=False, encoding="utf-8-sig")

    best = trainer.save_best_models(m, fitted, protocol="group",
                                    model_dir=C.MODEL_DIR_G)
    best.to_csv(PARTS / f"best_{C.TARGETS[tgt]['short']}.csv",
                index=False, encoding="utf-8-sig")

    log(f"  [done ] {tgt:<14s} {time.perf_counter() - t0:5.0f}s；"
        f"重要性 {len(imp)} 行；最优模型 {best['model'].iloc[0] if len(best) else '—'}")
    del fitted, m, p, imp, best
    gc.collect()


def merge() -> None:
    """把 parts 拼成与 run_pipeline 完全同格式的正式产物。"""
    missing = [t for t in C.TARGET_ORDER
               if not all(p.exists() for p in _paths(t))]
    if missing:
        raise RuntimeError(f"以下目标尚未完成，拒绝合并：{missing}")

    frames = {t: pd.read_csv(_paths(t)[0]) for t in C.TARGET_ORDER}
    metrics = pd.concat(frames.values(), ignore_index=True)
    cols = ["target", "model", "protocol", "baseline_col", "verdict", "n",
            "r2", "r2_sd", "rmse", "rmse_l0", "skill_score", "mae", "bias",
            "max_abs", "mape", "elapsed_s"]
    metrics = metrics[[c for c in cols if c in metrics]]

    preds = pd.concat([pd.read_csv(_paths(t)[1]) for t in C.TARGET_ORDER],
                      ignore_index=True)
    imp = pd.concat([pd.read_csv(_paths(t)[2]) for t in C.TARGET_ORDER],
                    ignore_index=True).sort_values(
        ["target", "model", "importance"], ascending=[True, True, False]
    ).reset_index(drop=True)

    best = pd.concat([pd.read_csv(PARTS / f"best_{C.TARGETS[t]['short']}.csv")
                      for t in C.TARGET_ORDER], ignore_index=True)

    pooled = evaluator.pooled_by_target_model(preds)
    curve = preds.assign(in_test=True)[
        ["target", "model", "molecule", "T/K", "y_true", "y_pred", "in_test"]]
    mol = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")["molecule"].to_numpy()

    metrics.to_csv(C.METRIC_DIR_G / "metrics_group_kfold.csv",
                   index=False, encoding="utf-8-sig")
    metrics.to_csv(C.METRIC_DIR / "metrics_group_kfold.csv",
                   index=False, encoding="utf-8-sig")   # 插值报告第 5 章的对照副本
    pooled.to_csv(C.METRIC_DIR_G / "metrics_group_pooled.csv",
                  index=False, encoding="utf-8-sig")
    preds.to_csv(C.PRED_DIR_G / "predictions_group_oof.csv",
                 index=False, encoding="utf-8-sig")
    curve.to_csv(C.PRED_DIR_G / "predictions_curve_group.csv",
                 index=False, encoding="utf-8-sig")
    fold_molecules(mol).to_csv(C.METRIC_DIR_G / "group_folds.csv",
                               index=False, encoding="utf-8-sig")
    best.to_csv(C.METRIC_DIR_G / "best_models.csv",
                index=False, encoding="utf-8-sig")
    imp.to_csv(C.METRIC_DIR_G / "feature_importance_all.csv",
               index=False, encoding="utf-8-sig")
    for tgt in C.TARGET_ORDER:
        imp[imp["target"] == tgt].to_csv(
            C.METRIC_DIR_G / f"feature_importance_{C.TARGETS[tgt]['short']}.csv",
            index=False, encoding="utf-8-sig")

    log(f"  合并完成：指标 {len(metrics)} 行 / OOF {len(preds)} 行 / "
        f"重要性 {len(imp)} 行 / 最优模型 {len(best)} 个")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="分组口径逐目标断点续跑")
    ap.add_argument("--restart", action="store_true", help="清空中间产物后重跑")
    ap.add_argument("--no-figures", action="store_true", help="只训练与合并，不作图")
    a = ap.parse_args(argv)

    if a.restart and PARTS.exists():
        shutil.rmtree(PARTS)
    PARTS.mkdir(parents=True, exist_ok=True)

    log(f"\n{'=' * 78}\n运行 {time.strftime('%Y-%m-%d %H:%M:%S')}  "
        f"阶段=group(stepwise)\n{'=' * 78}")

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)
    mol = df["molecule"].to_numpy()
    splits = list(group_kfold(mol))
    y_all = {t: df[t].to_numpy(float) for t in C.TARGET_ORDER}
    log(f"  数据 {len(df)} 行 / {df['molecule'].nunique()} 分子；"
        f"特征 {X.shape[1]} 维；{len(splits)} 折")

    t0 = time.perf_counter()
    for tgt in C.TARGET_ORDER:
        train_one(df, X, cols, mol, splits, y_all, tgt)
    log(f"\n  训练段合计 {time.perf_counter() - t0:.0f}s")

    merge()
    if a.no_figures:
        return 0

    # 缓存已齐 → stage_group 只走作图 + 报告，不会再训练
    import run_pipeline
    run_pipeline.log = log
    run_pipeline.stage_group(force=False)
    log(f"\n完成，总用时 {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
