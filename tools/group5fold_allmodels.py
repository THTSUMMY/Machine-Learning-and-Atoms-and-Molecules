#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""整分子五折补全四族学习器（原统一对照只跑了随机森林）。

直接复用 tools/unified_split_compare.py 的 run_group()，保证划分、基线
（predict_rrho 的 rrho_anchor / 生成量 rrho_anchor_elem）与折外聚合方式完全一致。

产物：_revision/group5fold_allmodels.csv（protocol=group5fold，四族 × 七目标）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import unified_split_compare as usc  # noqa: E402

REV = ROOT.parent / "20261212" / "_revision"
REV.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = usc.load_frame()
    rows = []
    for name in usc.RANDOM_MODELS:
        t0 = time.time()
        tab, ctx = usc.run_group(df, 0, name)
        tab["model"] = name
        rows.append(tab)
        print(f"[group5fold] {name} 完成 {time.time() - t0:.1f}s "
              f"（{ctx['folds']} 折，测试 {ctx['test']} 行）", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out = out[["protocol", "target", "model", "r2", "rmse", "n_test",
               "baseline_r2", "baseline_rmse", "baseline_variant"]]
    out.to_csv(REV / "group5fold_allmodels.csv", index=False, encoding="utf-8-sig")
    piv = out.pivot(index="target", columns="model", values="r2")
    print(piv.round(3).to_string())
    rank = piv.rank(axis=1, ascending=False)
    print("\n平均名次：")
    print(rank.mean().round(2).to_string())
    print(f"\n→ {REV / 'group5fold_allmodels.csv'}")


if __name__ == "__main__":
    main()
