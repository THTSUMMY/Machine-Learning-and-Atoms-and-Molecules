#!/usr/bin/env python
# -*- coding: utf-8 -*-
# LEGACY/REFERENCE ONLY: the manuscript's main diatomic protocol is implemented in
# tools/revision_diatomic_main.py (30-trial search, 5 seeds, train-only median
# imputation, train+val refit). This historical entry is kept for comparison.
"""双原子表的扩展检验：四族学习器 × 三种划分 × 五种种子。

回答审稿人「单种子、单模型、单协议只能支撑跑通」的问题：
  protocol = molecule3（分子三段 70/15/15）
             temperature3（<3000 / 3000-5000 / >=5000 K）
             random（行级 8:2，测试段再切验证段）
  model    = random_forest / gradient_boosting / xgboost / neural_network
  seed     = 42..46

选模规则与主表一致：验证段 RMSE 最小者胜出，测试段只评估一次。
解析基线用双原子 RRHO 闭式（与 tools/diatomic_portability.py 相同），
残差学习只学 y − b。

产物：outputs_diatomic/extended_portability.csv（逐拟合长表）
      outputs_diatomic/extended_summary.csv（按协议×目标的均值±标准差与选中模型）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from triatomic_thermo import model_zoo  # noqa: E402
import diatomic_portability as dp  # noqa: E402

OUT = ROOT / "outputs_diatomic"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
SEEDS = [42, 43, 44, 45, 46]
TEMP_SEGMENTS = [(0.0, 3000.0), (3000.0, 5000.0), (5000.0, 1e9)]


def split_molecule(df: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    s_tr, s_va, s_te = dp.split_molecules(df["molecule"].to_numpy(), seed)
    mol = df["molecule"]
    return {
        "train": mol.isin(s_tr).to_numpy(),
        "val": mol.isin(s_va).to_numpy(),
        "test": mol.isin(s_te).to_numpy(),
    }


def split_temperature(df: pd.DataFrame) -> dict[str, np.ndarray]:
    T = df["T/K"].to_numpy(float)
    out = {}
    for name, (lo, hi) in zip(("train", "val", "test"), TEMP_SEGMENTS):
        out[name] = (T >= lo) & (T < hi)
    return out


def split_random(df: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_te = int(0.2 * len(df))
    n_va = int(0.15 * len(df))
    out = {k: np.zeros(len(df), bool) for k in ("train", "val", "test")}
    out["test"][idx[:n_te]] = True
    out["val"][idx[n_te:n_te + n_va]] = True
    out["train"] = ~(out["test"] | out["val"])
    return out


def r2(y, p):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def run(df: pd.DataFrame, X: np.ndarray, protocol: str, mask: dict[str, np.ndarray],
        seed: int) -> list[dict]:
    rows: list[dict] = []
    for target in dp.CURVES:
        y = df[target].to_numpy(float)
        b = df[f"_b_{target}"].to_numpy(float)
        residual = y - b
        for name in MODELS:
            t0 = time.time()
            est = model_zoo.make(name, n_features=X.shape[1], seed=seed)
            est.fit(X[mask["train"]], residual[mask["train"]])
            pred_va = b[mask["val"]] + est.predict(X[mask["val"]])
            pred_te = b[mask["test"]] + est.predict(X[mask["test"]])
            rows.append(dict(
                protocol=protocol, seed=seed, model=name, target=target,
                n_train=int(mask["train"].sum()), n_val=int(mask["val"].sum()),
                n_test=int(mask["test"].sum()),
                r2_val=r2(y[mask["val"]], pred_va),
                rmse_val=rmse(y[mask["val"]], pred_va),
                r2_test=r2(y[mask["test"]], pred_te),
                rmse_test=rmse(y[mask["test"]], pred_te),
                r2_base_test=r2(y[mask["test"]], b[mask["test"]]),
                fit_seconds=round(time.time() - t0, 2),
            ))
        print(f"[{protocol} seed={seed}] {target:<12s} 完成", flush=True)
    return rows


def main() -> None:
    df = pd.read_excel(dp.XLSX, sheet_name=dp.SHEET)
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    df = df.dropna(subset=dp.FEATURES + ["T/K"] + dp.CURVES).reset_index(drop=True)
    base = dp.rrho_baseline(df)
    for target in dp.CURVES:
        df[f"_b_{target}"] = base[target].to_numpy(float)
    X = df[dp.FEATURES + ["T/K"]].astype(float).to_numpy()
    print(f"双原子表 {len(df)} 行 / {df['molecule'].nunique()} 分子 / "
          f"{df['T/K'].nunique()} 温度点 / 输入 {X.shape[1]} 维", flush=True)

    rows: list[dict] = []
    for seed in SEEDS:
        rows += run(df, X, "molecule3", split_molecule(df, seed), seed)
    rows += run(df, X, "temperature3", split_temperature(df), SEEDS[0])
    for seed in SEEDS:
        rows += run(df, X, "random", split_random(df, seed), seed)

    long = pd.DataFrame(rows)
    long.to_csv(OUT / "extended_portability.csv", index=False, encoding="utf-8-sig")

    # 按 (协议, 种子, 目标) 选验证段 RMSE 最小的模型，再对种子汇总
    sel = (long.sort_values("rmse_val")
               .groupby(["protocol", "seed", "target"], as_index=False)
               .first())
    agg = (sel.groupby(["protocol", "target"])
              .agg(r2_test_mean=("r2_test", "mean"),
                   r2_test_sd=("r2_test", "std"),
                   r2_val_mean=("r2_val", "mean"),
                   r2_base_mean=("r2_base_test", "mean"),
                   n=("r2_test", "size"))
              .reset_index())
    picks = (sel.groupby(["protocol", "target"])["model"]
                .apply(lambda s: " / ".join(f"{k}:{v}" for k, v in s.value_counts().items()))
                .reset_index(name="selected_models"))
    summary = agg.merge(picks, on=["protocol", "target"], how="left")
    summary.to_csv(OUT / "extended_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))
    print(f"\n→ {OUT / 'extended_portability.csv'}")


if __name__ == "__main__":
    main()
