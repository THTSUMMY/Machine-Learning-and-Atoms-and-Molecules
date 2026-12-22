#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""两套三段协议下的「物理知识注入位置」四模式对照（M1–M4）。

复用 ``ablation.py`` 的四个模式实现（同一 RF 超参、同一 23 维特征、
同一 L0 解析基线、同一 lnQ 输出层），只把 GroupKFold 换成 split3 的
训练段/测试段，从而给出与主表同口径的测试集 RMSE。

产物（outputs_split3/ablation_injection/）：
  metrics.csv          协议 × 模式 × 目标 的 RMSE / R²
  by_molecule.csv      逐分子 RMSE（用于分子间 mean / median / p90）
  strata.csv           低温段 / 高温段 / 全温区 的 RMSE
  summary_single_seed.md           人读摘要
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import ablation, config as C, feature_builder, weighted  # noqa: E402
from triatomic_thermo.config import RANDOM_STATE  # noqa: E402

OUT = C.OUT_SPLIT3 / "ablation_injection"
OUT.mkdir(parents=True, exist_ok=True)

CURVE = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]   # 四条可用解析基线对照的曲线
MODES = ["direct", "residual", "lnq_head", "both"]
PROTOCOLS = ["molecule3", "temperature3"]
LOW_T, HIGH_T = 1000.0, 4000.0   # 分层阈值（仅用于报告分段误差）


def segments(df: pd.DataFrame, protocol: str) -> np.ndarray:
    metric_dir = C.OUT_SPLIT3 / "metrics"
    if protocol == "molecule3":
        sp = pd.read_csv(metric_dir / "split_molecule3.csv")
        mapping = dict(zip(sp["molecule"], sp["split"]))
        seg = df["molecule"].map(mapping)
    else:
        sp = pd.read_csv(metric_dir / "split_temperature3.csv")
        mapping = dict(zip(sp["T/K"].round(4), sp["split"]))
        seg = df["T/K"].round(4).map(mapping)
    return seg.fillna("train").to_numpy()


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ss = np.sum((y - p) ** 2)
    st = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss / st)


def main() -> None:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    df, X, cols, M, mcols, sim = ablation._prepare(df)
    print(f"数据 {len(df)} 行 / 特征 {X.shape[1]} 维 / per-molecule {len(mcols)} 维")

    metric_rows, mol_rows, strata_rows = [], [], []
    t_all = time.perf_counter()

    for protocol in PROTOCOLS:
        seg = segments(df, protocol)
        tr = np.where(seg == "train")[0]
        te = np.where(seg == "test")[0]
        df_tr, df_te = df.iloc[tr], df.iloc[te]
        fill_X = feature_builder.train_fill(df, tr)
        Xtr = X.iloc[tr].fillna(fill_X)
        Xte = X.iloc[te].fillna(fill_X)
        w = weighted.uniform_weights(len(tr))
        print(f"\n[{protocol}] train {len(tr)} / test {len(te)} 行；"
              f"测试分子 {df_te['molecule'].nunique()} 个")

        for mode in MODES:
            t0 = time.perf_counter()
            if mode in ("direct", "residual"):
                p = ablation._point_mode(mode, df, Xtr, Xte, df_te, tr, w, RANDOM_STATE)
            else:
                p = ablation._lnq_mode(mode, df, X, df_tr, df_te, tr, te,
                                       M, mcols, RANDOM_STATE)
            dt = time.perf_counter() - t0
            p["mode"] = mode
            p["protocol"] = protocol
            print(f"  {mode:<9s} {len(p):5d} 行 {dt:6.1f}s")

            for tgt in CURVE:
                g = p[p.target == tgt]
                if g.empty:
                    continue
                y = g["y_true"].to_numpy(float)
                yh = g["y_pred"].to_numpy(float)
                metric_rows.append(dict(protocol=protocol, mode=mode, target=tgt,
                                        n=len(g), rmse=float(np.sqrt(np.mean((y - yh) ** 2))),
                                        r2=r2(y, yh), fit_seconds=round(dt, 2)))
                # 逐分子
                for mol, gg in g.groupby("molecule"):
                    yy = gg["y_true"].to_numpy(float)
                    pp = gg["y_pred"].to_numpy(float)
                    mol_rows.append(dict(protocol=protocol, mode=mode, target=tgt,
                                         molecule=mol, n=len(gg),
                                         rmse=float(np.sqrt(np.mean((yy - pp) ** 2)))))
                # 低温 / 高温 / 全温区
                T = g["T/K"].to_numpy(float)
                for name, mask in (("low", T <= LOW_T),
                                   ("high", T >= HIGH_T),
 
                                   ("all", np.ones(len(T), bool))):
                    if mask.sum() == 0:
                        continue
                    strata_rows.append(dict(
                        protocol=protocol, mode=mode, target=tgt, stratum=name,
                        n=int(mask.sum()),
                        rmse=float(np.sqrt(np.mean((y[mask] - yh[mask]) ** 2)))))

        metric_rows_path = OUT / "metrics.csv"
        pd.DataFrame(metric_rows).to_csv(metric_rows_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(mol_rows).to_csv(OUT / "by_molecule.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(strata_rows).to_csv(OUT / "strata.csv", index=False, encoding="utf-8-sig")

    met = pd.DataFrame(metric_rows)
    mol = pd.DataFrame(mol_rows)
    print(f"\n总耗时 {time.perf_counter() - t_all:.1f}s → {OUT}")

    lines = ["# 四模式注入位置对照（split3 口径）\n",
             "同一 23 维输入、同一 RF 超参、同一 L0 基线与 lnQ 输出层；"
             "测试段只评估一次。\n"]
    for protocol in PROTOCOLS:
        lines.append(f"\n## {protocol}\n")
        lines.append("| 目标 | " + " | ".join(MODES) + " |")
        lines.append("|---|" + "---|" * len(MODES))
        for tgt in CURVE:
            row = [f"{tgt}"]
            for mode in MODES:
                s = met[(met.protocol == protocol) & (met["mode"] == mode) & (met.target == tgt)]
                row.append(f"{s.rmse.iloc[0]:.3f}" if len(s) else "—")
            lines.append("| " + " | ".join(row) + " |")
        # 分子间分布（Cp）
        lines.append(f"\nCp 逐分子 RMSE 的中位数 / p90：")
        for mode in MODES:
            s = mol[(mol.protocol == protocol) & (mol["mode"] == mode) & (mol.target == "Cp")]
            if len(s):
                lines.append(f"  {mode}: median {s.rmse.median():.3f}, "
                             f"p90 {s.rmse.quantile(0.9):.3f}")
    (OUT / "summary_single_seed.md").write_text("\n".join(lines), encoding="utf-8")
    print("写出 summary_single_seed.md")


if __name__ == "__main__":
    main()
