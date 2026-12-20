#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正文表 6 / 支持信息表 S12–S13（公开/经典方法与 2×2 析因对比）18 行 × 7 目标的 1000 次分子聚类 bootstrap 95%CI 核对与整理。"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triatomic_thermo import nested_cv  # noqa: E402
from triatomic_thermo import config as C  # noqa: E402

OUT = C.OUT_SPLIT3 / "public_benchmarks" / "public_methods"
PRED = OUT / "public_methods_oof_predictions.csv"
SUM = OUT / "public_methods_summary.csv"
TARGETS = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
ORDER = [
    ("physical", "RRHO (g0=1)", "RRHO ($g_0=1$)"),
    ("physical", "RRHO + parity g0", "RRHO + parity $g_0$"),
    ("physical", "RRHO + 1st-anharm", "RRHO + 1st-anharm"),
    ("classical_thermo", "RRHO + Elem-Anchor (L0_elem)", "RRHO + Elem-Anchor"),
    ("classical_thermo", "Atomization-Linear (Elem+D0)", "Atomization-Linear (Elem+D0)"),
    ("classical_ml", "Ridge (23D raw)", "Ridge (23D raw)"),
    ("classical_ml", "Ridge (RRHO desc)", "Ridge (RRHO desc)"),
    ("classical_ml", "Lasso (RRHO desc)", "Lasso (RRHO desc)"),
    ("this_work_ablation", "Δ-ML XGB (34D RRHO desc)", "$\\Delta$-ML XGB (34D RRHO desc)"),
    ("classical_ml", "KRR (RBF, n<=2500)", "KRR (RBF, $n\\le2500$)"),
    ("classical_ml", "GPR (RBF, n<=2500)", "GPR (RBF, $n\\le2500$)"),
    ("published_ml", "MT-TCNN (Hammad-style)", "MT-TCNN"),
    ("published_ml", "Stacking-Ens (Bounaceur-style)", "Stacking-Ens"),
    ("this_work", "Δ-ML RF", "$\\Delta$-ML RF"),
    ("this_work", "Δ-ML GBR", "$\\Delta$-ML HGB"),
    ("this_work", "Δ-ML XGB", "$\\Delta$-ML XGB"),
    ("this_work", "Δ-ML NN", "$\\Delta$-ML NN"),
    ("this_work_noleak", "Δ-ML XGB (21D no-D0/De)", "$\\Delta$-ML XGB (21D no-$D_0/D_e$)"),
]


def compare_metrics(recomputed, stored):
    """Reject incomplete matches before computing differences."""
    keys = ["category", "method", "target", "n"]
    cols = [f"{m}{s}" for m in ("rmse", "mae", "r2") for s in ("", "_ci_lo", "_ci_hi")]
    chk = recomputed.merge(stored, on=keys, suffixes=("_re", "_st"),
                           how="outer", indicator=True, validate="one_to_one")
    if chk.empty or not chk["_merge"].eq("both").all():
        raise ValueError("OOF and summary keys or sample counts do not match")
    diffs = []
    for c in cols:
        delta = (chk[f"{c}_re"] - chk[f"{c}_st"]).abs()
        if not np.isfinite(delta).all():
            raise ValueError(f"Non-finite difference for {c}")
        diffs.append(dict(metric=c, max_abs_diff=float(delta.max())))
    return pd.DataFrame(diffs)


def main():
    t0 = time.perf_counter()
    pred = pd.read_csv(PRED, encoding="utf-8-sig")
    print("columns:", pred.columns.tolist(), "rows:", len(pred), flush=True)
    print("methods:", pred["method"].nunique(), "targets:", pred["target"].nunique(), flush=True)
    stored = pd.read_csv(SUM, encoding="utf-8-sig")

    rows = []
    for (method, cat, tgt), g in pred.groupby(["method", "category", "target"], sort=False):
        r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(g, "rmse", n_boot=1000, seed=42)
        m_pt, m_lo, m_hi = nested_cv.cluster_bootstrap_ci(g, "mae", n_boot=1000, seed=43)
        r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(g, "r2", n_boot=1000, seed=44)
        rows.append(dict(category=cat, method=method, target=tgt,
                         n=len(g), n_molecules=int(g["molecule"].nunique()),
                         rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                         mae=m_pt, mae_ci_lo=m_lo, mae_ci_hi=m_hi,
                         r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi))
    re = pd.DataFrame(rows)
    summary_chk = compare_metrics(re, stored)
    if set(zip(re.category, re.method)) != {(cat, m) for cat, m, _ in ORDER}:
        raise ValueError("Method list differs from the report layout")
    if not stored.n_repeats.eq(3).all() or pred["repeat"].nunique() != 3 or pred["fold"].nunique() != 5:
        raise ValueError("Expected 3 repeats and 5 folds")
    max_diff = summary_chk.max_abs_diff.max()
    print("max abs diff vs stored summary:", max_diff, flush=True)
    re.to_csv(OUT / "table7_ci_long_recomputed.csv", index=False, encoding="utf-8-sig")

    summary_chk.to_csv(OUT / "table7_ci_vs_stored_diff.csv", index=False, encoding="utf-8-sig")

    # 18 行宽表：每个目标 rmse±ci / mae±ci / r2±ci
    lookup = {(r.method, r.target): r for r in re.itertuples(index=False)}
    wide_rows = []
    for cat, method, label in ORDER:
        row = {"category": cat, "method": method, "label": label}
        for tgt in TARGETS:
            r = lookup.get((method, tgt))
            if r is None:
                for suf in ("rmse", "rmse_ci_lo", "rmse_ci_hi", "mae", "mae_ci_lo",
                            "mae_ci_hi", "r2", "r2_ci_lo", "r2_ci_hi"):
                    row[f"{suf}__{tgt}"] = np.nan
                continue
            for suf in ("rmse", "rmse_ci_lo", "rmse_ci_hi", "mae", "mae_ci_lo",
                        "mae_ci_hi", "r2", "r2_ci_lo", "r2_ci_hi"):
                row[f"{suf}__{tgt}"] = getattr(r, suf)
        wide_rows.append(row)
    wide = pd.DataFrame(wide_rows)
    wide.to_csv(OUT / "table7_ci_15rows_wide.csv", index=False, encoding="utf-8-sig")

    # Markdown：17+1 行 × 目标（含 2×2 析因与 21D 无 D0/De 检查），报告 RMSE (95% CI) / MAE (95% CI)
    lines = ["# 正文表 6 / 支持信息表 S12–S13 公开与经典方法同口径对比：18 行 × 7 目标（3 轮 × 5 折，1000 次分子聚类 bootstrap 95% CI）\n",
             f"数据来源：`{PRED.name}`（{len(pred)} 行 OOF 预测，共 {pred['molecule'].nunique()} 个分子，3 轮 × 5 折，{len(re)} 个有效方法与目标组合），"
             "包含 `Ridge (23D raw vs 34D)` 与 `Δ-ML XGB (23D vs 34D)` 2×2 析因对比及 `21D no-D0/De` 无泄漏生成量核查；"
             "bootstrap 逐分子有放回重采样 1000 次（rmse seed=42, mae seed=43, r2 seed=44）。",
             "每格：RMSE [95% CI] / MAE [95% CI]。\n",
             "| 类别 | 方法 | " + " | ".join(TARGETS) + " |",
             "|---|---|" + "---|" * len(TARGETS)]
    for cat, method, label in ORDER:
        cells = []
        for tgt in TARGETS:
            r = lookup.get((method, tgt))
            if r is None:
                cells.append("—")
            else:
                cells.append(f"{r.rmse:.3f} [{r.rmse_ci_lo:.3f}, {r.rmse_ci_hi:.3f}] / "
                             f"{r.mae:.3f} [{r.mae_ci_lo:.3f}, {r.mae_ci_hi:.3f}]")
        lines.append(f"| {cat} | {label} | " + " | ".join(cells) + " |")
    lines.append(f"\n注：`public_methods_summary.csv` 已自带同一 3×5 重复 OOF 口径 CI；与本脚本逐格重算差异 `max_abs_diff={max_diff:.6g}`。文件名 `table7_ci_15rows.md` 保留以兼容既有脚本路径。")
    (OUT / "table7_ci_15rows.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"完成 {time.perf_counter()-t0:.1f}s → {OUT}", flush=True)


if __name__ == "__main__":
    main()
