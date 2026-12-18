#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""表 7（公开/经典方法对比）15 行 × 7 目标的 1000 次分子聚类 bootstrap 95%CI 核对与整理。"""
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
    ("classical_ml", "Ridge (RRHO desc)", "Ridge (RRHO desc)"),
    ("classical_ml", "Lasso (RRHO desc)", "Lasso (RRHO desc)"),
    ("classical_ml", "KRR (RBF, n<=2500)", "KRR (RBF, $n\\le2500$)"),
    ("classical_ml", "GPR (RBF, n<=2500)", "GPR (RBF, $n\\le2500$)"),
    ("published_ml", "MT-TCNN (Hammad-style)", "MT-TCNN"),
    ("published_ml", "Stacking-Ens (Bounaceur-style)", "Stacking-Ens"),
    ("this_work", "Δ-ML RF", "$\\Delta$-ML RF"),
    ("this_work", "Δ-ML GBR", "$\\Delta$-ML HGB"),
    ("this_work", "Δ-ML XGB", "$\\Delta$-ML XGB"),
    ("this_work", "Δ-ML NN", "$\\Delta$-ML NN"),
]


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
    re.to_csv(OUT / "table7_ci_long_recomputed.csv", index=False, encoding="utf-8-sig")

    # 与已有 summary 逐格核对
    keys = ["method", "target"]
    chk = re.merge(stored, on=keys, suffixes=("_re", "_st"), how="outer", indicator=True)
    cols = [f"{m}{s}" for m in ("rmse", "mae", "r2") for s in ("", "_ci_lo", "_ci_hi")]
    for c in cols:
        if f"{c}_re" in chk and f"{c}_st" in chk:
            chk[f"diff_{c}"] = (chk[f"{c}_re"] - chk[f"{c}_st"]).abs()
    max_diff = float(np.nanmax([chk[f"diff_{c}"].to_numpy(float) for c in cols if f"diff_{c}" in chk]))
    print("outer join status:", chk["_merge"].value_counts().to_dict(), flush=True)
    print("max abs diff vs stored summary:", max_diff, flush=True)
    summary_chk = pd.DataFrame([dict(metric=c, max_abs_diff=float(np.nanmax(chk[f"diff_{c}"].to_numpy(float))))
                                for c in cols if f"diff_{c}" in chk])
    summary_chk.to_csv(OUT / "table7_ci_vs_stored_diff.csv", index=False, encoding="utf-8-sig")

    # 15 行宽表：每个目标 rmse±ci / mae±ci / r2±ci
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

    # Markdown：15 行 × 目标，报告 RMSE (95% CI) / MAE (95% CI)
    lines = ["# 表 7 公开/经典方法同口径对比：15 行 × 7 目标（1000 次分子聚类 bootstrap 95% CI）\n",
             f"数据来源：`{PRED.name}`（{len(pred)} 行 OOF 预测，{pred['molecule'].nunique()} 分子），"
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
    lines.append("\n注：`public_methods_summary.csv` 已自带同一口径 CI；上方 `max_abs_diff` 为逐格重算差异（应为 0 或接近浮点误差）。")
    (OUT / "table7_ci_15rows.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"完成 {time.perf_counter()-t0:.1f}s → {OUT}", flush=True)


if __name__ == "__main__":
    main()
