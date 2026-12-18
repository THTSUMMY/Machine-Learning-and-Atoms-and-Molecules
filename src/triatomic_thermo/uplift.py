# -*- coding: utf-8 -*-
"""机器学习相对解析基线的增益。

只从 ``baselines/metrics/metrics_baselines_<protocol>.csv`` 读取：
每个目标同时有解析基线行（rrho_anchor / rrho_anchor_elem）和
同一行的 best_model / best_r2 / best_rmse。这样不重训、不重算预测，
避免把“基线提升”又变成一次模型选择。

解析基线选择：
    Cp / S / -[G-H(Tr)]/T / H-H(Tr)  -> rrho_anchor
    fH / fG / logKf                 -> rrho_anchor_elem（训练集元素增量，
                                       这是任务要求的公平版）
NASA-7 不参与增益表；它是外推负对照，单独报告。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

TARGET_LABEL = {
    "Cp": "定压热容 $C_p$",
    "S": "标准熵 $S^\\circ$",
    "-[G-H(Tr)]/T": "自由能函数 $-[G-H(T_r)]/T$",
    "H-H(Tr)": "焓增量 $H-H(T_r)$",
    "fH": "生成焓 $\\Delta_f H$",
    "fG": "生成自由能 $\\Delta_f G$",
    "logKf": "生成反应 $\\log K_f$",
}
BASELINE_VARIANT = {
    "Cp": "rrho_anchor",
    "S": "rrho_anchor",
    "-[G-H(Tr)]/T": "rrho_anchor",
    "H-H(Tr)": "rrho_anchor",
    "fH": "rrho_anchor_elem",
    "fG": "rrho_anchor_elem",
    "logKf": "rrho_anchor_elem",
}
BASELINE_LABEL = {
    "rrho_anchor": "RRHO + 298 锚",
    "rrho_anchor_elem": "RRHO + 298 锚 + 训练集元素增量",
}


def build_table(protocol: str) -> pd.DataFrame:
    path = (C.OUT_SPLIT3 / "baselines" / "metrics"
            / f"metrics_baselines_{protocol}.csv")
    met = pd.read_csv(path, encoding="utf-8-sig")
    rows: list[dict] = []
    for target in C.TARGET_ORDER:
        sub = met[met["target"] == target]
        if sub.empty:
            continue
        variant = BASELINE_VARIANT[target]
        b = sub[sub["variant"] == variant]
        if b.empty:
            b = sub[sub["variant"] == "rrho_anchor"]
        if b.empty:
            continue
        b = b.iloc[0]
        # best_* 在同一目标的所有 variant 行里重复，取第一行即可
        best = sub.iloc[0]
        base_r2 = float(b["r2"])
        base_rmse = float(b["rmse"])
        ml_r2 = float(best["best_r2"])
        ml_rmse = float(best["best_rmse"])
        rows.append(dict(
            protocol=protocol,
            target=target,
            target_cn=TARGET_LABEL.get(target, target),
            baseline=variant,
            baseline_cn=BASELINE_LABEL.get(variant, variant),
            baseline_model=variant,
            baseline_r2=base_r2,
            baseline_rmse=base_rmse,
            ml_model=str(best["best_model"]),
            ml_r2=ml_r2,
            ml_rmse=ml_rmse,
            delta_r2=ml_r2 - base_r2,
            rmse_reduction=base_rmse - ml_rmse,
            rmse_reduction_pct=100.0 * (base_rmse - ml_rmse) / base_rmse
            if base_rmse else np.nan,
            rmse_ratio=base_rmse / ml_rmse if ml_rmse else np.nan,
            ml_better=bool(ml_r2 > base_r2),
        ))
    out = pd.DataFrame(rows)
    if len(out):
        out["rank"] = (out.groupby("protocol")["delta_r2"]
                       .rank(ascending=False, method="min").astype(int))
    return out


def run_all() -> pd.DataFrame:
    frames = [build_table(p) for p in ("molecule3", "temperature3")]
    tab = pd.concat([f for f in frames if len(f)], ignore_index=True)
    out = C.OUT_SPLIT3 / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "ml_vs_baseline.csv", index=False, encoding="utf-8-sig")
    for p, sub in tab.groupby("protocol"):
        sub.to_csv(out / f"ml_vs_baseline_{p}.csv", index=False,
                   encoding="utf-8-sig")
    (out.parent / "report_ml_vs_baseline.md").write_text(
        _markdown(tab), encoding="utf-8")
    return tab


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:+.{nd}f}"


def _markdown(tab: pd.DataFrame) -> str:
    lines = [
        "# 机器学习相对解析基线的增益",
        "",
        "解析基线只用训练段：298 锚、元素增量、RRHO 都不使用测试标签。",
        "Cp/S/Φ/H−H 用 RRHO+298 锚；fH/fG/logKf 用 RRHO+298 锚+训练集元素增量。",
        "ΔR² = ML − 解析基线；RMSE 降幅 = (基线 RMSE − ML RMSE) / 基线 RMSE。",
        "NASA-7 是外推负对照，不参与本表。",
        "",
    ]
    for p, sub in tab.groupby("protocol", sort=False):
        lines += [f"## {p}", "",
                  "| 目标 | 解析基线 | 基线 R² | ML R² | ΔR² | 基线 RMSE | ML RMSE | RMSE 降幅 | ML 更优 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|:---:|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['target']} | {r['baseline_cn']} | {r['baseline_r2']:.3f} "
                f"| {r['ml_r2']:.3f} | {r['delta_r2']:+.3f} "
                f"| {r['baseline_rmse']:.3g} | {r['ml_rmse']:.3g} "
                f"| {r['rmse_reduction_pct']:+.1f}% | {'是' if r['ml_better'] else '**否**'} |")
        lines.append("")
    lines += [
        "## 读法",
        "",
        "- ΔR² 对负 R² 基线会很大（例如 fG 的 RRHO 基线为负），因此同时看 RMSE 降幅。",
        f"- 表中 {int(tab['ml_better'].sum())}/{len(tab)} 个（协议，目标）格满足 ML R² 高于解析基线；"
        "未超过的格子按表如实保留，不事后删除。",
        "- 这是同一测试集上的预测比较，不是因果结论；ML 的优势不能解释为“学到了电子态”。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    t = run_all()
    print(t[["protocol", "target", "baseline_r2", "ml_r2", "delta_r2",
             "rmse_reduction_pct", "ml_better"]].to_string(index=False))
