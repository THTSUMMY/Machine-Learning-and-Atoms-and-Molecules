# -*- coding: utf-8 -*-
"""逐特征/特征组消融：drop-column 重训，不是 permutation。

参考：
* AutoAblation (EuroMLSys'21)：feature ablation trial = 用不同特征子集
  训练并评估，一次实验含多个 trial；
* ABLATOR (AutoML 2023)：多 trial 提高统计功效，报告均值/方差，避免
  survival bias；不能只看单个 best trial。

实现选择（与本项目主表一致）：

* 固定 XGBoost surrogate（不是每个目标换模型），同一三段 split，
  同一测试行；训练集+验证集拟合，测试集只评估一次；
* 每次只删一个特征（23 个单特征）或一个特征组（温度/振动/转动/
  几何/组成/De-D0/全部光谱）；
* 3 个模型初始化种子，报告 ΔR² 的 mean/sd；不做显著性检验，不做
  “最优种子”挑选；
* 缺失值只用训练+验证行的中位数填补，测试行不参与填补统计量。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

from . import config as C
from . import feature_builder
from .data_splitter import (molecule_holdout_three_way,
                            temperature_train_val_test)

SEEDS = (42, 43, 44)
N_ESTIMATORS = 200

FEATURE_GROUPS: dict[str, list[str]] = {
    "T/K": ["T/K"],
    "De/D0": ["De/eV", "D0/eV"],
    "stretch": ["Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1"],
    "rotation": ["Be_A", "Be_B", "Be_C"],
    "geometry": ["re1/ Å", "re2/ Å", "angle"],
    "composition": ["M", "EleX", "number1", "number2", "number3",
                    "M1", "M2", "M3", "Ele1", "Ele2", "Ele3"],
}


@dataclass
class AblationResult:
    summary: pd.DataFrame
    raw: pd.DataFrame
    report: str
    figures: list[Path]


def _split(df: pd.DataFrame, protocol: str):
    if protocol == "molecule3":
        tr, va, te = molecule_holdout_three_way(df["molecule"].to_numpy())
    elif protocol == "temperature3":
        tr, va, te = temperature_train_val_test(df["T/K"].to_numpy(float))
    else:
        raise ValueError(protocol)
    return tr, va, te


def _model(seed: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=4,
        random_state=seed,
    )


def _fit_score(x_tr, y_tr, x_te, y_te, seed: int):
    m = _model(seed)
    m.fit(x_tr, y_tr)
    p = m.predict(x_te)
    return dict(r2=float(r2_score(y_te, p)),
                rmse=float(mean_squared_error(y_te, p) ** 0.5),
                n=int(len(y_te)))


def _prepare(df: pd.DataFrame, fit_idx: np.ndarray):
    fill = feature_builder.train_fill(df, fit_idx)
    x, cols = feature_builder.build_matrix(df, fill=fill)
    return x, cols


def run_protocol(protocol: str) -> AblationResult:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    tr, va, te = _split(df, protocol)
    fit_idx = np.concatenate([tr, va])
    x, cols = _prepare(df, fit_idx)
    singles = [c for c in cols]
    group_specs = {k: [c for c in v if c in cols]
                   for k, v in FEATURE_GROUPS.items()}
    group_specs = {k: v for k, v in group_specs.items() if v}
    # 避免“组 = 单特征”重复；T/K 组就是单特征，保留作 group 供阅读
    raw_rows = []
    for target in C.TARGET_ORDER:
        y = df[target].to_numpy(float)
        ok = np.isfinite(y)
        fit_ok = np.intersect1d(fit_idx, np.where(ok)[0])
        te_ok = np.intersect1d(te, np.where(ok)[0])
        if len(fit_ok) < 50 or len(te_ok) < 10:
            continue
        for seed in SEEDS:
            base = _fit_score(x.loc[fit_ok, cols], y[fit_ok],
                              x.loc[te_ok, cols], y[te_ok], seed)
            cases_by_kind = [
                ("single", [(c, [c]) for c in singles]),
                ("group", list(group_specs.items())),
            ]
            for kind, cases in cases_by_kind:
                for name, drop in cases:
                    keep = [c for c in cols if c not in drop]
                    if not keep:
                        continue
                    ab = _fit_score(x.loc[fit_ok, keep], y[fit_ok],
                                    x.loc[te_ok, keep], y[te_ok], seed)
                    raw_rows.append(dict(
                        protocol=protocol, target=target, seed=seed,
                        kind=kind, feature=name,
                        r2_full=base["r2"], r2_ablated=ab["r2"],
                        delta_r2=base["r2"] - ab["r2"],
                        rmse_full=base["rmse"], rmse_ablated=ab["rmse"],
                        delta_rmse=ab["rmse"] - base["rmse"],
                        n_test=base["n"]))
    raw = pd.DataFrame(raw_rows)
    # 汇总 mean/sd；rank 按 delta_r2 的均值降序（越大越重要）
    keys = ["protocol", "target", "kind", "feature"]
    summary = (raw.groupby(keys, as_index=False)
               .agg(delta_r2_mean=("delta_r2", "mean"),
                    delta_r2_sd=("delta_r2", "std"),
                    delta_rmse_mean=("delta_rmse", "mean"),
                    delta_rmse_sd=("delta_rmse", "std"),
                    r2_full_mean=("r2_full", "mean"),
                    n_seeds=("seed", "nunique")))
    summary["rank"] = (summary.groupby(["protocol", "target"])["delta_r2_mean"]
                       .rank(ascending=False, method="min").astype(int))
    summary = summary.sort_values(["protocol", "target", "rank"])
    out = C.OUT_SPLIT3 / "ablation_features"
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "metrics" / f"ablation_raw_{protocol}.csv",
               index=False, encoding="utf-8-sig")
    summary.to_csv(out / "metrics" / f"ablation_summary_{protocol}.csv",
                   index=False, encoding="utf-8-sig")
    report = _report(summary, protocol)
    (out / f"report_ablation_features_{protocol}.md").write_text(
        report, encoding="utf-8")
    try:
        from .plotting import plot_ablation
        plot_ablation.make_all(protocol)
    except Exception as exc:  # 图失败不阻断指标与报告
        print(f"[warn] ablation figures failed: {exc}")
    return AblationResult(summary, raw, report, [])


def _report(summary: pd.DataFrame, protocol: str) -> str:
    lines = [f"# 逐特征消融：{protocol}", "",
             "drop-column 重训：每次删一个特征/组，固定 XGBoost surrogate、",
             "同 split、同测试行；3 个模型种子，报告 ΔR² 的 mean/sd。",
             "ΔR² = R²(全特征) − R²(删该特征)，越大越重要；负值表示删掉后",
             "测试 R² 反而升高（可能是噪声/共线性），不能强行解释。", ""]
    full = (summary[summary["kind"] == "single"]
            .groupby("target")["r2_full_mean"].first())
    if len(full):
        lines += ["全特征固定 surrogate 的测试 R²（只用于读 ΔR² 的量级）：", "",
                  "| 目标 | R²(full) |", "|---|---:|"]
        for target in C.TARGET_ORDER:
            if target in full.index:
                lines.append(f"| {target} | {float(full[target]):.4f} |")
        lines += ["", "> ΔR² 可以大于 1：删掉关键特征后模型可能比“直接猜均值”更差，",
                  "> 此时 R²(ablated) < 0。"]
        bad = [t for t in C.TARGET_ORDER
               if t in full.index and float(full[t]) < 0]
        if bad:
            lines += ["", f"> **警告**：{', '.join(bad)} 的固定 surrogate 全特征 R² 已为负，",
                      "> 该目标的 ΔR² 不具解释力，仅列出数值供审计；"
                      "不能据此说任何特征“重要/不重要”。"]
        lines += [""]
    for target in C.TARGET_ORDER:
        g = summary[(summary["target"] == target) & (summary["kind"] == "single")]
        if not len(g):
            continue
        top = g.sort_values("delta_r2_mean", ascending=False).head(8)
        lines += [f"## {target}", "",
                  "| rank | 特征 | ΔR² mean | ΔR² sd | ΔRMSE mean |",
                  "|---:|---|---:|---:|---:|"]
        for i, (_, r) in enumerate(top.iterrows(), start=1):
            lines.append(f"| {i} | {r['feature']} | "
                         f"{r['delta_r2_mean']:.4f} | {r['delta_r2_sd']:.4f} | "
                         f"{r['delta_rmse_mean']:.3f} |")
        lines.append("")
        grp = summary[(summary["target"] == target) & (summary["kind"] == "group")]
        if len(grp):
            grp = grp.sort_values("delta_r2_mean", ascending=False)
            lines += ["特征组（整体删除，检验这一族信息是否可替代）：", "",
                      "| 组 | ΔR² mean | ΔR² sd | ΔRMSE mean |",
                      "|---|---:|---:|---:|"]
            for _, r in grp.iterrows():
                lines.append(f"| {r['feature']} | {r['delta_r2_mean']:.4f} | "
                             f"{r['delta_r2_sd']:.4f} | {r['delta_rmse_mean']:.3f} |")
            lines.append("")
    lines += ["## 读法", "",
              "- 单特征消融回答“这一列有没有被模型用到”；组消融回答",
              "  “这一族信息整体是否可替代”。",
              "- 3 个种子只是模型初始化，不是 5 次数据划分；sd 不是",
              "  划分不确定性，不能当作显著性检验。",
              "- 相关特征（如 De 与 D0、Be 与 re）会互相分摊，单删一个",
              "  可能 ΔR² 很小，不能据此说该物理量不重要。"]
    return "\n".join(lines) + "\n"


def run_all() -> list[AblationResult]:
    return [run_protocol(p) for p in ("molecule3", "temperature3")]
