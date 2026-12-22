#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""五模式物理知识注入消融：RF 与 NN 两种基学习器 × 三协议 × 5 种子。

复用 src/triatomic_thermo/ablation.py 的 L0 基线与 lnQ 输出层实现，
仅通过 ablation.ABLATION_ESTIMATOR 切换基学习器（不改 src）。
模式：direct / residual / lnq_head / lnq_head_tuned / both。
协议：molecule3（整分子三段，train+val 拟合）、temperature3_strict3000
      （T<3000 K 拟合）、temperature3_refit5000（train+val，T<5000 K 拟合）。
lnq_head_tuned 为输出层系数回归器的内层 20% 分子验证调优；NN 基学习器时
候选集额外加入 NN 系数模型（与 RF 相同的 RF/GBR/Ridge 候选并集）。
输出：outputs_split3/ablation_injection_multibase/
      raw_<base>_<protocol>.csv, injection_multibase_summary.csv, summary.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import ablation, config as C, evaluator, feature_builder, model_zoo, weighted  # noqa: E402
from triatomic_thermo.data_splitter import molecule_holdout_three_way, temperature_train_val_test  # noqa: E402

OUT = C.OUT_SPLIT3 / "ablation_injection_multibase"
OUT.mkdir(parents=True, exist_ok=True)

CURVE = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
MODES = ["direct", "residual", "lnq_head", "lnq_head_tuned", "both"]
PROTOCOLS = ["molecule3", "temperature3_strict3000", "temperature3_refit5000"]
BASES = {"rf": "random_forest", "nn": "neural_network"}


def _fit_tuned_coeff(df_tr_sub, train_mols, M, mcols, s, base):
    """内层 20% 分子验证挑选 lnQ 系数回归器（返回 (estimator, fill)）。"""
    A = ablation._coeff_labels(df_tr_sub, train_mols)
    fill = M.loc[list(train_mols)].median(numeric_only=True)
    Xm = M.loc[list(train_mols)].fillna(fill)[mcols]
    idx_m = np.arange(len(train_mols))
    im_tr, im_va = train_test_split(idx_m, test_size=0.20, random_state=s)
    cands = [
        RandomForestRegressor(n_estimators=400, max_features=0.5, min_samples_leaf=1,
                              random_state=s, n_jobs=-1),
        RandomForestRegressor(n_estimators=500, max_features=0.35, min_samples_leaf=2,
                              random_state=s, n_jobs=-1),
        MultiOutputRegressor(GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                                       learning_rate=0.05, random_state=s)),
        MultiOutputRegressor(GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                                       learning_rate=0.03, random_state=s)),
        Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))]),
    ]
    if base == "neural_network":
        cands.append(model_zoo.make("neural_network", Xm.shape[1], seed=s))
    best_c, best_loss = cands[0], np.inf
    best_i = 0
    for i, c in enumerate(cands):
        c.fit(Xm.iloc[im_tr], A[im_tr])
        loss = float(np.mean((c.predict(Xm.iloc[im_va]) - A[im_va]) ** 2))
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_c, best_i = loss, c, i
    best_c.fit(Xm, A)
    return best_c, fill, best_i


def _protocol_indices(protocol, mol_all, T_all, seed):
    if protocol == "molecule3":
        tr, va, te = molecule_holdout_three_way(mol_all, seed=seed)
        return np.sort(np.concatenate([tr, va])), te
    tr_t, va_t, te_t = temperature_train_val_test(T_all)
    if protocol == "temperature3_strict3000":
        return tr_t, te_t
    if protocol == "temperature3_refit5000":
        return np.sort(np.concatenate([tr_t, va_t])), te_t
    raise ValueError(protocol)


def run_seed(df_a, X, M, mcols, base, protocol, fit_idx, te_idx, seed, log):
    df_tr, df_te = df_a.iloc[fit_idx], df_a.iloc[te_idx]
    fill_X = feature_builder.train_fill(df_a, fit_idx)
    Xtr = X.iloc[fit_idx].fillna(fill_X)
    Xte = X.iloc[te_idx].fillna(fill_X)
    w = weighted.uniform_weights(len(fit_idx))
    est_name = BASES[base]

    mode_preds = {}
    t0 = time.perf_counter()
    for mode in ("direct", "residual"):
        t1 = time.perf_counter()
        mode_preds[mode] = ablation._point_mode(mode, df_a, Xtr, Xte, df_te, fit_idx, w, seed)
        log(f"    {mode:<14s} {time.perf_counter()-t1:6.1f}s")
    for mode in ("lnq_head", "both"):
        t1 = time.perf_counter()
        mode_preds[mode] = ablation._lnq_mode(mode, df_a, X, df_tr, df_te, fit_idx, te_idx,
                                              M, mcols, seed)
        log(f"    {mode:<14s} {time.perf_counter()-t1:6.1f}s")
    t1 = time.perf_counter()
    c_est, c_fill, best_i = _fit_tuned_coeff(df_tr, pd.unique(df_tr["molecule"]), M, mcols, seed, est_name)
    lnq_tuned = ablation._lnq_curves(df_te, c_est, M, c_fill, mcols, grid_df=df_a)
    mode_preds["lnq_head_tuned"] = ablation._attach_truth(lnq_tuned, df_te)
    log(f"    lnq_head_tuned {time.perf_counter()-t1:6.1f}s candidate_idx={best_i}")

    rows = []
    for mode, p in mode_preds.items():
        for tgt in CURVE:
            g = p[p["target"] == tgt]
            mm = evaluator.regression_metrics(g["y_true"].to_numpy(float),
                                              g["y_pred"].to_numpy(float))
            rows.append(dict(protocol=protocol, base=base, seed=seed, mode=mode, target=tgt,
                             n=len(g), rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"]))
    return rows, best_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["rf", "nn", "all"], default="all")
    ap.add_argument("--protocols", default=",".join(PROTOCOLS))
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    bases = list(BASES) if args.base == "all" else [args.base]

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    if not args.aggregate_only:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
        df_a, X, cols, M, mcols, _sim = ablation._prepare(df)
        log(f"数据 {len(df_a)} 行 / 逐点特征 {X.shape[1]} 维 / per-molecule {len(mcols)} 维")
        mol_all = df_a["molecule"].to_numpy()
        T_all = df_a["T/K"].to_numpy(float)

        old_est = ablation.ABLATION_ESTIMATOR
        for base in bases:
            ablation.ABLATION_ESTIMATOR = BASES[base]
            try:
                for protocol in protocols:
                    raw_path = OUT / f"raw_{base}_{protocol}.csv"
                    done = set()
                    if raw_path.exists():
                        prev = pd.read_csv(raw_path, encoding="utf-8-sig")
                        if len(prev):
                            done = set(prev["seed"].unique().tolist())
                            log(f"已有 {raw_path.name}，已完成种子 {sorted(done)}")
                    for s in seeds:
                        if s in done:
                            continue
                        fit_idx, te_idx = _protocol_indices(protocol, mol_all, T_all, s)
                        log(f"开始 base={base} protocol={protocol} seed={s} fit={len(fit_idx)} test={len(te_idx)}")
                        t0 = time.perf_counter()
                        rows, best_i = run_seed(df_a, X, M, mcols, base, protocol,
                                                fit_idx, te_idx, s, log)
                        df_new = pd.DataFrame(rows)
                        if raw_path.exists():
                            prev = pd.read_csv(raw_path, encoding="utf-8-sig")
                            df_new = pd.concat([prev, df_new], ignore_index=True)
                        df_new.to_csv(raw_path, index=False, encoding="utf-8-sig")
                        log(f"完成 base={base} protocol={protocol} seed={s} ({time.perf_counter()-t0:.1f}s)")
            finally:
                ablation.ABLATION_ESTIMATOR = old_est

    # 汇总所有可用的 raw 文件
    parts = []
    for f in sorted(OUT.glob("raw_*_*.csv")):
        try:
            parts.append(pd.read_csv(f, encoding="utf-8-sig"))
        except Exception as exc:
            log(f"跳过 {f.name}: {exc}")
    if not parts:
        log("无 raw 结果可汇总")
        return
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.drop_duplicates(subset=["protocol", "base", "seed", "mode", "target"])
    raw.to_csv(OUT / "injection_multibase_raw.csv", index=False, encoding="utf-8-sig")
    agg = (raw.groupby(["base", "protocol", "target", "mode"], as_index=False)
           .agg(n_seeds=("seed", "nunique"),
                rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                r2_mean=("r2", "mean"), r2_sd=("r2", "std")))
    agg.to_csv(OUT / "injection_multibase_summary.csv", index=False, encoding="utf-8-sig")

    # 人读摘要：均值 ± SD（不再使用 n=3 的 1.96*SE CI）
    lines = ["# 五模式物理注入消融：RF / NN 两种基学习器（split3 口径）\n",
             "正文表 4、图 4c、d 与表 S19 共用 [injection_multibase_summary.csv](injection_multibase_summary.csv)。表 S24 使用[独立交叉替换](../controlled_review/replacement_summary.csv)。基线差值与相关性见[表 S25 对应的训练和测试诊断](../ablation_injection/summary.md)。\n",
             "三协议（molecule3 / temperature3_strict3000 / temperature3_refit5000）、5 个随机种子（42–46）；"
             "表中为测试集 RMSE 的均值 ± 标准差（n=5）。",
             "模式：direct（直接回归）、residual（解析基线残差）、lnq_head（输出层固定系数模型）、"
             "lnq_head_tuned（输出层内层验证调优系数模型）、both（学习基线残差）。",
             "温度协议包含严格 `T<3000 K` 拟合与重拟合 `T<5000 K` 两种口径。\n"]
    labels = {"direct": "直接回归", "residual": "解析基线残差", "lnq_head": "输出层固定",
              "lnq_head_tuned": "输出层调优", "both": "学习基线残差"}
    for base in ["rf", "nn"]:
        for protocol in PROTOCOLS:
            sub = agg[(agg.base == base) & (agg.protocol == protocol)]
            if sub.empty:
                continue
            lines.append(f"\n## 基学习器 {base.upper()} · {protocol}\n")
            lines.append("| 目标 | " + " | ".join(labels[m] for m in MODES) + " |")
            lines.append("|---|" + "---:|" * len(MODES))
            for tgt in CURVE:
                cells = []
                for mode in MODES:
                    r = sub[(sub.target == tgt) & (sub["mode"] == mode)]
                    if r.empty:
                        cells.append("—")
                    else:
                        a = r.iloc[0]
                        cells.append(f"{a.rmse_mean:.3f} ± {a.rmse_sd:.3f}")
                lines.append(f"| {tgt} | " + " | ".join(cells) + " |")
            lines.append(f"\n每格 n_seeds = {int(sub.n_seeds.max())}。")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"汇总写出：{OUT / 'injection_multibase_summary.csv'} / summary.md")


if __name__ == "__main__":
    main()
