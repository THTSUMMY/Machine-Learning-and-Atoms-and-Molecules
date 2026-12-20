#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正文表 6（支持信息表 S20）已发表方法（MT-TCNN / Stacking-Ens）代表性超参敏感性核查。

MT-TCNN（Hammad 2025 风格）: 5 折同分子留出（group_kfold seed=42），4 条曲线目标，
  围绕公开默认 epochs=260, lam_cons=0.25, lr=3e-3, hidden=(128,64) 做单因素代表性网格，
  每个配置 5 折聚合 RMSE（均值±折间SD），并与默认配置比较。
Stacking-Ens（Bounaceur 2026 风格）: 因基学习器需反复内层 OOF，代表性敏感性限定在
  fold 0，目标 fH（可加 Cp），考察 meta 岭回归 alpha、meta 模型、内层折数与基学习器集合
  对各目标 RMSE 的影响，复用同一组 OOF meta 特征避免重复训练。

输出目录 outputs_split3/public_benchmarks/public_method_sensitivity/
  mttcnn_sensitivity_raw.csv / mttcnn_sensitivity_summary.csv / mttcnn_sensitivity.md
  stacking_sensitivity_raw.csv / stacking_sensitivity_summary.csv / stacking_sensitivity.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (  # noqa: E402
    config as C, evaluator, feature_builder, statistical_thermo, trainer as T,
)
from triatomic_thermo.data_splitter import group_kfold  # noqa: E402

OUT = C.OUT_SPLIT3 / "public_benchmarks" / "public_method_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
CURVE_4 = ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)")
BASE4 = ("random_forest", "gradient_boosting", "xgboost", "neural_network")


def _mttcnn(X_tr, y_tr_4, b_tr_4, T_tr, X_te, b_te_4, T_te, seed=42,
            epochs=260, lam_cons=0.25, lr=3e-3, hidden=(128, 64),
            cons_scale=10.0, threads=2):
    import torch
    import torch.nn as nn
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler().fit(X_tr)
    Xtr_s = scaler.transform(X_tr).astype(np.float32)
    Xte_s = scaler.transform(X_te).astype(np.float32)
    r_tr = (y_tr_4 - b_tr_4).astype(np.float32)
    r_mu = r_tr.mean(axis=0)
    r_sd = np.maximum(r_tr.std(axis=0), 1e-4)
    r_tr_s = (r_tr - r_mu) / r_sd

    class _Net(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            layers = []
            prev = d_in
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.SiLU()]
                prev = h
            layers.append(nn.Linear(prev, 4))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    net = _Net(Xtr_s.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    xt = torch.from_numpy(Xtr_s)
    yt = torch.from_numpy(r_tr_s)
    bt = torch.from_numpy(b_tr_4.astype(np.float32))
    tt = torch.from_numpy(T_tr.astype(np.float32))
    rmu_t = torch.from_numpy(r_mu.astype(np.float32))
    rsd_t = torch.from_numpy(r_sd.astype(np.float32))
    n, bs = len(xt), 128
    net.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n)
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            pred_s = net(xt[idx])
            loss_mse = torch.mean((pred_s - yt[idx]) ** 2)
            pred_phys = bt[idx] + pred_s * rsd_t + rmu_t
            cons = pred_phys[:, 1] - (pred_phys[:, 2] + 1000.0 * pred_phys[:, 3] / tt[idx])
            loss = loss_mse + lam_cons * torch.mean((cons / cons_scale) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p_s = net(torch.from_numpy(Xte_s)).numpy()
    return b_te_4 + p_s * r_sd + r_mu


def _load():
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns or "cp_anharm" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X_raw, cols_raw = feature_builder.build_matrix(df)
    return df, X_raw, cols_raw


def run_mttcnn(df, X_raw, configs, folds_list, threads):
    raw_path = OUT / "mttcnn_sensitivity_raw.csv"
    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path, encoding="utf-8-sig")
        for (cfg, fold), _ in prev.groupby(["config", "fold"]):
            done.add((str(cfg), int(fold)))
    folds = list(group_kfold(df["molecule"].to_numpy(), n_splits=5, shuffle=True, seed=C.RANDOM_STATE))
    temp_all = df["T/K"].to_numpy(float)
    y4 = df[list(CURVE_4)].to_numpy(float)
    b4 = df[["cp_harmonic", "s_harmonic", "phi_rrho", "H_rrho"]].to_numpy(float)

    for cfg_name, cfg in configs.items():
        for fold_id in folds_list:
            if (cfg_name, int(fold_id)) in done:
                print(f"[mttcnn] skip {cfg_name} fold{fold_id}", flush=True)
                continue
            tr_o, te_o = folds[fold_id]
            f_seed = C.RANDOM_STATE + fold_id
            fill = feature_builder.train_fill(df, tr_o)
            Xtr = X_raw.iloc[tr_o].fillna(fill).to_numpy(float)
            Xte = X_raw.iloc[te_o].fillna(fill).to_numpy(float)
            t0 = time.perf_counter()
            p = _mttcnn(Xtr, y4[tr_o], b4[tr_o], temp_all[tr_o],
                        Xte, b4[te_o], temp_all[te_o], seed=f_seed,
                        hidden=tuple(cfg["hidden"]), threads=threads,
                        epochs=cfg["epochs"], lam_cons=cfg["lam_cons"], lr=cfg["lr"])
            rows = []
            for j, tgt in enumerate(CURVE_4):
                mm = evaluator.regression_metrics(y4[te_o, j], p[:, j])
                rows.append(dict(config=cfg_name, fold=int(fold_id), seed=f_seed, target=tgt,
                                 n=len(te_o), rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"],
                                 epochs=cfg["epochs"], lam_cons=cfg["lam_cons"], lr=cfg["lr"],
                                 hidden=str(cfg["hidden"]), elapsed_s=time.perf_counter() - t0))
            df_new = pd.DataFrame(rows)
            if raw_path.exists():
                df_new = pd.concat([pd.read_csv(raw_path, encoding="utf-8-sig"), df_new], ignore_index=True)
            df_new.to_csv(raw_path, index=False, encoding="utf-8-sig")
            print(f"[mttcnn] {cfg_name} fold{fold_id} done {time.perf_counter()-t0:.1f}s "
                  f"Cp_rmse={rows[0]['rmse']:.3f}", flush=True)

    raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    agg = (raw.groupby(["config", "target"], as_index=False)
           .agg(n_folds=("fold", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                mae_mean=("mae", "mean"), r2_mean=("r2", "mean")))
    cfgmeta = raw.drop_duplicates("config")[["config", "epochs", "lam_cons", "lr", "hidden"]]
    agg = agg.merge(cfgmeta, on="config", how="left")
    agg.to_csv(OUT / "mttcnn_sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    lines = ["# MT-TCNN（Hammad 风格）代表性超参敏感性（5 折同分子留出）\n",
             "每配置下为 4 条曲线目标 RMSE 的 5 折均值 ± 折间标准差；默认配置 "
             "epochs=260, lam_cons=0.25, lr=3e-3, hidden=(128,64)。\n",
             "| 配置 | epochs | lam_cons | lr | hidden | Cp | S | -[G-H(Tr)]/T | H-H(Tr) |",
             "|---|---:|---:|---:|---|---|---|---|---|"]
    for cfg_name in configs:
        m = cfgmeta[cfgmeta.config == cfg_name]
        if m.empty:
            continue
        m = m.iloc[0]
        cells = []
        for tgt in CURVE_4:
            r = agg[(agg.config == cfg_name) & (agg.target == tgt)]
            cells.append(f"{r.rmse_mean.iloc[0]:.3f} ± {r.rmse_sd.iloc[0]:.3f}" if len(r) else "—")
        lines.append(f"| {cfg_name} | {m.epochs} | {m.lam_cons} | {m.lr} | {m.hidden} | " + " | ".join(cells) + " |")
    lines.append("\n注：正文表 6（及支持信息表 S12–S13）为 3 轮 × 5 折池化 OOF 评估结果，本敏感性脚本（支持信息表 S20）对应单轮（seed=42）5 折分组平均敏感性；相同单轮 folds/seed 下与单轮默认配置一致。")
    (OUT / "mttcnn_sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    return agg


def stacking_base_features(df, X_raw, tr, te, target, seed, base_names, inner_folds):
    """返回 oof_meta, te_meta, y_tr（与 public_benchmarks._fit_predict_stacking 同协议）。"""
    b_col = C.RESIDUAL_BASELINE.get(target)
    y = df[target].to_numpy(float)
    mol_tr = df["molecule"].to_numpy()[tr]
    oof_meta = np.zeros((len(tr), len(base_names)), dtype=float)
    for k, (itr, iva) in enumerate(group_kfold(mol_tr, n_splits=inner_folds, shuffle=True, seed=seed)):
        tr_k, va_k = tr[itr], tr[iva]
        X_ik, X_vk = T._prepare_fold(df, X_raw, tr_k, va_k, b_col)
        for j, name in enumerate(base_names):
            _, p_v = T._fit_predict(name, X_ik, y[tr_k], X_vk, seed + k, baseline_col=b_col)
            oof_meta[iva, j] = p_v
    X_tr, X_te = T._prepare_fold(df, X_raw, tr, te, b_col)
    te_meta = np.zeros((len(te), len(base_names)), dtype=float)
    for j, name in enumerate(base_names):
        _, p_t = T._fit_predict(name, X_tr, y[tr], X_te, seed, baseline_col=b_col)
        te_meta[:, j] = p_t
    return oof_meta, te_meta, y[tr]


def run_stacking(df, X_raw, fold_ids, targets, threads):
    del threads
    folds = list(group_kfold(df["molecule"].to_numpy(), n_splits=5, shuffle=True, seed=C.RANDOM_STATE))
    configs = [
        ("default_base_inner3", BASE4, 3),
        ("no_nn_base_inner3", ("random_forest", "gradient_boosting", "xgboost"), 3),
        ("default_base_inner5", BASE4, 5),
    ]
    meta_specs = [("ridge_0.1", Ridge(alpha=0.1)), ("ridge_1", Ridge(alpha=1.0)),
                  ("ridge_10(default)", Ridge(alpha=10.0)), ("ridge_100", Ridge(alpha=100.0)),
                  ("ridge_1000", Ridge(alpha=1000.0)), ("linear", LinearRegression()),
                  ("hgb_meta", GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                         learning_rate=0.05, random_state=42))]
    raw_path = OUT / "stacking_sensitivity_raw.csv"
    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path, encoding="utf-8-sig")
        done = set(map(tuple, prev[["base_config", "fold", "target", "meta"]].astype(str).values))
    for fold_id in fold_ids:
        tr_o, te_o = folds[fold_id]
        f_seed = C.RANDOM_STATE + fold_id
        for tgt in targets:
            y_te = df[tgt].to_numpy(float)[te_o]
            for cfg_name, base_names, inner in configs:
                key_probe = (cfg_name, str(fold_id), tgt, "ridge_10(default)")
                if key_probe in done:
                    print(f"[stacking] skip {cfg_name} fold{fold_id} {tgt}", flush=True)
                    continue
                t0 = time.perf_counter()
                oof, te_meta, y_tr = stacking_base_features(
                    df, X_raw, tr_o, te_o, tgt, f_seed, base_names, inner)
                rows = []
                for meta_name, meta in meta_specs:
                    m = meta
                    if isinstance(meta, Ridge):
                        m = Ridge(alpha=meta.alpha)
                    m.fit(oof, y_tr)
                    p = m.predict(te_meta)
                    mm = evaluator.regression_metrics(y_te, p)
                    rows.append(dict(base_config=cfg_name, inner_folds=inner,
                                     base_models="+".join(base_names), fold=int(fold_id),
                                     target=tgt, meta=meta_name, n=len(te_o),
                                     rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"],
                                     elapsed_s=time.perf_counter() - t0))
                df_new = pd.DataFrame(rows)
                if raw_path.exists():
                    df_new = pd.concat([pd.read_csv(raw_path, encoding="utf-8-sig"), df_new],
                                       ignore_index=True)
                df_new.to_csv(raw_path, index=False, encoding="utf-8-sig")
                print(f"[stacking] {cfg_name} fold{fold_id} {tgt} basefit {time.perf_counter()-t0:.1f}s", flush=True)

    raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    agg = (raw.groupby(["base_config", "inner_folds", "base_models", "meta", "target"], as_index=False)
           .agg(n_folds=("fold", "nunique"), rmse_mean=("rmse", "mean"),
                rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean")))
    agg.to_csv(OUT / "stacking_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    lines = ["# Stacking-Ens（Bounaceur 风格）代表性超参敏感性（fold 0，按可用目标）\n",
             "基学习器组合/内层折数需重训基学习器；meta 超参在同一 OOF meta 特征上评估。"
             "表中为测试折 RMSE（单折，不做跨折SD）。默认配置：4 基学习器、内层 3 折、meta Ridge alpha=10。\n",
             "| 基配置 | 目标 | meta | RMSE | MAE | R² |", "|---|---|---|---:|---:|---:|"]
    for r in agg.itertuples(index=False):
        lines.append(f"| {r.base_config} | {r.target} | {r.meta} | {r.rmse_mean:.3f} | "
                     f"{r.mae_mean:.3f} | {r.r2_mean:.3f} |")
    lines.append("\n注：因 Stacking 需反复训练 4 个基学习器（含 NN），敏感性限定在代表性 fold/target 上，"
                 "用于检验结论对 meta 正则化、内层折数与基学习器集合的稳健性，非全 5 折×7 目标重跑。")
    (OUT / "stacking_sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["mttcnn", "stacking", "all"], default="all")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mttcnn-folds", default="0,1,2,3,4")
    ap.add_argument("--mttcnn-configs", default="all")
    ap.add_argument("--stack-folds", default="0")
    ap.add_argument("--stack-targets", default="fH")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    df, X_raw, cols = _load()
    print(f"data {len(df)} rows / {df['molecule'].nunique()} mol / X {X_raw.shape[1]}", flush=True)
    folds = [int(x) for x in args.mttcnn_folds.split(",") if x.strip()]

    all_cfgs = {
        "default(260,0.25,3e-3,128-64)": dict(epochs=260, lam_cons=0.25, lr=3e-3, hidden=(128, 64)),
        "epochs_120": dict(epochs=120, lam_cons=0.25, lr=3e-3, hidden=(128, 64)),
        "epochs_400": dict(epochs=400, lam_cons=0.25, lr=3e-3, hidden=(128, 64)),
        "lam_0.0": dict(epochs=260, lam_cons=0.0, lr=3e-3, hidden=(128, 64)),
        "lam_0.5": dict(epochs=260, lam_cons=0.5, lr=3e-3, hidden=(128, 64)),
        "lr_1e-3": dict(epochs=260, lam_cons=0.25, lr=1e-3, hidden=(128, 64)),
        "lr_6e-3": dict(epochs=260, lam_cons=0.25, lr=6e-3, hidden=(128, 64)),
        "width_64-32": dict(epochs=260, lam_cons=0.25, lr=3e-3, hidden=(64, 32)),
    }
    if args.mttcnn_configs != "all":
        keep = set(args.mttcnn_configs.split(","))
        all_cfgs = {k: v for k, v in all_cfgs.items() if k in keep or k.startswith("default")}

    if args.method in ("mttcnn", "all") and not args.aggregate_only:
        run_mttcnn(df, X_raw, all_cfgs, folds, args.threads)
    if args.method in ("stacking", "all") and not args.aggregate_only:
        run_stacking(df, X_raw, [int(x) for x in args.stack_folds.split(",")],
                     [x.strip() for x in args.stack_targets.split(",")], args.threads)
    print("done", flush=True)


if __name__ == "__main__":
    main()
