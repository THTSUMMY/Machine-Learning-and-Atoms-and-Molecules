# -*- coding: utf-8 -*-
r"""公开/经典方法同口径对比、泄漏消融、M2 分层、M11 多种子注入消融与 M10 敏感性对照。

回应审稿意见：
* **M8**（表 ★T-D）：同一 5 折整分子留出划分下重跑 4 类公开/经典方法：
  1. 物理基线：RRHO ($g_0=1$)、RRHO + 电子奇偶 $g_0$ 下界、RRHO + 一阶非谐微扰；
  2. 生成焓经典法：元素计量 298 K 锚 + RRHO、原子化能/键能线性模型（元素计数 + $D_0$）；
  3. 常规 ML：Ridge（含 RRHO 描述符）、Lasso（含 RRHO 描述符）、核岭回归（KRR-RBF）、
     高斯过程回归（GPR-RBF，子采样上限 2500，公开披露）；
  4. 已发表方法复现：多输出热力学一致神经网络（MT-TCNN，对标 Hammad & Mondal 2025，
     PyTorch 显式物理一致性惩罚）与理想气体堆叠集成（Stacking-Ens，对标 Bounaceur 2026）。
* **M3**（表 ★T-G）：多折消融去除 ``De/D0``、``EleX``、``M`` 与三者联合，检验生成量
  潜在标签泄漏，并检验 ``CN2`` / ``CN2_2`` 去重敏感性。
* **M2 / F-J**：按常数来源（光谱精密 vs 估计型）、跨表补值状态、电子数奇偶分层报告误差，
  并定量展示引入 $R\ln g_{0,\mathrm{parity}}$ 前后熵残差的消减。
* **M11**：多种子四模式注入位置消融（含调优版输出层 ``lnq_head_tuned``），附 95% CI，
  并用实测 ``b(x) - F(x)`` 伪偏移分布直接验证式 (15)。
* **M10**：把原“因果层”规范为“跨段条件斜率稳定性与基于物理基线的敏感性分解”，并与
  Permutation Importance、ICE/PDP 方差、Sobol 一阶敏感性指数同台对照。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import ablation, baselines, config as C, data_loader, evaluator
from . import feature_builder, lnq_layer, model_zoo, nested_cv, residual
from . import statistical_thermo, weighted
from . import trainer as T
from .data_splitter import (group_kfold, molecule_holdout_three_way,
                            temperature_train_val_test)

BENCH_DIR = C.OUT_SPLIT3 / "public_benchmarks"
CURVE_4 = ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)")
FORM_3 = ("fH", "fG", "logKf")


_MTTCNN_CUDA_LOGGED = False


# ------------------------------------------------------------------ 辅助：PyTorch MT-TCNN（对标 Hammad 2025）
def _fit_predict_mttcnn(X_tr: np.ndarray, y_tr_4: np.ndarray, b_tr_4: np.ndarray,
                        T_tr: np.ndarray, X_te: np.ndarray, b_te_4: np.ndarray,
                        T_te: np.ndarray, seed: int = 42,
                        epochs: int = 260, lam_cons: float = 0.25) -> np.ndarray:
    """多输出热力学一致神经网络（Hammad & Mondal, J. Cheminform. 2025 风格）。

    同步预测 4 条曲线的残差 ``(ΔCp, ΔS, ΔΦ, ΔH)``，在加权 MSE 之外显式施加
    热力学恒等式一致性惩罚：``S_hat - (Φ_hat + 1000 * ΔH_hat / T) = 0``。
    """
    global _MTTCNN_CUDA_LOGGED
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda and not _MTTCNN_CUDA_LOGGED:
        print(f"[MT-TCNN] torch.cuda.is_available()={use_cuda}, GPU={torch.cuda.get_device_name(0)}", flush=True)
        _MTTCNN_CUDA_LOGGED = True
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    scaler = StandardScaler().fit(X_tr)
    Xtr_s = scaler.transform(X_tr).astype(np.float32)
    Xte_s = scaler.transform(X_te).astype(np.float32)

    r_tr = (y_tr_4 - b_tr_4).astype(np.float32)
    r_mu = r_tr.mean(axis=0)
    r_sd = np.maximum(r_tr.std(axis=0), 1e-4)
    r_tr_s = (r_tr - r_mu) / r_sd

    class _Net(nn.Module):
        def __init__(self, d_in: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, 128), nn.SiLU(),
                nn.Linear(128, 64), nn.SiLU(),
                nn.Linear(64, 4),
            )

        def forward(self, x):
            return self.net(x)

    net = _Net(Xtr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    xt = torch.from_numpy(Xtr_s).to(device)
    yt = torch.from_numpy(r_tr_s).to(device)
    bt = torch.from_numpy(b_tr_4.astype(np.float32)).to(device)
    tt = torch.from_numpy(T_tr.astype(np.float32)).to(device)
    rmu_t = torch.from_numpy(r_mu.astype(np.float32)).to(device)
    rsd_t = torch.from_numpy(r_sd.astype(np.float32)).to(device)

    n = len(xt)
    bs = 128
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            pred_s = net(xt[idx])
            loss_mse = torch.mean((pred_s - yt[idx]) ** 2)
            # 还原到物理尺度施加恒等式一致性惩罚: S - (Phi + 1000*H/T) = 0
            pred_phys = bt[idx] + pred_s * rsd_t + rmu_t
            cons = pred_phys[:, 1] - (pred_phys[:, 2] + 1000.0 * pred_phys[:, 3] / tt[idx])
            loss_cons = torch.mean((cons / 10.0) ** 2)
            loss = loss_mse + lam_cons * loss_cons
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        xte_t = torch.from_numpy(Xte_s).to(device)
        p_s = net(xte_t).detach().cpu().numpy()
    return b_te_4 + p_s * r_sd + r_mu


# ------------------------------------------------------------------ 辅助：经典原子化能/元素线性模型
def _fit_predict_atomization_linear(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray,
                                    target: str, include_d0: bool = True) -> np.ndarray:
    """生成焓/生成自由能经典线性基准：元素化学计量 + D0（原子化能循环代理）+ RRHO 热修正。"""
    z = baselines.element_matrix(df).to_numpy(float)
    T_arr = df["T/K"].to_numpy(float)
    h_rrho = df["H_rrho"].to_numpy(float)
    s_rrho = df["s_harmonic"].to_numpy(float)
    # 分子级特征（含温度热修正项）
    cols_tr = [z[tr], (z[tr] * (T_arr[tr, None] - 298.0) / 1000.0),
               h_rrho[tr, None], (s_rrho[tr] * T_arr[tr] / 1000.0)[:, None]]
    cols_te = [z[te], (z[te] * (T_arr[te, None] - 298.0) / 1000.0),
               h_rrho[te, None], (s_rrho[te] * T_arr[te] / 1000.0)[:, None]]
    if include_d0:
        d0 = df["D0/eV"].to_numpy(float) * 96.485
        de = df["De/eV"].to_numpy(float) * 96.485
        cols_tr += [d0[tr, None], de[tr, None]]
        cols_te += [d0[te, None], de[te, None]]
    A_tr = np.hstack(cols_tr)
    A_te = np.hstack(cols_te)
    reg = Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    reg.fit(A_tr, df[target].to_numpy(float)[tr])
    return np.asarray(reg.predict(A_te), float)


# ------------------------------------------------------------------ 辅助：Stacking 集成（对标 Bounaceur 2026）
def _fit_predict_stacking(df: pd.DataFrame, X: pd.DataFrame, tr: np.ndarray,
                          te: np.ndarray, target: str, seed: int) -> np.ndarray:
    """堆叠集成（Bounaceur et al. 2026 风格）：RF + HGB + XGB + NN 折内 OOF 堆叠。"""
    b_col = C.RESIDUAL_BASELINE.get(target)
    y = df[target].to_numpy(float)
    mol_tr = df["molecule"].to_numpy()[tr]
    base_names = ("random_forest", "gradient_boosting", "xgboost", "neural_network")

    # 3 折内层分组 OOF 生成元特征
    oof_meta = np.zeros((len(tr), len(base_names)), dtype=float)
    for k, (itr, iva) in enumerate(group_kfold(mol_tr, n_splits=3, shuffle=True, seed=seed)):
        tr_k, va_k = tr[itr], tr[iva]
        X_ik, X_vk = T._prepare_fold(df, X, tr_k, va_k, b_col)
        for j, name in enumerate(base_names):
            _, p_v = T._fit_predict(name, X_ik, y[tr_k], X_vk, seed + k, baseline_col=b_col)
            oof_meta[iva, j] = p_v

    # 在完整 tr 上重拟合基学习器并在 te 预测
    X_tr, X_te = T._prepare_fold(df, X, tr, te, b_col)
    te_meta = np.zeros((len(te), len(base_names)), dtype=float)
    for j, name in enumerate(base_names):
        _, p_t = T._fit_predict(name, X_tr, y[tr], X_te, seed, baseline_col=b_col)
        te_meta[:, j] = p_t

    meta = Ridge(alpha=10.0)
    meta.fit(oof_meta, y[tr])
    return np.asarray(meta.predict(te_meta), float)


# ------------------------------------------------------------------ 1. M8 公开/经典方法同口径对比（表 ★T-D）
def run_public_methods_benchmark(df: pd.DataFrame | None = None,
                                 n_folds: int = 5,
                                 n_repeats: int = 3,
                                 seed: int = C.RANDOM_STATE,
                                 out_dir: Path | None = None,
                                 verbose: bool = True) -> dict:
    """在完全相同的整分子留出划分（默认 3 次重复 × 5 折）下比较公开/经典方法与 2×2 信息集/模型析因对照（回应 M8 / N8）。"""
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns or "cp_anharm" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X_raw, cols_raw = feature_builder.build_matrix(df)
    cols_noleak = [c for c in cols_raw if c not in ("D0/eV", "De/eV")]
    # Ridge/Lasso 额外接入 RRHO 描述符（按审稿意见 M8.3: Ridge/Lasso 用 RRHO 描述符; N8 同步用于 2×2 析因 XGB）
    rrho_desc_cols = [c for c in (
        list(cols_raw) + ["ln_T", "theta_v1_over_T", "theta_v2_over_T", "theta_v3_over_T",
                          "theta_rot_over_T", "is_linear", "cp_harmonic", "s_harmonic",
                          "H_rrho", "phi_rrho", "is_odd_electron"]
    ) if c in df.columns]
    X_rrho = df[rrho_desc_cols].astype(float).replace([np.inf, -np.inf], np.nan)

    out = Path(out_dir or (BENCH_DIR / "public_methods"))
    out.mkdir(parents=True, exist_ok=True)

    mol_all = df["molecule"].to_numpy()
    temp_all = df["T/K"].to_numpy(float)
    rep_seeds = [seed + r * 17 for r in range(n_repeats)]

    pred_parts: list[pd.DataFrame] = []

    def _add(method: str, category: str, target: str, rep_idx: int, fold_id: int,
             te_idx: np.ndarray, p: np.ndarray):
        y = df[target].to_numpy(float)[te_idx]
        pred_parts.append(pd.DataFrame({
            "method": method, "category": category, "target": target,
            "repeat": rep_idx, "fold": fold_id, "molecule": mol_all[te_idx],
            "T/K": temp_all[te_idx], "y_true": y, "y_pred": p,
            "residual": p - y,
        }))

    for rep_idx, rep_seed in enumerate(rep_seeds):
        folds = list(group_kfold(mol_all, n_splits=n_folds, shuffle=True, seed=rep_seed))
        for fold_id, (tr_o, te_o) in enumerate(folds):
            f_seed = rep_seed + fold_id
            if verbose:
                print(f"[public_bench] rep {rep_idx+1}/{n_repeats} fold {fold_id+1}/{n_folds}", flush=True)

            # ---- 1) 物理基线（零训练，曲线目标）
            phys_map = {
                "RRHO (g0=1)": ("physical", {"Cp": "cp_harmonic", "S": "s_harmonic",
                                             "-[G-H(Tr)]/T": "phi_rrho", "H-H(Tr)": "H_rrho"}),
                "RRHO + parity g0": ("physical", {"Cp": "cp_harmonic", "S": "s_harmonic_parity",
                                                  "-[G-H(Tr)]/T": "phi_rrho_parity", "H-H(Tr)": "H_rrho"}),
                "RRHO + 1st-anharm": ("physical", {"Cp": "cp_anharm", "S": "s_anharm",
                                                   "-[G-H(Tr)]/T": "phi_anharm", "H-H(Tr)": "H_anharm"}),
            }
            for mname, (cat, cmap) in phys_map.items():
                for tgt, col in cmap.items():
                    _add(mname, cat, tgt, rep_idx, fold_id, te_o, df[col].to_numpy(float)[te_o])

            # ---- 2) 生成量经典法（仅训练集拟合元素锚/原子化能，零泄漏）
            z_df = baselines.element_matrix(df)
            zt = z_df.to_numpy(float)
            ah = baselines._fit_element_anchor(df, tr_o, z_df, "fH")
            ag = baselines._fit_element_anchor(df, tr_o, z_df, "fG")
            inc = baselines._fit_element_increments(df, tr_o, z_df)
            corr = np.zeros(len(df), float)
            for tv, ev in inc.items():
                mk = np.isclose(temp_all, tv)
                corr[mk] = zt[mk] @ ev
            fh_elem = (zt @ ah) + df["H_rrho"].to_numpy(float) - corr
            fg_elem = np.full(len(df), np.nan)
            lgk_elem = np.full(len(df), np.nan)
            ag_vec = zt @ ag
            for m_name, ix in df.groupby("molecule").groups.items():
                ix = np.asarray(ix)
                order = ix[np.argsort(temp_all[ix])]
                g = baselines._gibbs_from_h(temp_all[order], fh_elem[order], float(ag_vec[order[0]]))
                fg_elem[order] = g
                lgk_elem[order] = -1000.0 * g / (C.R_GAS * temp_all[order] * np.log(10.0))
            _add("RRHO + Elem-Anchor (L0_elem)", "classical_thermo", "fH", rep_idx, fold_id, te_o, fh_elem[te_o])
            _add("RRHO + Elem-Anchor (L0_elem)", "classical_thermo", "fG", rep_idx, fold_id, te_o, fg_elem[te_o])
            _add("RRHO + Elem-Anchor (L0_elem)", "classical_thermo", "logKf", rep_idx, fold_id, te_o, lgk_elem[te_o])

            for tgt in FORM_3:
                ok = np.isfinite(df[tgt].to_numpy(float))
                tr_a, te_a = tr_o[ok[tr_o]], te_o[ok[te_o]]
                p_atom = _fit_predict_atomization_linear(df, tr_a, te_a, tgt, include_d0=True)
                _add("Atomization-Linear (Elem+D0)", "classical_thermo", tgt, rep_idx, fold_id, te_a, p_atom)

            # ---- 3) 常规 ML + N8 2×2 析因（信息集: 23D vs 34D RRHO × 模型: Ridge vs XGB）
            fill_rrho = X_rrho.iloc[tr_o].median(numeric_only=True)
            fill_raw = feature_builder.train_fill(df, tr_o)
            Xtr_r = X_raw.iloc[tr_o].fillna(fill_raw)
            Xte_r = X_raw.iloc[te_o].fillna(fill_raw)

            for tgt in C.TARGET_ORDER:
                b_col = C.RESIDUAL_BASELINE.get(tgt)
                y = df[tgt].to_numpy(float)
                ok = np.isfinite(y)
                tr_a, te_a = tr_o[ok[tr_o]], te_o[ok[te_o]]
                b_tr = df[b_col].to_numpy(float)[tr_a] if b_col else np.zeros(len(tr_a))
                b_te = df[b_col].to_numpy(float)[te_a] if b_col else np.zeros(len(te_a))

                Xtr_d_a = X_rrho.iloc[tr_a].fillna(fill_rrho).to_numpy(float)
                Xte_d_a = X_rrho.iloc[te_a].fillna(fill_rrho).to_numpy(float)
                Xtr_raw_np = X_raw.iloc[tr_a].fillna(fill_raw).to_numpy(float)
                Xte_raw_np = X_raw.iloc[te_a].fillna(fill_raw).to_numpy(float)

                # Ridge (23D raw) - N8 2×2 factorial arm (23D + Ridge)
                m_ridge23 = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))])
                m_ridge23.fit(Xtr_raw_np, y[tr_a] - b_tr)
                _add("Ridge (23D raw)", "classical_ml", tgt, rep_idx, fold_id, te_a,
                     b_te + m_ridge23.predict(Xte_raw_np))

                # Ridge (RRHO descriptors, 34D)
                m_ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))])
                m_ridge.fit(Xtr_d_a, y[tr_a] - b_tr)
                _add("Ridge (RRHO desc)", "classical_ml", tgt, rep_idx, fold_id, te_a,
                     b_te + m_ridge.predict(Xte_d_a))

                # Lasso (RRHO descriptors, 34D)
                m_lasso = Pipeline([("sc", StandardScaler()),
                                    ("m", Lasso(alpha=0.1, max_iter=5000))])
                m_lasso.fit(Xtr_d_a, y[tr_a] - b_tr)
                _add("Lasso (RRHO desc)", "classical_ml", tgt, rep_idx, fold_id, te_a,
                     b_te + m_lasso.predict(Xte_d_a))

                # Δ-ML XGB (34D RRHO desc) - N8 2×2 factorial arm (34D + XGB)
                est_xgb34 = model_zoo.make("xgboost", Xtr_d_a.shape[1], seed=f_seed)
                est_xgb34.fit(Xtr_d_a, y[tr_a] - b_tr)
                _add("Δ-ML XGB (34D RRHO desc)", "this_work_ablation", tgt, rep_idx, fold_id, te_a,
                     b_te + np.asarray(est_xgb34.predict(Xte_d_a), float))

                # KRR (RBF, 子采样至 2500 行避免 O(n^3) 内存爆炸，公开披露)
                rng_k = np.random.default_rng(f_seed)
                cap = min(2500, len(tr_a))
                pick = np.sort(rng_k.choice(len(tr_a), cap, replace=False))
                krr = Pipeline([("sc", StandardScaler()),
                                ("m", KernelRidge(kernel="rbf", alpha=0.05, gamma=0.04))])
                krr.fit(Xtr_raw_np[pick], y[tr_a[pick]] - b_tr[pick])
                _add("KRR (RBF, n<=2500)", "classical_ml", tgt, rep_idx, fold_id, te_a,
                     b_te + krr.predict(Xte_raw_np))

                # GPR (RBF, 同 model_zoo Subsample cap=2500)
                Xtr_b, Xte_b = T._prepare_fold(df, X_raw, tr_a, te_a, b_col)
                _, p_gpr = T._fit_predict("gaussian_process", Xtr_b, y[tr_a], Xte_b,
                                          f_seed, baseline_col=b_col)
                _add("GPR (RBF, n<=2500)", "classical_ml", tgt, rep_idx, fold_id, te_a, p_gpr)

                # ---- 4) 已发表方法复现：Stacking-Ens (Bounaceur 2026 style)
                p_stk = _fit_predict_stacking(df, X_raw, tr_a, te_a, tgt, f_seed)
                _add("Stacking-Ens (Bounaceur-style)", "published_ml", tgt, rep_idx, fold_id, te_a, p_stk)

                # 本文 4 个主模型（同一 3×5 折基线对齐）
                for main_m in ("random_forest", "gradient_boosting", "xgboost", "neural_network"):
                    _, p_m = T._fit_predict(main_m, Xtr_b, y[tr_a], Xte_b, f_seed, baseline_col=b_col)
                    _add(f"Δ-ML {C.MODEL_SHORT[main_m]}", "this_work", tgt, rep_idx, fold_id, te_a, p_m)

                # N2 无 D0/De 对照：生成量目标 21D 无 D0/De XGBoost
                if tgt in FORM_3:
                    Xtr_nl, Xte_nl = T._prepare_fold(df, X_raw[cols_noleak], tr_a, te_a, b_col)
                    _, p_nl = T._fit_predict("xgboost", Xtr_nl, y[tr_a], Xte_nl, f_seed, baseline_col=b_col)
                    _add("Δ-ML XGB (21D no-D0/De)", "this_work_noleak", tgt, rep_idx, fold_id, te_a, p_nl)

            # ---- 4b) 已发表方法复现：MT-TCNN (Hammad 2025 style，4 条曲线联合热力学一致网络)
            y_tr_4 = df.iloc[tr_o][list(CURVE_4)].to_numpy(float)
            b_tr_4 = df.iloc[tr_o][["cp_harmonic", "s_harmonic", "phi_rrho", "H_rrho"]].to_numpy(float)
            b_te_4 = df.iloc[te_o][["cp_harmonic", "s_harmonic", "phi_rrho", "H_rrho"]].to_numpy(float)
            p_tc = _fit_predict_mttcnn(
                Xtr_r.to_numpy(float), y_tr_4, b_tr_4, temp_all[tr_o],
                Xte_r.to_numpy(float), b_te_4, temp_all[te_o], seed=f_seed)
            for j, tgt in enumerate(CURVE_4):
                _add("MT-TCNN (Hammad-style)", "published_ml", tgt, rep_idx, fold_id, te_o, p_tc[:, j])

    preds = pd.concat(pred_parts, ignore_index=True)
    # 汇总表：RMSE / MAE / R² + 分子聚类 bootstrap 95% CI + 跨 repeat 均值与 SD
    rows = []
    for (method, cat, tgt), g in preds.groupby(["method", "category", "target"], sort=False):
        r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(g, "rmse", n_boot=1000, seed=42)
        m_pt, m_lo, m_hi = nested_cv.cluster_bootstrap_ci(g, "mae", n_boot=1000, seed=43)
        r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(g, "r2", n_boot=1000, seed=44)
        rep_rmses = [
            float(np.sqrt(np.mean(gr["residual"].to_numpy(float) ** 2)))
            for _, gr in g.groupby("repeat")
        ]
        rows.append(dict(
            category=cat, method=method, target=tgt, unit=C.TARGETS[tgt]["unit"],
            n=len(g), n_repeats=n_repeats,
            rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
            rmse_rep_mean=float(np.mean(rep_rmses)),
            rmse_rep_sd=float(np.std(rep_rmses, ddof=1)) if len(rep_rmses) > 1 else 0.0,
            mae=m_pt, mae_ci_lo=m_lo, mae_ci_hi=m_hi,
            r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
        ))
    summary = pd.DataFrame(rows)
    # 计算 MT-TCNN vs 独立模型 的热力学恒等式闭合残差
    tc_sub = preds[preds["method"] == "MT-TCNN (Hammad-style)"]
    xgb_sub = preds[preds["method"] == "Δ-ML XGB"]
    cons_rows = []
    for label, sub in (("MT-TCNN (Hammad-style)", tc_sub), ("Δ-ML XGB (independent)", xgb_sub)):
        piv = sub.pivot_table(index=["molecule", "T/K"], columns="target", values="y_pred")
        if {"S", "-[G-H(Tr)]/T", "H-H(Tr)"}.issubset(piv.columns):
            T_idx = piv.index.get_level_values("T/K").to_numpy(float)
            res = piv["S"].to_numpy(float) - (
                piv["-[G-H(Tr)]/T"].to_numpy(float) + 1000.0 * piv["H-H(Tr)"].to_numpy(float) / T_idx)
            cons_rows.append(dict(method=label,
                                  phi_closure_rmse=float(np.sqrt(np.mean(res ** 2))),
                                  phi_closure_mae=float(np.mean(np.abs(res))),
                                  phi_closure_max=float(np.max(np.abs(res)))))
    cons_df = pd.DataFrame(cons_rows)

    preds.to_csv(out / "public_methods_oof_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "public_methods_summary.csv", index=False, encoding="utf-8-sig")
    cons_df.to_csv(out / "thermodynamic_consistency_compare.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[public_bench] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(summary=summary, preds=preds, consistency=cons_df)


# ------------------------------------------------------------------ 2. M3 泄漏消融 + CN2 去重 + M2 分层（★T-G / F-J）
def run_leakage_and_curation_ablations(df: pd.DataFrame | None = None,
                                       oof_nested: pd.DataFrame | None = None,
                                       n_repeats: int = 3,
                                       n_folds: int = 5,
                                       seed: int = C.RANDOM_STATE,
                                       out_dir: Path | None = None,
                                       verbose: bool = True) -> dict:
    """回应 M3（De/D0 泄漏消融、CN2 去重、g0 奇偶修复）与 M2（光谱精密 vs 估计型分层误差）。"""
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    out = Path(out_dir or (BENCH_DIR / "leakage_curation"))
    out.mkdir(parents=True, exist_ok=True)

    # ---- A) 特征去除消融（表 ★T-G：去掉 De/D0、EleX、M 与联合）
    drop_specs = {
        "full_23d": [],
        "drop_De_D0": ["De/eV", "D0/eV"],
        "drop_EleX": ["EleX"],
        "drop_M": ["M"],
        "drop_De_D0_EleX_M": ["De/eV", "D0/eV", "EleX", "M"],
    }
    ab_targets = ("Cp", "S", "fH", "fG", "logKf")
    X_full, all_cols = feature_builder.build_matrix(df)
    mol_all = df["molecule"].to_numpy()

    ab_rows = []
    for rep in range(n_repeats):
        rep_seed = seed + rep * 19
        for fid, (tr, te) in enumerate(group_kfold(mol_all, n_splits=n_folds,
                                                   shuffle=True, seed=rep_seed)):
            for tgt in ab_targets:
                b_col = C.RESIDUAL_BASELINE.get(tgt)
                y = df[tgt].to_numpy(float)
                ok = np.isfinite(y)
                tr_a, te_a = tr[ok[tr]], te[ok[te]]
                fill = feature_builder.train_fill(df, tr_a)
                for spec_name, drop_cols in drop_specs.items():
                    keep = [c for c in all_cols if c not in drop_cols]
                    Xtr = X_full.iloc[tr_a][keep].fillna(fill[keep])
                    Xte = X_full.iloc[te_a][keep].fillna(fill[keep])
                    if b_col:
                        Xtr = residual.attach_baseline(df, Xtr, tr_a, b_col)
                        Xte = residual.attach_baseline(df, Xte, te_a, b_col)
                    _, p = T._fit_predict("xgboost", Xtr, y[tr_a], Xte,
                                          rep_seed + fid, baseline_col=b_col)
                    mm = evaluator.regression_metrics(y[te_a], p)
                    ab_rows.append(dict(
                        repeat=rep, fold=fid, target=tgt, spec=spec_name,
                        n_features=len(keep), rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"],
                    ))
    ab_raw = pd.DataFrame(ab_rows)
    base_ref = (ab_raw[ab_raw["spec"] == "full_23d"]
                .set_index(["repeat", "fold", "target"])[["rmse", "r2"]]
                .rename(columns={"rmse": "rmse_full", "r2": "r2_full"}))
    ab_m = ab_raw.join(base_ref, on=["repeat", "fold", "target"])
    ab_m["delta_rmse"] = ab_m["rmse"] - ab_m["rmse_full"]
    ab_m["delta_r2"] = ab_m["r2"] - ab_m["r2_full"]
    ab_sum = (ab_m.groupby(["target", "spec", "n_features"], as_index=False)
              .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                   delta_rmse_mean=("delta_rmse", "mean"),
                   delta_rmse_sd=("delta_rmse", "std"),
                   delta_rmse_ci95=("delta_rmse", lambda s: float(1.96 * s.std(ddof=1) / np.sqrt(len(s)))),
                   r2_mean=("r2", "mean"), delta_r2_mean=("delta_r2", "mean")))
    ab_raw.to_csv(out / "leakage_ablation_raw.csv", index=False, encoding="utf-8-sig")
    ab_sum.to_csv(out / "leakage_ablation_summary.csv", index=False, encoding="utf-8-sig")

    # ---- B) CN2 / CN2_2 重复输入敏感性检验（M3.4 / N10：5 次重复 × 5 折，排除单次划分方差）
    cn2_raw_rows = []
    for variant, drop_mols in (("all_159", set()),
                               ("drop_CN2_keep_CN2_2", {"CN2"}),
                               ("drop_both_CN2", {"CN2", "CN2_2"})):
        sub_df = df[~df["molecule"].isin(drop_mols)].reset_index(drop=True)
        Xs, _ = feature_builder.build_matrix(sub_df)
        m_sub = sub_df["molecule"].to_numpy()
        for rep_i in range(5):
            r_seed = seed + rep_i * 17
            for tgt in C.TARGET_ORDER:
                b_col = C.RESIDUAL_BASELINE.get(tgt)
                y = sub_df[tgt].to_numpy(float)
                preds_v, trues_v = [], []
                for fid, (tr, te) in enumerate(group_kfold(m_sub, n_splits=5, shuffle=True, seed=r_seed)):
                    ok = np.isfinite(y)
                    tr_a, te_a = tr[ok[tr]], te[ok[te]]
                    Xtr, Xte = T._prepare_fold(sub_df, Xs, tr_a, te_a, b_col)
                    _, p = T._fit_predict("xgboost", Xtr, y[tr_a], Xte, r_seed + fid, baseline_col=b_col)
                    preds_v.append(p)
                    trues_v.append(y[te_a])
                yp = np.concatenate(preds_v)
                yt = np.concatenate(trues_v)
                mm = evaluator.regression_metrics(yt, yp)
                cn2_raw_rows.append(dict(variant=variant, n_molecules=sub_df["molecule"].nunique(),
                                         repeat=rep_i, seed=r_seed, target=tgt,
                                         rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"]))
    cn2_raw_df = pd.DataFrame(cn2_raw_rows)
    cn2_raw_df.to_csv(out / "cn2_dedup_raw_5rep.csv", index=False, encoding="utf-8-sig")
    cn2_df = (cn2_raw_df.groupby(["variant", "n_molecules", "target"], as_index=False, sort=False)
              .agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
                   mae=("mae", "mean"), mae_sd=("mae", "std"), r2=("r2", "mean")))
    cn2_df["rmse_ci95_lo"] = cn2_df["rmse"] - 1.96 * cn2_df["rmse_sd"] / np.sqrt(5.0)
    cn2_df["rmse_ci95_hi"] = cn2_df["rmse"] + 1.96 * cn2_df["rmse_sd"] / np.sqrt(5.0)
    cn2_df.to_csv(out / "cn2_dedup_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---- C) 电子数奇偶 g0 前后对比 + M2 常数来源分层误差（图 F-J 与 M2）
    audit_tbl = data_loader.curation_audit_table(df)
    audit_tbl.to_csv(out / "curation_audit_table.csv", index=False, encoding="utf-8-sig")

    # 1) 物理基线残差 (y - L0) 随温度变化：按奇数电子(开壳层)/偶数电子分组 + g0_parity 修正前后
    res_rows = []
    for odd_val, grp_label in ((0, "even_electron"), (1, "odd_electron_open_shell")):
        sub = df[df["is_odd_electron"] == odd_val]
        for tv, g in sub.groupby("T/K"):
            res_rows.append(dict(
                shell_group=grp_label, T_K=float(tv), n_mol=int(g["molecule"].nunique()),
                dCp_mean=float((g["Cp"] - g["cp_harmonic"]).mean()),
                dCp_rmse=float(np.sqrt(np.mean((g["Cp"] - g["cp_harmonic"]) ** 2))),
                dS_g0eq1_mean=float((g["S"] - g["s_harmonic"]).mean()),
                dS_g0eq1_rmse=float(np.sqrt(np.mean((g["S"] - g["s_harmonic"]) ** 2))),
                dS_parity_mean=float((g["S"] - g["s_harmonic_parity"]).mean()),
                dS_parity_rmse=float(np.sqrt(np.mean((g["S"] - g["s_harmonic_parity"]) ** 2))),
                dPhi_g0eq1_rmse=float(np.sqrt(np.mean((g["-[G-H(Tr)]/T"] - g["phi_rrho"]) ** 2))),
                dPhi_parity_rmse=float(np.sqrt(np.mean((g["-[G-H(Tr)]/T"] - g["phi_rrho_parity"]) ** 2))),
            ))
    shell_T_df = pd.DataFrame(res_rows)
    shell_T_df.to_csv(out / "baseline_residual_vs_T_by_shell.csv", index=False, encoding="utf-8-sig")

    # 2) 用 parity g0 作为残差基线重跑 S 与 Φ 的 5 折 XGBoost，对比 g0=1 基线
    g0_ml_rows = []
    for tgt, col_old, col_new in (("S", "s_harmonic", "s_harmonic_parity"),
                                  ("-[G-H(Tr)]/T", "phi_rrho", "phi_rrho_parity")):
        y = df[tgt].to_numpy(float)
        for mode_label, b_col in (("RRHO (g0=1)", col_old), ("RRHO + parity g0", col_new)):
            ps, ts, ms = [], [], []
            for fid, (tr, te) in enumerate(group_kfold(mol_all, n_splits=5, shuffle=True, seed=seed)):
                Xtr, Xte = T._prepare_fold(df, X_full, tr, te, b_col)
                _, p = T._fit_predict("xgboost", Xtr, y[tr], Xte, seed + fid, baseline_col=b_col)
                ps.append(p)
                ts.append(y[te])
                ms.append(mol_all[te])
            p_all = np.concatenate(ps)
            y_all = np.concatenate(ts)
            m_all = np.concatenate(ms)
            b_all = df[b_col].to_numpy(float)
            odd_map = dict(zip(audit_tbl["molecule"], audit_tbl["is_odd_electron"]))
            odd_mask = np.array([odd_map[m] == 1 for m in m_all])
            for sub_name, mk in (("all_159", np.ones(len(y_all), bool)),
                                 ("odd_43_open_shell", odd_mask),
                                 ("even_116", ~odd_mask)):
                g0_ml_rows.append(dict(
                    target=tgt, baseline_mode=mode_label, subset=sub_name,
                    n_rows=int(mk.sum()),
                    rmse_ml=float(np.sqrt(np.mean((p_all[mk] - y_all[mk]) ** 2))),
                    mae_ml=float(np.mean(np.abs(p_all[mk] - y_all[mk]))),
                    r2_ml=float(evaluator.regression_metrics(y_all[mk], p_all[mk])["r2"]),
                ))
    g0_ml_df = pd.DataFrame(g0_ml_rows)
    g0_ml_df.to_csv(out / "g0_parity_ml_ablation.csv", index=False, encoding="utf-8-sig")

    # 3) M2 分层误差（基于 nested_cv 选模 OOF 预测）：光谱精密 vs 估计型、常数表齐全 vs 补值、奇偶电子
    strat_rows = []
    if oof_nested is None and (nested_cv.NESTED_DIR / "nested_cv_oof_predictions.csv").exists():
        oof_nested = pd.read_csv(nested_cv.NESTED_DIR / "nested_cv_oof_predictions.csv",
                                 encoding="utf-8-sig")
    if oof_nested is not None and not oof_nested.empty:
        sel = oof_nested[oof_nested["model"] == "nested_selected"].merge(
            audit_tbl[["molecule", "constant_provenance", "imputed_de_vs_const_sheet",
                       "imputed_vib_vs_const_sheet", "is_odd_electron",
                       "constant_audit_suspect", "is_linear"]],
            on="molecule", how="left")
        for col_s in ("constant_provenance", "imputed_vib_vs_const_sheet",
                      "is_odd_electron", "constant_audit_suspect", "is_linear"):
            for (tgt, lvl), g in sel.groupby(["target", col_s]):
                r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(g, "rmse", n_boot=500, seed=42)
                m_pt, _, _ = nested_cv.cluster_bootstrap_ci(g, "mae", n_boot=500, seed=43)
                r2_pt, _, _ = nested_cv.cluster_bootstrap_ci(g, "r2", n_boot=500, seed=44)
                strat_rows.append(dict(
                    stratum=col_s, level=str(lvl), target=tgt,
                    n_molecules=int(g["molecule"].nunique()), n_rows=len(g),
                    rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                    mae=m_pt, r2=r2_pt,
                ))
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(out / "m2_stratified_errors.csv", index=False, encoding="utf-8-sig")

    if verbose:
        print(f"[leakage_curation] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(ablation=ab_sum, cn2=cn2_df, audit=audit_tbl,
                shell_T=shell_T_df, g0_ml=g0_ml_df, m2_strat=strat_df)


# ------------------------------------------------------------------ 3. M11 多种子注入消融 + 伪偏移实证
def run_injection_ablation_multi(df: pd.DataFrame | None = None,
                                 seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                                 out_dir: Path | None = None,
                                 verbose: bool = True) -> dict:
    """多种子物理知识注入位置消融（含调优版输出层与式 (15) 伪偏移实证，回应 M11）。

    比较 5 种模式：
    1. ``direct``：直接回归
    2. ``residual``：标签层残差（全部 4 条曲线均用纯解析 RRHO 基线）
    3. ``lnq_head``：输出层配分函数结构层（固定 RF 系数模型）
    4. ``lnq_head_tuned``：输出层配分函数结构层（内层验证调优 GBR/RF 系数模型）
    5. ``both``：输出层 + 标签残差叠加（并记录 ``b - F`` 伪偏移分布以实证检验式 15）
    """
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    df_a, X, cols, M, mcols, _sim = ablation._prepare(df)
    out = Path(out_dir or (C.OUT_SPLIT3 / "ablation_injection"))
    out.mkdir(parents=True, exist_ok=True)

    mol_all = df_a["molecule"].to_numpy()
    T_all = df_a["T/K"].to_numpy(float)

    def _fit_tuned_coeff(df_tr_sub, train_mols, s):
        A = ablation._coeff_labels(df_tr_sub, train_mols)
        fill = M.loc[list(train_mols)].median(numeric_only=True)
        Xm = M.loc[list(train_mols)].fillna(fill)
        # 内层 20% 分子验证在 RF/GBR 多个配置中选系数预测 MSE 最小者
        idx_m = np.arange(len(train_mols))
        im_tr, im_va = train_test_split(idx_m, test_size=0.20, random_state=s)
        cands = [
            RandomForestRegressor(n_estimators=400, max_features=0.5, min_samples_leaf=1, random_state=s, n_jobs=-1),
            RandomForestRegressor(n_estimators=500, max_features=0.35, min_samples_leaf=2, random_state=s, n_jobs=-1),
            MultiOutputRegressor(GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=s)),
            MultiOutputRegressor(GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.03, random_state=s)),
            Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))]),
        ]
        best_c, best_loss = cands[0], np.inf
        for c in cands:
            c.fit(Xm.iloc[im_tr], A[im_tr])
            loss = float(np.mean((c.predict(Xm.iloc[im_va]) - A[im_va]) ** 2))
            if np.isfinite(loss) and loss < best_loss:
                best_loss = loss
                best_c = c
        best_c.fit(Xm, A)
        return best_c, fill

    rows = []
    pseudo_rows = []

    # ---- A) molecule3 × 5 seeds（每次独立整分子划分，消除单种子偶然性）
    for s in seeds:
        tr, va, te = molecule_holdout_three_way(mol_all, seed=s)
        fit_idx = np.sort(np.concatenate([tr, va]))
        df_tr, df_te = df_a.iloc[fit_idx], df_a.iloc[te]
        fill_X = feature_builder.train_fill(df_a, fit_idx)
        Xtr = X.iloc[fit_idx].fillna(fill_X)
        Xte = X.iloc[te].fillna(fill_X)
        w = weighted.uniform_weights(len(fit_idx))

        mode_preds = {}
        for mode in ("direct", "residual"):
            mode_preds[mode] = ablation._point_mode(mode, df_a, Xtr, Xte, df_te, fit_idx, w, s)
        for mode in ("lnq_head", "both"):
            mode_preds[mode] = ablation._lnq_mode(mode, df_a, X, df_tr, df_te, fit_idx, te, M, mcols, s)
        # 调优输出层
        c_est, c_fill = _fit_tuned_coeff(df_tr, pd.unique(df_tr["molecule"]), s)
        lnq_tuned = ablation._lnq_curves(df_te, c_est, M, c_fill, mcols, grid_df=df_a)
        mode_preds["lnq_head_tuned"] = ablation._attach_truth(lnq_tuned, df_te)

        # 式 (15) 伪偏移实证（seed=42）：比较 |y - b| vs |b - F| vs |y - F|
        if s == seeds[0]:
            lnq_p = mode_preds["lnq_head"]
            b_cols = ablation.CURVE_BASELINE
            for tgt in CURVE_4:
                g = lnq_p[lnq_p["target"] == tgt].merge(
                    df_a[["row_id", b_cols[tgt]]], on="row_id", how="left")
                y_v = g["y_true"].to_numpy(float)
                b_v = g[b_cols[tgt]].to_numpy(float)
                f_v = g["y_pred"].to_numpy(float)
                pseudo_rows.append(pd.DataFrame({
                    "protocol": "molecule3", "target": tgt,
                    "molecule": g["molecule"].to_numpy(), "T/K": g["T/K"].to_numpy(float),
                    "y_minus_b": y_v - b_v,
                    "b_minus_F": b_v - f_v,
                    "y_minus_F": y_v - f_v,
                }))

        for mode, p in mode_preds.items():
            for tgt in CURVE_4:
                g = p[p["target"] == tgt]
                mm = evaluator.regression_metrics(g["y_true"].to_numpy(float),
                                                  g["y_pred"].to_numpy(float))
                rows.append(dict(protocol="molecule3", seed=s, mode=mode,
                                 target=tgt, n=len(g), rmse=mm["rmse"],
                                 mae=mm["mae"], r2=mm["r2"]))

    # ---- B) temperature3：同时跑 strict <3000 K 与 refit <5000 K × 5 seeds
    tr_t, va_t, te_t = temperature_train_val_test(T_all)
    trva_t = np.sort(np.concatenate([tr_t, va_t]))
    for reg_name, fit_idx in (("temperature3_strict3000", tr_t),
                              ("temperature3_refit5000", trva_t)):
        for s in seeds:
            df_tr, df_te = df_a.iloc[fit_idx], df_a.iloc[te_t]
            fill_X = feature_builder.train_fill(df_a, fit_idx)
            Xtr = X.iloc[fit_idx].fillna(fill_X)
            Xte = X.iloc[te_t].fillna(fill_X)
            w = weighted.uniform_weights(len(fit_idx))

            mode_preds = {}
            for mode in ("direct", "residual"):
                mode_preds[mode] = ablation._point_mode(mode, df_a, Xtr, Xte, df_te, fit_idx, w, s)
            for mode in ("lnq_head", "both"):
                mode_preds[mode] = ablation._lnq_mode(mode, df_a, X, df_tr, df_te, fit_idx, te_t, M, mcols, s)
            c_est, c_fill = _fit_tuned_coeff(df_tr, pd.unique(df_tr["molecule"]), s)
            lnq_tuned = ablation._lnq_curves(df_te, c_est, M, c_fill, mcols, grid_df=df_a)
            mode_preds["lnq_head_tuned"] = ablation._attach_truth(lnq_tuned, df_te)

            if s == seeds[0] and reg_name == "temperature3_strict3000":
                lnq_p = mode_preds["lnq_head"]
                b_cols = ablation.CURVE_BASELINE
                for tgt in CURVE_4:
                    g = lnq_p[lnq_p["target"] == tgt].merge(
                        df_a[["row_id", b_cols[tgt]]], on="row_id", how="left")
                    y_v = g["y_true"].to_numpy(float)
                    b_v = g[b_cols[tgt]].to_numpy(float)
                    f_v = g["y_pred"].to_numpy(float)
                    pseudo_rows.append(pd.DataFrame({
                        "protocol": reg_name, "target": tgt,
                        "molecule": g["molecule"].to_numpy(), "T/K": g["T/K"].to_numpy(float),
                        "y_minus_b": y_v - b_v,
                        "b_minus_F": b_v - f_v,
                        "y_minus_F": y_v - f_v,
                    }))

            for mode, p in mode_preds.items():
                for tgt in CURVE_4:
                    g = p[p["target"] == tgt]
                    mm = evaluator.regression_metrics(g["y_true"].to_numpy(float),
                                                      g["y_pred"].to_numpy(float))
                    rows.append(dict(protocol=reg_name, seed=s, mode=mode,
                                     target=tgt, n=len(g), rmse=mm["rmse"],
                                     mae=mm["mae"], r2=mm["r2"]))

    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["protocol", "target", "mode"], as_index=False)
           .agg(n_seeds=("seed", "nunique"),
                rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                rmse_ci95=("rmse", lambda s: float(1.96 * s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0),
                mae_mean=("mae", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std")))
    pseudo_df = pd.concat(pseudo_rows, ignore_index=True) if pseudo_rows else pd.DataFrame()
    pseudo_sum = (pseudo_df.groupby(["protocol", "target"], as_index=False)
                  .agg(sd_y_minus_b=("y_minus_b", "std"),
                       sd_b_minus_F=("b_minus_F", "std"),
                       sd_y_minus_F=("y_minus_F", "std"),
                       rms_b_minus_F=("b_minus_F", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                       rms_y_minus_b=("y_minus_b", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                       corr_yb_bf=("y_minus_b", lambda s: np.nan)))
    for i, r in pseudo_sum.iterrows():
        sub = pseudo_df[(pseudo_df["protocol"] == r["protocol"]) & (pseudo_df["target"] == r["target"])]
        if len(sub) > 2:
            pseudo_sum.loc[i, "corr_yb_bf"] = float(np.corrcoef(sub["y_minus_b"], sub["b_minus_F"])[0, 1])

    raw.to_csv(out / "injection_multi_raw.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(out / "injection_multi_summary.csv", index=False, encoding="utf-8-sig")
    pseudo_df.to_csv(out / "pseudo_offset_distribution.csv", index=False, encoding="utf-8-sig")
    pseudo_sum.to_csv(out / "pseudo_offset_summary.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[injection_multi] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(raw=raw, summary=agg, pseudo=pseudo_df, pseudo_summary=pseudo_sum)


# ------------------------------------------------------------------ 4. M10 敏感性分解与已有可解释性方法对照
def run_sensitivity_comparison(df: pd.DataFrame | None = None,
                               seed: int = C.RANDOM_STATE,
                               out_dir: Path | None = None,
                               verbose: bool = True) -> dict:
    """回应 M10：将“物理基线敏感性分解”与 Permutation、ICE/PDP、Sobol 一阶敏感性对照，
    并统一修正为一致的 3 个测试分子、覆盖全部 4 条 b+g 解析曲线。
    """
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    out = Path(out_dir or (BENCH_DIR / "sensitivity_compare"))
    out.mkdir(parents=True, exist_ok=True)

    mol_all = df["molecule"].to_numpy()
    tr, va, te = molecule_holdout_three_way(mol_all, seed=seed)
    trva = np.sort(np.concatenate([tr, va]))
    test_mols = sorted(pd.unique(mol_all[te]))
    # 固定一致的 3 个测试分子（消除此前 3 vs 4 分子的矛盾）
    chosen_mols = [m for m in ("BaBr2", "MoBr2", "BO2") if m in test_mols]
    for m in test_mols:
        if len(chosen_mols) >= 3:
            break
        if m not in chosen_mols:
            chosen_mols.append(m)
    chosen_mols = chosen_mols[:3]

    comp_rows = []
    decomp_rows = []

    for tgt in CURVE_4:
        b_col = C.RESIDUAL_BASELINE[tgt]
        y = df[tgt].to_numpy(float)
        Xtr, Xte = T._prepare_fold(df, X, trva, te, b_col)
        est, p_base = T._fit_predict("xgboost", Xtr, y[trva], Xte, seed, baseline_col=b_col)
        rmse_base = float(np.sqrt(np.mean((p_base - y[te]) ** 2)))
        var_y = float(np.var(p_base))

        # 1) Permutation importance（RMSE 增量，5 次重复）
        rng = np.random.default_rng(seed)
        perm_imp = {}
        for c in cols:
            deltas = []
            for _ in range(5):
                Xp = Xte.copy()
                Xp[c] = rng.permutation(Xp[c].to_numpy())
                # 注意：permutation 打乱的是模型输入 X，但完整预测需同步重算物理基线或固定基线；
                # 这里在完整模型 y_hat = b(X_perm) + g(X_perm) 上衡量总预测扰动
                df_p = df.iloc[te].copy()
                df_p[c] = Xp[c].to_numpy()
                b_p = statistical_thermo.build_physics_features(df_p)[b_col].to_numpy(float)
                Xp[b_col] = b_p
                pp = np.asarray(est.predict(Xp), float)
                deltas.append(float(np.sqrt(np.mean((pp - y[te]) ** 2)) - rmse_base))
            perm_imp[c] = float(np.mean(deltas))

        # 2) PDP / ICE 敏感性（沿特征 9 个分位网格扫描，计算 PDP 曲线标准差与 ICE 平均标准差）
        pdp_sd = {}
        ice_sd = {}
        sub_te_idx = te[::max(1, len(te) // 180)]
        df_sub = df.iloc[sub_te_idx].reset_index(drop=True)
        X_sub_base = X.iloc[sub_te_idx].fillna(feature_builder.train_fill(df, trva)).reset_index(drop=True)
        for c in cols:
            qgrid = np.unique(np.quantile(df[c].to_numpy(float)[trva], np.linspace(0.05, 0.95, 9)))
            if len(qgrid) < 2:
                pdp_sd[c] = 0.0
                ice_sd[c] = 0.0
                continue
            mat = np.zeros((len(df_sub), len(qgrid)), float)
            for j, qv in enumerate(qgrid):
                df_q = df_sub.copy()
                df_q[c] = qv
                b_q = statistical_thermo.build_physics_features(df_q)[b_col].to_numpy(float)
                Xq = X_sub_base.copy()
                Xq[c] = qv
                Xq[b_col] = b_q
                mat[:, j] = np.asarray(est.predict(Xq), float)
            pdp_sd[c] = float(np.std(mat.mean(axis=0)))
            ice_sd[c] = float(np.mean(np.std(mat, axis=1)))

        # 3) Sobol 一阶方差敏感性（Saltelli Jansen/V(E[Y|X_j])/V(Y) 近似，以 PDP 方差占总预测方差比）
        sobol_s1 = {c: (pdp_sd[c] ** 2) / var_y if var_y > 0 else 0.0 for c in cols}

        # 4) 本文基于物理基线的敏感性分解（±10% 单列微扰，3 个一致测试分子，分拆 Δb 与 Δg）
        df_3 = df[df["molecule"].isin(chosen_mols)].sort_values(["molecule", "T/K"]).reset_index(drop=True)
        X_3 = X.loc[df[df["molecule"].isin(chosen_mols)].sort_values(["molecule", "T/K"]).index].reset_index(drop=True)
        b_3 = statistical_thermo.build_physics_features(df_3)[b_col].to_numpy(float)
        g_3 = np.asarray(est.estimator_.predict(X_3), float)
        for c in cols:
            db_list, dg_list, tot_list = [], [], []
            for d in (-0.10, 0.10):
                df_cf = df_3.copy()
                df_cf[c] = df_cf[c].astype(float) * (1.0 + d)
                try:
                    b_cf = statistical_thermo.build_physics_features(df_cf)[b_col].to_numpy(float)
                except Exception:
                    b_cf = b_3.copy()
                X_cf = X_3.copy()
                X_cf[c] = df_cf[c].to_numpy(float)
                g_cf = np.asarray(est.estimator_.predict(X_cf), float)
                db = np.abs(b_cf - b_3)
                dg = np.abs(g_cf - g_3)
                db_list.append(float(np.mean(db)))
                dg_list.append(float(np.mean(dg)))
                tot_list.append(float(np.mean(np.abs((b_cf + g_cf) - (b_3 + g_3)))))
            mdb = float(np.mean(db_list))
            mdg = float(np.mean(dg_list))
            mtot = float(np.mean(tot_list))
            rho = mdb / (mdb + mdg) if (mdb + mdg) > 1e-12 else 0.0
            decomp_rows.append(dict(
                target=tgt, feature=c, n_molecules=len(chosen_mols),
                molecules=",".join(chosen_mols),
                mean_abs_db=mdb, mean_abs_dg=mdg, mean_abs_total=mtot,
                phys_channel_share=rho,
                is_phys_zero_channel=(mdb <= 1e-12),
            ))
            comp_rows.append(dict(
                target=tgt, feature=c,
                perm_delta_rmse=perm_imp[c],
                pdp_sd=pdp_sd[c],
                ice_sd=ice_sd[c],
                sobol_s1_approx=sobol_s1[c],
                decomp_total_10pct=mtot,
                decomp_phys_db=mdb,
                decomp_resid_dg=mdg,
                phys_channel_share=rho,
            ))

    comp_df = pd.DataFrame(comp_rows)
    decomp_df = pd.DataFrame(decomp_rows)
    # 算方法间秩相关（Permutation vs PDP vs Sobol vs 本文分解总效应）
    corr_rows = []
    for tgt, g in comp_df.groupby("target"):
        from scipy.stats import spearmanr
        for a, b in (("perm_delta_rmse", "decomp_total_10pct"),
                     ("pdp_sd", "decomp_total_10pct"),
                     ("sobol_s1_approx", "decomp_total_10pct"),
                     ("perm_delta_rmse", "pdp_sd")):
            r, pv = spearmanr(g[a], g[b])
            corr_rows.append(dict(target=tgt, method_a=a, method_b=b,
                                  spearman_rho=float(r), p_value=float(pv)))
    corr_df = pd.DataFrame(corr_rows)

    comp_df.to_csv(out / "interpretability_method_comparison.csv", index=False, encoding="utf-8-sig")
    decomp_df.to_csv(out / "physics_baseline_decomposition_4curves.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(out / "interpretability_rank_correlations.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[sensitivity_compare] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(comparison=comp_df, decomposition=decomp_df, correlations=corr_df,
                chosen_molecules=chosen_mols)


__all__ = [
    "BENCH_DIR",
    "run_public_methods_benchmark",
    "run_leakage_and_curation_ablations",
    "run_injection_ablation_multi",
    "run_sensitivity_comparison",
]
