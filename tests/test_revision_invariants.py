# -*- coding: utf-8 -*-
"""针对 JCIM 审稿修订项（M2–M11）的新增不变量测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (  # noqa: E402
    config as C,
    data_loader,
    feature_builder,
    nested_cv,
    statistical_thermo as ST,
    trainer,
    tuning,
)


def test_symmetry_number_requires_identical_terminal_atoms():
    """对称数 σ=2 必须同时满足两端原子相同与键长相等（修正 §2.6 物理判据）。"""
    frame = pd.DataFrame({
        "Atom1": ["O", "N", "H"],
        "Atom2": ["C", "N", "O"],
        "Atom3": ["O", "O", "H"],
        "re1/ Å": [1.16, 1.15, 0.96],
        "re2/ Å": [1.16, 1.15, 0.96],
    })
    sig = ST.symmetry_number(frame)
    assert list(sig) == [2.0, 1.0, 2.0], f"N-N-O 即使键长近似相等也不得判为 σ=2: {sig}"


def test_anharmonic_thermodynamic_identities():
    """Morse 一阶非谐微扰必须精确满足 dH/dT = dCp 与 T dS/dT = dCp。"""
    freq = np.array([[1000.0, 1500.0, 500.0, 500.0]])
    mask = np.array([[True, True, True, True]])
    de = np.array([5.0])
    T = np.array([1800.0])
    eps = 1e-3
    s0, cp0, h0 = ST._anharmonic_first_order(freq, mask, de, T)
    sp, _, hp = ST._anharmonic_first_order(freq, mask, de, T + eps)
    sm, _, hm = ST._anharmonic_first_order(freq, mask, de, T - eps)
    dh_dt = (hp * C.R_GAS * (T + eps) - hm * C.R_GAS * (T - eps)) / (2 * eps)
    t_ds_dt = T * (sp - sm) / (2 * eps)
    assert abs(float(cp0[0] - dh_dt[0])) < 1e-4
    assert abs(float(cp0[0] - t_ds_dt[0])) < 1e-4


def test_tuning_budget_and_space_alignment():
    """每个主学习器均提供 ≥30 组唯一确定性候选配置（M9）。"""
    assert C.TUNE_MAX_TRIALS >= 30
    for m in ("random_forest", "gradient_boosting", "xgboost", "neural_network"):
        cands = tuning.candidate_params(m)
        assert len(cands) == C.TUNE_MAX_TRIALS
        sigs = {tuple(sorted(d.items())) for d in cands}
        assert len(sigs) == len(cands), f"{m} 存在重复候选超参"


def test_norefit_and_refit_modes_in_trainer():
    """三段训练同时产出无重拟合（同模型）指标，且 refit_train_val=False 时完全一致（M5）。"""
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    keep = set(sorted(df["molecule"].unique())[:24])
    sub = df[df["molecule"].isin(keep)].reset_index(drop=True)
    X, cols = feature_builder.build_matrix(sub)
    m, tp, vp, _, tnr = trainer.run_benchmark_three_way(
        sub, X, cols, "temperature3", models=["random_forest"],
        targets=["Cp"], verbose=False, refit_train_val=False,
        max_trials=1, return_norefit_preds=True)
    assert bool(m.iloc[0]["refit_train_val"]) is False
    assert abs(float(m.iloc[0]["rmse"]) - float(m.iloc[0]["norefit_rmse"])) < 1e-12
    assert np.allclose(tp["y_pred"].to_numpy(float), tnr["y_pred"].to_numpy(float))


def test_curation_audit_detects_cn2_and_odd_electrons():
    """数据整理审计表必须检出 CN2/CN2_2 重复输入与 43 个奇数电子开壳层分子（M3）。"""
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    tbl = data_loader.curation_audit_table(df)
    assert len(tbl) == 159
    dups = set(tbl.loc[tbl["duplicate_22d_input"], "molecule"])
    assert {"CN2", "CN2_2"} <= dups
    assert int(tbl["is_odd_electron"].sum()) == 43


def test_cluster_bootstrap_and_paired_tests():
    """聚类 bootstrap 与 Wilcoxon/Friedman–Nemenyi 统计检验在合成数据上精确工作（M6）。"""
    rng = np.random.default_rng(7)
    rows = []
    for m_i in range(30):
        mol = f"M{m_i:02d}"
        y = rng.normal(100.0, 10.0, size=20)
        for name, noise in (("random_forest", 5.0), ("gradient_boosting", 3.5),
                            ("xgboost", 2.0), ("neural_network", 4.0)):
            p = y + rng.normal(0.0, noise, size=20)
            for k in range(20):
                rows.append(dict(target="Cp", model=name, molecule=mol,
                                 y_true=y[k], y_pred=p[k]))
    oof = pd.DataFrame(rows)
    pt, lo, hi = nested_cv.cluster_bootstrap_ci(
        oof[oof["model"] == "xgboost"], "rmse", n_boot=300, seed=42)
    assert lo < pt < hi
    wil, fri = nested_cv.paired_stat_tests(oof)
    assert not wil.empty and not fri.empty
    all_row = fri[fri["scope"] == "all_7_targets"].iloc[0]
    assert all_row["rank_xgboost"] < all_row["rank_random_forest"]
    assert all_row["friedman_p"] < 1e-4


def test_janaf159_g0_provenance_completeness_and_bounds():
    """JANAF-159 官方基态简并度溯源表必须覆盖全部 159 分子、无缺失且满足物理下界。"""
    v5 = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    prov_path = ROOT / "data" / "processed" / "janaf159_g0_provenance.csv"
    assert prov_path.exists(), f"Missing {prov_path}"
    prov = pd.read_csv(prov_path, encoding="utf-8-sig")
    assert len(prov) == 159
    assert set(prov["molecule"]) == set(v5["molecule"].unique())
    assert prov["g0_true"].notna().all()
    assert (prov["g0_true"] >= prov["g0_parity"]).all()
    assert (prov["g0_parity"] >= 1).all()
    g0_map = dict(zip(prov["molecule"], prov["g0_true"]))
    for mol, expected in [("CH2", 3), ("CrO2", 3), ("TiCl2", 3), ("FeF2", 5), ("WCl2", 5), ("FeCl2", 10)]:
        assert int(g0_map[mol]) == expected, f"{mol}: got {g0_map[mol]}, expected {expected}"


def test_periodic_shell_features_separate_ge_from_3d_metals():
    """周期表价壳层特征必须将第四周期 p 区 GeCl2 与 3d 过渡金属 FeCl2 严格分离。"""
    df = pd.DataFrame({
        "number1": [17, 17],
        "number2": [32, 26],
        "number3": [17, 17],
    })
    sh = feature_builder.periodic_shell_features(df)
    assert sh.loc[0, "n_tm_atoms"] == 0.0
    assert sh.loc[0, "d_open_sum"] == 0.0
    assert sh.loc[0, "val_e_sum"] == 18.0
    assert sh.loc[1, "n_tm_atoms"] == 1.0
    assert sh.loc[1, "d_open_sum"] == 6.0
    assert sh.loc[1, "val_e_sum"] == 22.0


def test_nested_cv_inner_select_3fold_untruncated(monkeypatch):
    """N1: 内层选模必须执行 3 折整分子分组验证且不截断估计器迭代次数。"""
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    keep = set(sorted(df["molecule"].unique())[:15])
    sub = df[df["molecule"].isin(keep)].reset_index(drop=True)
    X, _ = feature_builder.build_matrix(sub)
    tr_outer = np.arange(len(sub))

    fit_calls = []

    def fake_fit_predict(name, X_tr, y_tr, X_te, seed, baseline_col=None, params=None):
        fit_calls.append((len(X_tr), len(X_te), dict(params or {})))
        return None, np.full(len(X_te), float(np.mean(y_tr)))

    monkeypatch.setattr(nested_cv.T, "_fit_predict", fake_fit_predict)
    best_p, best_r = nested_cv._inner_select(
        sub, X, tr_outer, "Cp", "random_forest", seed=42, inner_trials=3, parallel=False)
    # 3 candidates * 3 inner folds = 9 fits
    assert len(fit_calls) == 9
    assert np.isfinite(best_r)
    # Check candidate params were NOT truncated below candidate grid values
    expected = tuning.candidate_params("random_forest", max_trials=3)
    assert [c[2]["n_estimators"] for c in fit_calls[::3]] == [e["n_estimators"] for e in expected]
    assert best_p in expected
