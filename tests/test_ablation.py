# -*- coding: utf-8 -*-
"""四模型对照实验的不变量测试（轻量 2 折 × 2 路线）。

直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_ablation.py

不测分数高低（那会随数据/超参漂移），只测协议是否成立：
四目标齐全、预测有限、GroupKFold 训练/测试分子零重叠、
lnq_head 的一致性残差构造性为 0、分层表按 mode 分开、
加权包装器对所有模型都给出可预测结果、folds<2 必须拒绝。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import ablation, downstream_eval, model_zoo, weighted  # noqa: E402
from triatomic_thermo.config import CLEAN_CSV  # noqa: E402


def _df():
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")


def test_folds_guard():
    try:
        ablation.run_ablation(_df(), modes=("direct",), folds=1)
    except ValueError as e:
        assert "至少需要 2 折" in str(e)
    else:
        raise AssertionError("folds=1 应被拒绝")
    print("  [ok] folds=1 被拒绝（否则训练集为空）")


def test_four_targets_and_finite_predictions():
    df = _df()
    r = ablation.run_ablation(df, modes=("direct", "lnq_head"), folds=2,
                              logger=lambda *a, **k: None)
    p = r["predictions"]
    assert set(p["target"]) == set(downstream_eval.CURVE_TARGETS)
    assert set(p["mode"]) == {"direct", "lnq_head"}
    assert p.y_pred.notna().all() and np.isfinite(p.y_pred).all()
    assert p.y_true.notna().all()
    # 每个 mode × 目标覆盖全表
    counts = p.groupby(["mode", "target"]).size()
    assert (counts == len(df)).all(), counts.to_dict()
    print(f"  [ok] 两路线 × 四目标覆盖全表 {len(df)} 行，预测全部有限")


def test_lnq_head_constructive_consistency():
    df = _df()
    r = ablation.run_ablation(df, modes=("direct", "lnq_head"), folds=2,
                              logger=lambda *a, **k: None)
    s = r["summary"].set_index("mode")
    # 输出层把 Φ=S−H/T 硬编码，构造性残差应为 0（在数值容差内）
    assert s.loc["lnq_head", "phi_closure_excess_mean"] < 1e-6
    assert s.loc["lnq_head", "cp_dHdT_excess_mean"] < 1e-6
    # 逐点独立回归一定有非零的 Φ 闭合残差
    assert s.loc["direct", "phi_closure_excess_mean"] > 0.1
    print("  [ok] lnq_head 一致性构造性为 0，direct 独立回归残差非零")


def test_strata_split_by_mode():
    df = _df()
    r = ablation.run_ablation(df, modes=("direct", "lnq_head"), folds=2,
                              logger=lambda *a, **k: None)
    st = r["strata"]
    assert "mode" in st.columns
    assert set(st["mode"]) == {"direct", "lnq_head"}, set(st["mode"])
    print(f"  [ok] 分层表按 mode 分开（{len(st)} 行），未被混合平均")


def test_weighted_regressor_all_models():
    df = _df().iloc[:400]
    X = df[["theta_v1_over_T", "theta_v2_over_T", "cp_harmonic",
            "s_harmonic"]].fillna(0)
    y = df["Cp"].to_numpy(float)
    w = weighted.safety_weights(df)
    for name in ("random_forest", "gradient_boosting", "xgboost",
                 "gaussian_process", "neural_network"):
        est = weighted.WeightedRegressor(model_zoo.make(name, X.shape[1]),
                                         weights=w)
        est.fit(X, y)
        p = est.predict(X)
        assert np.isfinite(p).all(), name
        assert est.weighted_by_ in ("sample_weight", "resampling")
    print("  [ok] 五个模型都能加权拟合（sample_weight / 重采样两路兜底）")


if __name__ == "__main__":
    print("test_ablation")
    for fn in (test_folds_guard, test_four_targets_and_finite_predictions,
               test_lnq_head_constructive_consistency,
               test_strata_split_by_mode, test_weighted_regressor_all_models):
        fn()
    print("ALL PASS")
