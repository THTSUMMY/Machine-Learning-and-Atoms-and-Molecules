# -*- coding: utf-8 -*-
"""残差学习与数据更新的不变量测试。

不依赖 pytest，直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_residual.py

每条 assert 对应一个必须成立的性质：改了数据表、改了基线映射、
或者有人把 HAlO / AlOH 当成同一个分子合并，这里都会立刻失败。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import feature_builder, residual, trainer  # noqa: E402
from triatomic_thermo.config import (CLEAN_CSV, RESIDUAL_BASELINE,  # noqa: E402
                                    TARGET_ORDER)


def _df() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")


# ------------------------------------------------------------------ 包装器
def test_residual_roundtrip():
    """fit 学 y-b，predict 返回 b+g；b 整体平移时预测同步平移。"""
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame({"b": rng.uniform(30, 60, n),
                      "x": rng.uniform(0, 1, n)})
    y = X["b"].to_numpy() + 2.0 * X["x"].to_numpy() + 0.5
    delta_mean = float(np.mean(y - X["b"].to_numpy()))

    est = residual.ResidualRegressor(DummyRegressor(strategy="mean"), "b")
    est.fit(X, y)
    p = est.predict(X)
    assert np.allclose(p, X["b"].to_numpy() + delta_mean), \
        "predict 必须把解析基线加回原始尺度"

    X2 = X.copy()
    X2["b"] += 100.0
    assert np.allclose(est.predict(X2) - p, 100.0), \
        "g 学的是 delta，不应随 b 的绝对水平改变"


def test_baseline_independent_of_y():
    """b 只来自 X，改标签不动 b；测试行没有 y 也能算 b（无泄漏）。"""
    X = pd.DataFrame({"b": [1.0, 2.0, 3.0], "x": [1.0, 1.0, 1.0]})
    y1 = np.array([5.0, 6.0, 7.0])
    y2 = np.array([500.0, 600.0, 700.0])
    e1 = residual.ResidualRegressor(DummyRegressor(), "b").fit(X, y1)
    e2 = residual.ResidualRegressor(DummyRegressor(), "b").fit(X, y2)
    assert np.allclose(e1._split(X)[1], e2._split(X)[1])
    assert np.allclose(e1._split(X.iloc[[2]])[1], [3.0]), \
        "测试行只凭特征就能算 b，不需要目标值"


def test_baseline_col_none_is_transparent():
    """没有基线的目标必须退化成透明代理，不能偷偷改变标签。"""
    X = pd.DataFrame({"b": [1.0, 2.0, 3.0]})
    y = np.array([4.0, 5.0, 6.0])
    est = residual.ResidualRegressor(DummyRegressor(), None).fit(X, y)
    assert np.allclose(est.predict(X), y.mean())
    assert est._split(X)[1] is None


def test_baseline_is_carrier_not_feature():
    """b 只是载体：内部估计器看到的列数必须比 X 少一列，且首列不是 b。"""
    rng = np.random.default_rng(1)
    n = 40
    X = pd.DataFrame({"b": rng.uniform(0, 5, n),
                      "u": rng.uniform(-1, 1, n),
                      "v": rng.uniform(2, 4, n)})
    y = X["b"].to_numpy() + X["u"].to_numpy()
    est = residual.ResidualRegressor(DummyRegressor(strategy="mean"), "b")
    est.fit(X, y)
    assert est.estimator_.n_features_in_ == 2, \
        "载体列 b 被喂进了内部估计器，等于把基线当特征"
    assert est.n_features_in_ == 2
    assert residual.model_n_features(X, "b") == 2
    assert residual.model_n_features(X, None) == 3


def test_attach_baseline_aligns_rows():
    """attach_baseline 按原表行号取 b，切片顺序被打乱也不能错位。"""
    df = pd.DataFrame({"b": [10.0, 20.0, 30.0, 40.0]})
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    idx = np.array([3, 0, 2])
    out = residual.attach_baseline(df, X.iloc[idx], idx, "b")
    assert list(out["b"]) == [40.0, 10.0, 30.0]
    assert residual.attach_baseline(df, X, idx, None) is X


# ------------------------------------------------------------------ 指标
def test_skill_score_and_verdict():
    assert np.isclose(residual.skill_score(1.0, 4.0), 0.75)
    assert np.isclose(residual.skill_score(4.0, 4.0), 0.0)
    assert residual.skill_score(9.0, 4.0) < 0
    assert np.isnan(residual.skill_score(1.0, 0.0))
    assert residual.verdict(0.3, True) == "正增益"
    assert residual.verdict(-0.1, True) == "负结果"
    assert "直接回归" in residual.verdict(np.nan, False)

    y = np.array([10.0, 12.0, 14.0])
    b = np.array([9.0, 11.0, 13.0])
    p = np.array([10.2, 11.8, 14.1])
    m = residual.fold_baseline_metrics(y, p, b)
    assert np.isclose(m["mse_l0"], 1.0)
    assert np.isclose(m["rmse_l0"], 1.0)
    assert np.isclose(m["skill_score"], 1.0 - m["mse_ml"] / m["mse_l0"])


# ------------------------------------------------------------------ 配置与数据
def test_four_analytic_targets_migrated():
    """7 个目标按物理可得性分层：4 条纯解析曲线启用 RRHO 残差，3 个生成量保持直接回归（M4）。"""
    assert set(RESIDUAL_BASELINE) == {"Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"}
    assert RESIDUAL_BASELINE["Cp"] == "cp_harmonic"
    assert RESIDUAL_BASELINE["S"] == "s_harmonic"
    assert RESIDUAL_BASELINE["-[G-H(Tr)]/T"] == "phi_rrho"
    assert RESIDUAL_BASELINE["H-H(Tr)"] == "H_rrho"
    assert len(TARGET_ORDER) == 7
    assert all(t not in RESIDUAL_BASELINE for t in ("fH", "fG", "logKf"))


def test_baseline_columns_complete():
    df = _df()
    for col in RESIDUAL_BASELINE.values():
        assert col in df.columns, f"缺基线列 {col}"
        assert np.isfinite(df[col].to_numpy(float)).all(), \
            f"{col} 含 NaN/inf，不能用中位数填补后当 b(X)"


def test_features_are_raw_spectral_only():
    """特征矩阵只含原始光谱常数；解析派生量一列都不许进（只作基线）。"""
    from triatomic_thermo import config as C

    assert C.EXCLUDE_ANALYTIC_FEATURES is True
    expect = list(C.RAW_SPECTRAL_COLUMNS) + list(C.TEMPERATURE_COLUMNS)
    assert list(C.FEATURE_COLUMNS) == expect
    assert len(C.FEATURE_COLUMNS) == 23, "22 个光谱/组成常数 + 温度"
    assert set(C.TEMPERATURE_COLUMNS) <= set(C.FEATURE_COLUMNS), \
        "温度是自变量，必须留在特征里（否则积分量无法表达）"
    leak = set(C.FEATURE_COLUMNS) & set(C.PHYSICS_FEATURES)
    assert not leak, f"解析派生量仍在特征里：{sorted(leak)}"
    # 基线列必须仍在数据表里（否则残差学习无 b 可减）
    df = _df()
    for col in C.BASELINE_COLUMNS:
        assert col in df.columns


def test_halo_and_aloh_are_distinct():
    """当前表用 HAlO；HAlO 与 AlOH 是两个不同分子，不得合并。"""
    df = _df()
    a = df[df["molecule"] == "HAlO"]
    b = df[df["molecule"] == "AlOH"]
    assert len(a) == len(b) == 64, "两个分子应各自保留完整的温度序列"
    assert (df["molecule"] == "OAlH").sum() == 0, "OAlH 不在当前表中"
    for col in ("D0/eV", "Be_B", "re1/ Å"):
        va, vb = a[col].to_numpy(float), b[col].to_numpy(float)
        assert not np.allclose(va, vb), f"{col} 相同，疑似被误当成同一实体"


# ------------------------------------------------------------------ 集成冒烟
def test_benchmark_emits_residual_columns():
    """真实数据上跑 1 模型 × 2 目标（曲线量 + 生成量），确认 metrics 逐目标带出 SS 与判定。"""
    df = _df()
    X, cols = feature_builder.build_matrix(df)
    metrics, preds, _ = trainer.run_benchmark(
        df, X, cols, models=["random_forest"],
        targets=["Cp", "fH"], protocol="random", verbose=False)
    for c in ("baseline_col", "verdict", "rmse_l0", "skill_score"):
        assert c in metrics.columns, f"metrics 缺列 {c}"

    cp = metrics[metrics["target"] == "Cp"].iloc[0]
    assert cp["baseline_col"] == "cp_harmonic"
    assert np.isfinite(cp["skill_score"]) and np.isfinite(cp["rmse_l0"])
    assert cp["verdict"] in ("正增益", "负结果")

    fh = metrics[metrics["target"] == "fH"].iloc[0]
    assert fh["baseline_col"] == ""
    assert "直接回归" in fh["verdict"]
    assert np.isnan(fh["skill_score"])
    assert len(preds) > 0


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"  [OK] {name}")
    print(f"\n{len(tests)} 项全部通过")


if __name__ == "__main__":
    _run_all()
