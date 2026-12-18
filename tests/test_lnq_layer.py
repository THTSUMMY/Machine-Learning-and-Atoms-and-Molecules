# -*- coding: utf-8 -*-
"""可微 lnQ 层的不变量测试。

直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_lnq_layer.py

守的是四条：经典极限闭合、解析导与数值微分一致、系数拟合能复原、
a_0 只平移 S 而不改变 Cp（"g0/能量零点不影响 Cp"的代数形式）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import lnq_layer as L  # noqa: E402
from triatomic_thermo.config import CLEAN_CSV, R_GAS  # noqa: E402


def test_classical_limits():
    lim = L.classical_limits()
    n = [1000., 1500., 2000.]
    lin = [600., 600., 1300., 2300.]
    lo = L.thermo_from_constants(n, 100.0)["Cp"][0]
    hi = L.thermo_from_constants(n, 20000.0)["Cp"][0]
    hi_lin = L.thermo_from_constants(lin, 6000.0, linear=True)["Cp"][0]
    assert abs(lo - lim["low_nonlinear"]) < 0.02, lo
    assert abs(hi - lim["high_nonlinear"]) < 0.05, hi
    assert abs(hi_lin - lim["high_linear"]) < 0.5, hi_lin
    # 极限的解析值本身
    assert abs(lim["high_nonlinear"] - 7 * R_GAS) < 1e-9
    assert abs(lim["high_linear"] - 7.5 * R_GAS) < 1e-9
    print("  [ok] 4R / 7R / 7.5R 经典极限闭合")


def test_analytic_derivatives():
    om = np.array([1000., 1500., 2000.])
    T, h = 1000.0, 1e-2
    f = lambda t: L.thermo_from_constants(om, t)["lnQ"][0]
    n1 = (f(T + h) - f(T - h)) / (2 * h)
    n2 = (f(T + h) - 2 * f(T) + f(T - h)) / h ** 2
    a = L.thermo_from_constants(om, T)
    assert abs(a["d1"][0] - n1) / abs(n1) < 1e-8
    assert abs(a["d2"][0] - n2) / abs(n2) < 1e-4
    # G = H − TS
    s, hkj, g = a["S"][0], a["H"][0], a["G"][0]
    assert abs(g - (hkj * 1000 - T * s) / 1000) < 1e-9
    print("  [ok] 解析一/二阶导与数值微分一致；G=H−TS 严格闭合")


def test_basis_and_fit_roundtrip():
    T = np.array([100., 200., 298., 400., 600., 900., 1300., 2000.,
                  3000., 4500., 6000.])
    K = 4
    a = np.array([0.35, -0.20, 0.08, -0.03, 0.012])
    cp_l0 = 35.0 + 20.0 * (1 - np.exp(-T / 1200.0))
    s_l0 = 180.0 + 40.0 * np.log(T / 298.0)
    b = L.basis(T, K)
    cp_true = cp_l0 + R_GAS * (b["psi"] @ a[1:])
    s_true = s_l0 + R_GAS * (a[0] + b["sphi"] @ a[1:])
    ahat = L.fit_coeffs(T, cp_true - cp_l0, s_true - s_l0, K=K)
    assert np.max(np.abs(a - ahat)) < 1e-3, np.max(np.abs(a - ahat))
    rec = L.apply_coeffs(T, ahat, cp_l0, s_l0)
    assert np.max(np.abs(rec["Cp"] - cp_true)) < 1e-2
    assert np.max(np.abs(rec["S"] - s_true)) < 1e-2
    print("  [ok] 系数最小二乘可复原，Cp/S 重建误差 < 0.01")


def test_a0_not_identifiable_from_cp():
    T = L.u_of(np.array([1000.0]))  # u=0 边界，顺带检查无 nan
    b = L.basis(np.array([1000.0]), 4)
    assert np.isfinite(b["psi"]).all()
    Tg = np.array([100., 200., 298., 400., 600., 900., 1300., 2000.,
                   3000., 4500., 6000.])
    cp_l0 = 35 + 20 * (1 - np.exp(-Tg / 1200))
    s_l0 = 180 + 40 * np.log(Tg / 298)
    a = np.array([0.35, -0.2, 0.08, -0.03, 0.012])
    a2 = a.copy()
    a2[0] += 2.0
    r1 = L.apply_coeffs(Tg, a, cp_l0, s_l0)
    r2 = L.apply_coeffs(Tg, a2, cp_l0, s_l0)
    assert np.max(np.abs(r1["Cp"] - r2["Cp"])) < 1e-12
    assert abs(np.max(np.abs(r1["S"] - r2["S"])) - 2 * R_GAS) < 1e-9
    print("  [ok] a_0 对 Cp 不可辨识，只给 S 加 R·Δa_0；u=0 无 nan")


def test_simulate_l0_matches_project_baseline():
    import pandas as pd
    if not Path(CLEAN_CSV).exists():
        print("  [skip] 清洗缓存不存在")
        return
    df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig", nrows=200)
    sim = L.simulate_l0(df)
    assert len(sim) == len(df)
    assert np.allclose(sim["cp_l0"], df["cp_harmonic"])
    assert np.allclose(sim["s_l0"], df["s_harmonic"])
    print("  [ok] simulate_l0 与项目残差基线逐值一致（对照公平）")


if __name__ == "__main__":
    print("test_lnq_layer")
    for fn in (test_classical_limits, test_analytic_derivatives,
               test_basis_and_fit_roundtrip, test_a0_not_identifiable_from_cp,
               test_simulate_l0_matches_project_baseline):
        fn()
    print("ALL PASS")
