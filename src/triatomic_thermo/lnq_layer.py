# -*- coding: utf-8 -*-
"""
可微 lnQ 输出层 —— 知识注入的「第三个位置」（B 论文的 integration layer）。

为什么需要第三个位置
--------------------
项目已用路径 A（残差学习）：``fit(X, y − b(X))``，物理知识注在**标签层**。
B 论文给的做法更强：让模型输出一组**基函数系数**，后接一个解析层，
由系数的一/二阶温度导生成 S / H / Cp，热力学恒等式被**硬编码在输出层**。

本模块就是那个解析层。它不让模型逐点拟合 Cp(T)，而是让模型预测
``lnQ`` 的修正系数；四个热力学量由同一条 lnQ 导出，因此
``Cp = dH/dT``、``S/H/G`` 的积分闭合不是"希望模型学到"，而是代数必然。

核心代数（全部可解析求导、对系数线性）
----------------------------------------
设 ``u = ln(T/T0)``，把配分函数写成 L0 解析部分 + 基函数修正：

    lnQ(T) = lnQ_L0(T) + a_0 + Σ_{k=1..K} a_k u^k

由 ``S = R(lnQ + T·lnQ')``、``H = R(T²lnQ' + T)``、``Cp = dH/dT`` 得：

    Cp = Cp_L0 + R Σ a_k [k·u^{k−1} + k(k−1)·u^{k−2}]
    S  = S_L0  + R [a_0 + Σ a_k (u^k + k·u^{k−1})]
    H  = H_L0  + R·T Σ a_k (k·u^{k−1})
    G  = H − T·S

注意三点，都是这套参数化的关键：

* **a_0 不进 Cp**。常数项的一阶导为零，所以它只平移 S/G，不改变 Cp。
  这正是"g0（基态简并度）、对称数、能量零点不影响 Cp"的代数形式，
  也说明**从 Cp 曲线无法反演 lnQ 的常数项** —— a_0 必须由 S 单独定。
  若主表提供 g0，可把 R·ln g0 作为 a_0 的先验或消融项。
* **k=1 项给 Cp 一个常数偏移**（ψ₁ = 1），k≥2 才给温度形状；K=4 足够
  覆盖低温解冻段与高温非谐/电子激发的平滑修正。
* **H 的零点**。数据表 ``H-H(Tr)`` 相对 298.15 K，而解析 H 相对能量零点，
  两者差一个常数。下游评估统一把 H 定义成 ``∫_{Tr}^{T} Cp dT``，
  于是零点自动对齐，见 :mod:`downstream_eval`。

L0 仿真器
---------
:func:`simulate_l0` 直接取项目已有的 ``cp_harmonic`` / ``s_harmonic``
（谐振子–刚性转子）当低保真输出，保证与路径 A 的基线**完全相同**，
四模型对照才公平。:func:`thermo_from_constants` 是独立闭式 L0，
只用于单元测试与经典极限断言（4R / 7R / 7.5R），不参与训练。
"""
from __future__ import annotations

import numpy as np

from .config import (CM2K, LNQ_BASIS_K, LNQ_RIDGE, LNQ_T0, R_GAS)

__all__ = ["basis", "fit_coeffs", "apply_coeffs", "simulate_l0",
           "thermo_from_constants", "classical_limits", "u_of"]


# ------------------------------------------------------------------ 基函数
def u_of(T, T0: float = LNQ_T0) -> np.ndarray:
    """无量纲温度坐标 u = ln(T/T0)，T0 默认 1000 K（把量程居中）。"""
    return np.log(np.atleast_1d(np.asarray(T, float)) / T0)


def basis(T, K: int = LNQ_BASIS_K, T0: float = LNQ_T0) -> dict:
    """返回 k=1..K 的三组解析基，形状均为 ``(n_T, K)``。

    ============  ================================================  ======
    键             含义                                              单位
    ============  ================================================  ======
    ``psi``       Cp 修正 / R：``k u^{k-1} + k(k-1) u^{k-2}``       无量纲
    ``sphi``      S 修正 / R：``u^k + k u^{k-1}``                    无量纲
    ``hphi``      H 修正 / (R T)：``k u^{k-1}``                      无量纲
    ``u``         坐标，供 a_0 与诊断使用                            —
    ============  ================================================  ======

    k=1 时第二项系数 k(k−1)=0，单独跳过，避免 ``0 · u^{-1}`` 在 u=0
    （T=T0）处产生 nan。
    """
    u = u_of(T, T0)
    n = u.size
    psi = np.zeros((n, K))
    sphi = np.zeros((n, K))
    hphi = np.zeros((n, K))
    for j in range(1, K + 1):
        p = j * u ** (j - 1)
        psi[:, j - 1] = p
        if j >= 2:
            psi[:, j - 1] += j * (j - 1) * u ** (j - 2)
        sphi[:, j - 1] = u ** j + p
        hphi[:, j - 1] = p
    return dict(u=u, psi=psi, sphi=sphi, hphi=hphi)


# ------------------------------------------------------------------ 拟合系数
def fit_coeffs(T, cp_residual, s_residual=None, K: int = LNQ_BASIS_K,
               T0: float = LNQ_T0, ridge: float = LNQ_RIDGE) -> np.ndarray:
    """由单条分子的残差曲线解出 ``a = [a_0, a_1 … a_K]``（长度 K+1）。

    ``cp_residual = Cp_meas − Cp_L0``（J·mol⁻¹·K⁻¹），
    ``s_residual  = S_meas  − S_L0``（同上）。

    a_1…a_K 用 Cp 残差的岭最小二乘解（64 个温度点 >> K，且对系数线性，
    不需要 ``curve_fit``）；a_0 从 S 残差在扣除 a_1…a_K 的贡献后取均值，
    因为 a_0 对 Cp 不可辨识、只出现在 S 里。

    ``s_residual=None`` 时 a_0 置 0 —— 此时 S 会有常数偏差，仅用于
    "只给 Cp 标签"的消融，不用于正式对照。
    """
    T = np.asarray(T, float)
    b = basis(T, K, T0)
    Psi = b["psi"]
    y = np.asarray(cp_residual, float) / R_GAS
    ok = np.isfinite(y) & np.isfinite(Psi).all(axis=1)
    if ok.sum() < K:
        return np.zeros(K + 1)

    A = Psi[ok].T @ Psi[ok] + ridge * np.eye(K)
    ak = np.linalg.solve(A, Psi[ok].T @ y[ok])

    a0 = 0.0
    if s_residual is not None:
        sres = np.asarray(s_residual, float)
        corr = R_GAS * (b["sphi"] @ ak)          # a_1..a_K 对 S 的贡献
        resid = sres - corr
        good = ok & np.isfinite(resid)
        if good.any():
            a0 = float(np.nanmean(resid[good]) / R_GAS)
    return np.concatenate(([a0], ak))


def apply_coeffs(T, a, cp_l0, s_l0, K: int = LNQ_BASIS_K,
                 T0: float = LNQ_T0) -> dict:
    """由系数重建整条 Cp(T) / S(T) 曲线（解析，无需数值微分）。

    H / Phi / G 不在这里给：它们由 :mod:`downstream_eval` 按统一定义式
    （H = ∫Cp dT、Phi = S − H/T）从 **Cp 与 S** 导出，从而对四个模型
    用同一套闭合口径。这也正是"恒等式硬编码在输出层"的落地方式。
    """
    T = np.asarray(T, float)
    a = np.asarray(a, float)
    b = basis(T, K, T0)
    ak = a[1:K + 1] if a.size >= K + 1 else np.zeros(K)
    a0 = float(a[0]) if a.size >= 1 else 0.0
    Cp = np.asarray(cp_l0, float) + R_GAS * (b["psi"] @ ak)
    S = np.asarray(s_l0, float) + R_GAS * (a0 + b["sphi"] @ ak)
    return dict(Cp=Cp, S=S)


# ------------------------------------------------------------------ L0 仿真器
def simulate_l0(df):
    """把项目已有的解析近似当"低保真仿真器"，返回逐行 L0 输出。

    这是四模型对照里 ``residual`` / ``lnq_head`` / ``both`` 三条路线共用的
    ``b(X)``。直接取清洗表里的 ``cp_harmonic`` / ``s_harmonic``，保证与
    ``config.RESIDUAL_BASELINE`` 的残差学习口径**逐值一致**。

    返回 DataFrame：``molecule / T/K / cp_l0 / s_l0``。
    缺列时报错（宁可显式失败，也不要静默退化成另一套基线）。
    """
    import pandas as pd
    need = ["molecule", "T/K", "cp_harmonic", "s_harmonic"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"simulate_l0 缺列 {missing}；先跑 data --force")
    return pd.DataFrame({
        "molecule": df["molecule"].to_numpy(),
        "T/K": df["T/K"].to_numpy(float),
        "cp_l0": df["cp_harmonic"].to_numpy(float),
        "s_l0": df["s_harmonic"].to_numpy(float),
    })


def classical_limits() -> dict:
    """三原子分子的经典 Cp 极限（J·mol⁻¹·K⁻¹）。

    非线性：振动冻结 4R，全激发 7R；线性：3.5R → 7.5R。
    Cp 超出 7R/7.5R 的部分只能来自电子激发（Q_el）与非谐。
    """
    return dict(low_nonlinear=4 * R_GAS, high_nonlinear=7 * R_GAS,
                low_linear=3.5 * R_GAS, high_linear=7.5 * R_GAS)


def thermo_from_constants(omega_cm, T, linear: bool = False,
                          g_e: float = 1.0) -> dict:
    """独立闭式 L0：谐振子 + 刚性转子，由一组振动频率给出四个热力学量。

    与 :func:`simulate_l0` 的区别：那个读项目清洗表（含平动的质量/体积项），
    这个是**自包含**的教科书公式，只吃频率，用于验证解析导数与经典极限。
    支持标量或数组 T。

    已知限制：S/H/G 为相对值（lnQ 的常数项被略去，需 M、V、σ 才能取绝对
    值）；Cp 不受影响。非谐、振转耦合、电子激发都没进，属 L0。
    ``x = θ/T → 0`` 时二阶导有相消误差，T ≤ 6000 K 且 ω ≥ 500 cm⁻¹ 是安全区。
    """
    th = CM2K * np.asarray(omega_cm, float)         # (M,) 特征温度
    T = np.atleast_1d(np.asarray(T, float))          # (n,)
    x = th[None, :] / T[:, None]                     # (n,M)
    m = np.expm1(x)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lnq_vib = -np.log1p(-np.exp(-x)).sum(axis=1) + np.log(g_e)
        d1_vib = (th[None, :] / T[:, None] ** 2 / m).sum(axis=1)
        d2_vib = (x ** 2 / T[:, None] ** 2
                  * (np.exp(x) / m ** 2 - 2.0 / (x * m))).sum(axis=1)

    rot = 1.0 if linear else 1.5                    # 线性 T^1 / 非线性 T^1.5
    lnq = (1.5 + rot) * np.log(T) + lnq_vib
    d1 = d1_vib + (1.5 + rot) / T
    d2 = d2_vib - (1.5 + rot) / T ** 2

    S = R_GAS * (lnq + T * d1)
    H = R_GAS * (T ** 2 * d1 + T) / 1000.0          # kJ/mol，相对能量零点
    Cp = R_GAS * (2 * T * d1 + T ** 2 * d2 + 1.0)
    G = (H * 1000.0 - T * S) / 1000.0
    return dict(S=S, H=H, Cp=Cp, G=G, lnQ=lnq, d1=d1, d2=d2)
