# -*- coding: utf-8 -*-
"""
从光谱常数出发的统计热力学解析模型（谐振子–刚性转子近似）。

为什么需要它
------------
本工程的目标是「用光谱常数预测热力学性质」。如果直接把 20 多个光谱常数
丢给树模型，模型只能靠数据自己拼出 ln T、e^{-θ/T} 这类形状 —— 在 1098 行
的样本量下拼不出来。所以这里先用教科书公式把配分函数算出来：

    平动  Sackur–Tetrode
    转动  线性 T/(σθ) ，非线性 √π/σ·T^{3/2}/√(θ_Aθ_Bθ_C)
    振动  谐振子乘积，线性 3N−5（弯曲二重简并），非线性 3N−6

得到的 ``s_harmonic`` / ``cp_harmonic`` 有两个用途：
1. 作为**特征**喂给模型（物理先验，不涉及标签，无泄漏）；
2. 作为图上的**参考线**，直观看出机器学习补掉了哪部分偏差。

已知偏差：忽略电子激发、非谐性、离心畸变。中低温（≤1500 K）通常与实验值
相差 1–3 J·mol⁻¹·K⁻¹；高温会系统性低估 Cp（电子态被打开）。
"""
from __future__ import annotations

if __name__ == "__main__":  # 直接运行本文件：在相对导入报错前给出正确入口
    import sys

    sys.exit(
        "statistical_thermo 是库模块，没有可执行入口（from .config 需要包上下文）。\n"
        "请在项目根目录用总控脚本：\n"
        "    python run_pipeline.py data --force     # 重建清洗表与物理特征\n"
        "    python run_pipeline.py train --force    # 随机口径训练\n"
        "    python run_pipeline.py all --force      # 全套（data→train→control→…）"
    )

import numpy as np
import pandas as pd

from .config import (CM2K, H_PLANCK, K_BOLTZ, N_AVOGADRO, P_STANDARD, R_GAS,
                     TARGETS, WEIGHT_ELEC_EXC_MIN)

# 线性判据：键角 180°（容差 1°）或两个转动常数为零
LINEAR_ANGLE_TOL = 1.0
# 对称数判据：两端原子相同且两条键长之差小于 0.01 Å 视为对称分子（σ = 2）
SYMMETRY_BOND_TOL = 0.01
# 298 K 参考温度（与 JANAF 机读表 H-H(Tr)=0 所在行对齐）
H_REF_TEMP = 298.0
# 1 eV 换算为 cm⁻¹（用于 Morse 一阶非谐参数 x_e = ν / (4 D_e)）
EV2CM = 8065.543937


# ------------------------------------------------------------------ 几何
def is_linear(frame: pd.DataFrame) -> np.ndarray:
    """判断分子是否为线性（三原子）。返回布尔数组。"""
    ang = frame["angle"].to_numpy(float)
    ba = frame["Be_A"].to_numpy(float)
    bc = frame["Be_C"].to_numpy(float)
    return (np.abs(ang - 180.0) < LINEAR_ANGLE_TOL) | ((ba < 1e-9) & (bc < 1e-9))


def symmetry_number(frame: pd.DataFrame) -> np.ndarray:
    """转动对称数 σ。

    三原子分子的 σ 只有 1 或 2：必须同时满足**两端原子相同**与**几何对称**
    （``|re1 − re2| < 0.01 Å``）才判为 ``σ = 2``，其余为 ``1``。
    优先使用 ``Atom1 == Atom3``，若输入表不含元素符号列则回退至
    ``number1 == number3``，均缺省时退回仅键长判据。
    """
    r1 = frame["re1/ Å"].to_numpy(float)
    r2 = frame["re2/ Å"].to_numpy(float)
    geom_sym = np.abs(r1 - r2) < SYMMETRY_BOND_TOL
    if "Atom1" in frame.columns and "Atom3" in frame.columns:
        a1 = frame["Atom1"].astype(str).str.strip().to_numpy()
        a3 = frame["Atom3"].astype(str).str.strip().to_numpy()
        end_same = (a1 == a3)
    elif "number1" in frame.columns and "number3" in frame.columns:
        z1 = frame["number1"].to_numpy(float)
        z3 = frame["number3"].to_numpy(float)
        end_same = np.isclose(z1, z3, atol=1e-6)
    else:
        end_same = np.ones(len(frame), dtype=bool)
    return np.where(geom_sym & end_same, 2.0, 1.0)


def vibration_frequencies(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """返回 (频率矩阵 (n,4), 有效掩码 (n,4))，单位 cm⁻¹。

    线性三原子有 3N−5 = 4 个振动自由度：两个伸缩 + 一个二重简并弯曲。
    数据只给一个弯曲频率 ``Veb``，故复制一份；若表中另给第二弯曲分量
    ``V4``（费米共振分裂的情形）且非零，则用它 —— 该列在新表里不存在，
    此时等价于"二重简并"，与线性分子的实际能级结构一致。
    """
    lin = is_linear(frame)
    ves = frame["Ves/cm^-1"].to_numpy(float)
    vea = frame["Vea/cm^-1"].to_numpy(float)
    veb = frame["Veb/cm^-1"].to_numpy(float)
    if "V4/cm^-1" in frame.columns:
        v4 = frame["V4/cm^-1"].to_numpy(float)
    else:
        v4 = np.zeros(len(frame))

    freq = np.zeros((len(frame), 4))
    freq[:, 0] = ves
    freq[:, 1] = vea
    freq[:, 2] = veb
    # 第四模只对线性分子存在
    freq[:, 3] = np.where(v4 > 0, v4, veb)

    n_modes = np.where(lin, 4, 3)
    mask = np.arange(4)[None, :] < n_modes[:, None]
    return freq, mask


# ------------------------------------------------------------------ 配分函数
def _translational(mass_gmol: np.ndarray, temp: np.ndarray) -> tuple:
    """平动：Sackur–Tetrode。返回 (S_trans, Cp_trans, ln q_trans)。"""
    m = mass_gmol / 1000.0 / N_AVOGADRO                 # 单分子质量 / kg
    thermal = 2.0 * np.pi * m * K_BOLTZ * temp / H_PLANCK ** 2
    ln_q = 1.5 * np.log(thermal) + np.log(K_BOLTZ * temp / P_STANDARD)
    s = R_GAS * (ln_q + 2.5)
    return s, np.full_like(temp, 2.5 * R_GAS), ln_q


def _vibrational(freq: np.ndarray, mask: np.ndarray, temp: np.ndarray) -> tuple:
    """振动：谐振子。返回 (S_vib, Cv_vib, H_vib/RT, ln q_vib)。

    公式（每模，x = θ_v/T）：
        Cv/R = x² e^x /(e^x−1)² = [x/(2 sinh(x/2))]²
        S/R  = x/(e^x−1) − ln(1−e^−x)
        H/RT = x/(e^x−1)          （相对零点能）
    用 ``sinh`` / ``expm1`` / ``log1p`` 组合，避免 x→0 与 x≫1 两端的数值失效。
    """
    theta = CM2K * freq                                  # (n,4) 特征温度
    x = theta / temp[:, None]
    x = np.where(mask, np.clip(x, 1e-8, 200.0), np.nan)

    half = np.sinh(0.5 * x)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = (x / (2.0 * half)) ** 2                     # 每模 Cv/R
        ex = np.expm1(x)
        h = x / ex                                       # 每模 H/RT
        s = h - np.log1p(-np.exp(-x))                    # 每模 S/R

    cv = np.nan_to_num(cv, nan=0.0)
    h = np.nan_to_num(h, nan=0.0)
    s = np.nan_to_num(s, nan=0.0)

    s_vib = R_GAS * s.sum(axis=1)
    cv_vib = R_GAS * cv.sum(axis=1)
    h_over_rt = h.sum(axis=1)
    ln_q = -np.log1p(-np.exp(-x))
    ln_q = np.nan_to_num(ln_q, nan=0.0).sum(axis=1)
    return s_vib, cv_vib, h_over_rt, ln_q


def _anharmonic_first_order(freq: np.ndarray, mask: np.ndarray,
                            de_ev: np.ndarray, temp: np.ndarray) -> tuple:
    """Morse 一阶非谐微扰修正（无目标泄漏，仅由 ν 与 D_e 计算）。

    对每个有效振动模，一阶非谐参数 ``x_e = ν / (4 D_e)``（截断至 0.025 防止
    极端小 D_e 分子下微扰发散）。按 Mayer–Mayer / McQuarrie 一阶微扰公式：
        Δln q_i = x_e · f(u),  f(u) = 2 u e^{-u} / (1 - e^{-u})^2
    返回 ``(dS, dCp, dH_over_RT)``（单位：J·mol⁻¹·K⁻¹、J·mol⁻¹·K⁻¹、无量纲）。
    """
    de_cm = np.where(np.isfinite(de_ev) & (de_ev > 0.2), de_ev * EV2CM, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        xe = np.where(np.isfinite(de_cm[:, None]), freq / (4.0 * de_cm[:, None]), 0.0)
    xe = np.clip(np.nan_to_num(xe, nan=0.0), 0.0, 0.025)
    # 弯曲模非谐性弱于伸缩模，以 0.5 权重保守估计（仅用于物理基线对照）
    mode_w = np.array([1.0, 1.0, 0.5, 0.5])[None, :]
    xe = xe * mode_w

    theta = CM2K * freq
    u = theta / temp[:, None]
    u = np.where(mask, np.clip(u, 1e-3, 150.0), np.nan)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        em = np.exp(-u)
        denom = -np.expm1(-u)                     # 1 - e^{-u}
        # f(u) = 2 u e^{-u} / (1 - e^{-u})^2 = u / (2 sinh^2(u/2))
        f0 = 2.0 * u * em / (denom ** 2)
        # 精确一阶与二阶导数（对 u）
        # Let s = sinh(u/2), c = cosh(u/2), t = coth(u/2) = c/s
        # f(u)   = u / (2 s^2)
        # f'(u)  = (1 - u t) / (2 s^2)
        # f''(u) = (-2 t + u (2 t^2 + 1/s^2)) / (2 s^2) ... 用对称化解析式更稳健
        s = np.sinh(0.5 * u)
        c = np.cosh(0.5 * u)
        t = c / s                                 # coth(u/2)
        inv2s2 = 0.5 / (s ** 2)
        f1 = (1.0 - u * t) * inv2s2
        # d/du[(1 - u t)/(2 s^2)] = (-t + u/(2 s^2))/(2 s^2) - (1 - u t) t / (2 s^2)
        #                         = (-2 t + u t^2 + u/(2 s^2)) / (2 s^2)
        f2 = (-2.0 * t + u * (t ** 2) + u * inv2s2) * inv2s2

        dh_rt = -xe * u * f1
        ds_r = xe * (f0 - u * f1)
        dcp_r = xe * (u ** 2) * f2

    # 限制一阶微扰在高 T 时不超越物理上界（每模非谐修正不超过 1.5 R）
    dh_rt = np.clip(np.nan_to_num(dh_rt, nan=0.0), 0.0, 2.0).sum(axis=1)
    ds_r = np.clip(np.nan_to_num(ds_r, nan=0.0), 0.0, 2.0).sum(axis=1)
    dcp_r = np.clip(np.nan_to_num(dcp_r, nan=0.0), 0.0, 1.5).sum(axis=1)
    return R_GAS * ds_r, R_GAS * dcp_r, dh_rt


# ------------------------------------------------------------------ 主入口
def build_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """给逐行数据表追加 ``config.PHYSICS_FEATURES`` 中的全部解析量。

    输入需包含分子常数列与 ``T/K``；输出为**新的** DataFrame（不修改入参）。
    同一分子的常数在表内重复出现，这里按分子去重后计算再映射回行，
    避免 10127 行重复做 159 次相同的常数运算。
    """
    out = df.copy()
    const_cols = ["molecule", "Atom1", "Atom2", "Atom3",
                  "number1", "number2", "number3",
                  "angle", "Be_A", "Be_B", "Be_C",
                  "re1/ Å", "re2/ Å", "M", "M1", "M2", "M3",
                  "Ele1", "Ele2", "Ele3",
                  "De/eV", "D0/eV", "Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1"]
    const_cols = [c for c in const_cols if c in out.columns]
    if "V4/cm^-1" in out.columns:
        const_cols.append("V4/cm^-1")

    const = (out[const_cols].drop_duplicates(subset="molecule")
             .reset_index(drop=True).sort_values("molecule"))
    mol_index = {m: i for i, m in enumerate(const["molecule"])}
    idx = out["molecule"].map(mol_index).to_numpy(int)

    lin = is_linear(const)
    sigma = symmetry_number(const)
    freq, mask = vibration_frequencies(const)

    # 常数按行展开
    temp = out["T/K"].to_numpy(float)
    lin_row = lin[idx]
    ang_row = const["angle"].to_numpy(float)[idx]
    be_a = const["Be_A"].to_numpy(float)[idx]
    be_b = const["Be_B"].to_numpy(float)[idx]
    be_c = const["Be_C"].to_numpy(float)[idx]
    theta_a = CM2K * be_a
    theta_b = CM2K * be_b
    theta_c = CM2K * be_c
    theta_v = CM2K * freq[idx]                            # (rows,4)

    # ---------------- 平动
    s_trans, cp_trans, ln_q_trans = _translational(
        const["M"].to_numpy(float)[idx], temp)

    # ---------------- 转动
    sigma_row = sigma[idx]
    ln_q_rot = np.where(
        lin_row,
        np.log(temp / (sigma_row * np.where(theta_b > 0, theta_b, 1.0))),
        np.log(np.sqrt(np.pi) / sigma_row) + 1.5 * np.log(temp)
        - 0.5 * np.log(np.maximum(theta_a * theta_b * theta_c, 1e-12)))
    cp_rot = np.where(lin_row, R_GAS, 1.5 * R_GAS)
    s_rot = R_GAS * (ln_q_rot + np.where(lin_row, 1.0, 1.5))

    # ---------------- 振动
    s_vib, cv_vib, h_over_rt, ln_q_vib = _vibrational(freq[idx], mask[idx], temp)
    # 参考温度 T_ref = 298.0 K 下的闭式振动焓（逐分子算一次，用于解析 H_rrho）
    t_ref_mol = np.full(len(const), H_REF_TEMP, dtype=float)
    _, _, h_over_rt_ref_mol, _ = _vibrational(freq, mask, t_ref_mol)
    h_tr_rot_coeff = np.where(lin_row, 3.5, 4.0)          # 线性 5/2+1, 非线性 5/2+3/2
    h_abs_rrho = (h_tr_rot_coeff + h_over_rt) * R_GAS * temp / 1000.0
    h_ref_rrho = (h_tr_rot_coeff + h_over_rt_ref_mol[idx]) * R_GAS * H_REF_TEMP / 1000.0
    h_rrho = h_abs_rrho - h_ref_rrho                      # 精确在 298 K 处为 0，单位 kJ/mol

    # ---------------- 一阶 Morse 非谐修正（用于 M8 物理基线对照，无目标泄漏）
    de_mol = const["De/eV"].to_numpy(float)
    ds_anh, dcp_anh, dh_anh_rt = _anharmonic_first_order(
        freq[idx], mask[idx], de_mol[idx], temp)
    _, _, dh_anh_rt_ref_mol = _anharmonic_first_order(
        freq, mask, de_mol, t_ref_mol)
    dh_anh_kj = (dh_anh_rt * R_GAS * temp
                 - dh_anh_rt_ref_mol[idx] * R_GAS * H_REF_TEMP) / 1000.0

    # ---------------- 组合
    out["is_linear"] = lin_row.astype(int)
    out["n_vib_modes"] = np.where(lin_row, 4, 3)
    out["theta_v1"] = theta_v[:, 0]
    out["theta_v2"] = theta_v[:, 1]
    out["theta_v3"] = theta_v[:, 2]
    out["theta_v1_over_T"] = theta_v[:, 0] / temp
    out["theta_v2_over_T"] = theta_v[:, 1] / temp
    out["theta_v3_over_T"] = theta_v[:, 2] / temp

    # 线性用唯一转动常数 B；非线性用三个转动常数的几何平均
    out["theta_rot"] = np.where(lin_row, theta_b,
                                (theta_a * theta_b * theta_c) ** (1 / 3))
    out["theta_rot_over_T"] = out["theta_rot"] / temp

    ele = const[["Ele1", "Ele2", "Ele3"]].to_numpy(float)[idx]
    out["n_heavy_atoms"] = (ele > 1.5).sum(axis=1)
    out["re_mean"] = 0.5 * (const["re1/ Å"].to_numpy(float)[idx]
                            + const["re2/ Å"].to_numpy(float)[idx])
    r1 = const["re1/ Å"].to_numpy(float)[idx]
    r2 = const["re2/ Å"].to_numpy(float)[idx]
    out["re_asymmetry"] = np.abs(r1 - r2) / np.maximum(out["re_mean"], 1e-9)

    # ---------------- 解离能：D_e 与 D_0 分开，两者之差是 ΔZPE（≠ 分子零点能）
    de = const["De/eV"].to_numpy(float)[idx]
    d0 = const["D0/eV"].to_numpy(float)[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["de_in_kj"] = de * 96.485
        out["d0_in_kj"] = d0 * 96.485
        out["zpe_ev"] = de - d0
        out["zpe_over_de"] = np.where(de > 0, (de - d0) / de, np.nan)
        out["de_over_d0"] = np.where(d0 > 0, de / d0, np.nan)
        out["de_over_theta_v1"] = out["de_in_kj"] / (R_GAS * 1e-3 * out["theta_v1"])
        out["d0_over_theta_v1"] = out["d0_in_kj"] / (R_GAS * 1e-3 * out["theta_v1"])

    out["ele_neg_mean"] = const[["Ele1", "Ele2", "Ele3"]].to_numpy(float)[idx].mean(axis=1)
    out["ele_neg_range"] = (const[["Ele1", "Ele2", "Ele3"]].to_numpy(float)[idx].max(axis=1)
                            - const[["Ele1", "Ele2", "Ele3"]].to_numpy(float)[idx].min(axis=1))

    out["s_trans"] = s_trans
    out["s_rot"] = s_rot
    out["s_vib"] = s_vib
    out["cp_trans"] = cp_trans
    out["cp_rot"] = cp_rot
    out["cp_vib"] = cv_vib
    out["s_harmonic"] = s_trans + s_rot + s_vib
    # Cp 的合成要注意：平动的 Cp 已是 (3/2+1)R，转动的 Cp 与 Cv 相同
    # （线性 R、非线性 3/2R），所以这里**不再补一个 R** —— 补了就整体高估 8.3。
    out["cp_harmonic"] = cp_trans + cp_rot + cv_vib
    out["H_rrho"] = h_rrho
    out["phi_rrho"] = out["s_harmonic"] - 1000.0 * h_rrho / temp
    out["hvib_over_RT"] = h_over_rt
    out["ln_q_total"] = ln_q_trans + ln_q_rot + ln_q_vib

    # 一阶非谐物理基线（RRHO + Morse 1st-order perturbation，仅作物理对照）
    out["cp_anharm"] = out["cp_harmonic"] + dcp_anh
    out["s_anharm"] = out["s_harmonic"] + ds_anh
    out["H_anharm"] = h_rrho + dh_anh_kj
    out["phi_anharm"] = out["s_anharm"] - 1000.0 * out["H_anharm"] / temp

    # 电子数奇偶与最小基态自旋简并度下界（严格由原子序数 Z1+Z2+Z3 推出，零泄漏）：
    # 奇数电子分子必然为开壳层（最小简并度 g0 >= 2，贡献至少 R ln 2 = 5.763 J/mol/K）
    if {"number1", "number2", "number3"}.issubset(const.columns):
        z_tot_mol = (const["number1"].to_numpy(float)
                     + const["number2"].to_numpy(float)
                     + const["number3"].to_numpy(float))
        z_tot = np.rint(z_tot_mol[idx]).astype(int)
        odd_e = (z_tot % 2 == 1).astype(int)
        g0_par = np.where(odd_e == 1, 2.0, 1.0)
        out["total_electrons"] = z_tot
        out["is_odd_electron"] = odd_e
        out["g0_parity"] = g0_par
        out["s_harmonic_parity"] = out["s_harmonic"] + R_GAS * np.log(g0_par)
        out["phi_rrho_parity"] = out["s_harmonic_parity"] - 1000.0 * h_rrho / temp
    else:
        out["total_electrons"] = 0
        out["is_odd_electron"] = 0
        out["g0_parity"] = 1.0
        out["s_harmonic_parity"] = out["s_harmonic"]
        out["phi_rrho_parity"] = out["phi_rrho"]

    # 中心原子质量占比：中心原子 = 三个元素中"出现一次"且质量最大者
    out["mass_center_ratio"] = _center_mass_ratio(const)[idx]

    # ---------------- 电子态通道（L3，若主表提供 Q_el/g0）----------------
    # Q_el(T) = Σ g_i exp(−1.438777·E_i/T) 已在数据表里逐温度算好，这里只做
    # 无量纲派生：ln Q_el 是 lnQ 的可加分量，q_el_excess 衡量激发态打开程度。
    # 这些列**始终**产出（分层/加权/L3 解析层要用），但默认不进
    # FEATURE_COLUMNS（config.INCLUDE_ELECTRONIC_FEATURES=False），以免破坏
    # 「仅光谱常数」主口径的可比性。
    if "Q_el" in out.columns and "g0" in out.columns:
        q_el = pd.to_numeric(out["Q_el"], errors="coerce").to_numpy(float)
        g0 = pd.to_numeric(out["g0"], errors="coerce").to_numpy(float)
        q_el = np.where(np.isfinite(q_el) & (q_el > 0), q_el, 1.0)
        g0s = np.where(np.isfinite(g0) & (g0 > 0), g0, 1.0)
        out["ln_q_el"] = np.log(q_el)
        out["q_el_excess"] = np.maximum(q_el / g0s - 1.0, 0.0)
        out["g0"] = g0s
        out["has_elec_exc"] = (out["q_el_excess"]
                               > WEIGHT_ELEC_EXC_MIN).astype(float)
        out["ln_q_total_el"] = out["ln_q_total"] + out["ln_q_el"]
    else:
        # 当前 34 列主表没有电子态列：给中性占位，保证下游列名齐备、代码不分支。
        out["ln_q_el"] = 0.0
        out["q_el_excess"] = 0.0
        out["g0"] = 1.0
        out["has_elec_exc"] = 0.0
        out["ln_q_total_el"] = out["ln_q_total"]

    # ---- 温度坐标（不是解析派生量，是自变量本身）
    # 2026-11-25 把 36 个解析派生量从特征里删干净后，特征矩阵里一列带 T 的
    # 都没有了 —— H−H(T_r) 的 R² 当场掉到 0.004，因为「积分量」没法由一个
    # 只含分子常数的向量表达。温度必须留下：
    #   T/K    树模型表达阶跃/分段形状的基础
    #   ln_T   把 1/T 缩放的量（fG、lg K_f、Φ）线性化，树在 log 轴上更好切
    # 两者都是 T 的确定函数，与「解析配分函数派生量」是两件事。
    if "T/K" in out.columns:
        out["ln_T"] = np.log(out["T/K"].to_numpy(float))
    return out


def _center_mass_ratio(const: pd.DataFrame) -> np.ndarray:
    """中心原子质量 / 总质量。

    数据表的原子位置不统一（CO₂ 写作 O–C–O，H₂O 写作 O–H–H），不能按列取。
    这里用元素计数：出现一次的那个元素视作中心原子；若三个都出现一次
    （HCN、OCS 这类），取质量最大的作为中心（对 HCN 是 C，对 OCS 是 C）。
    """
    m_cols = ["M1", "M2", "M3"]
    e_cols = ["Ele1", "Ele2", "Ele3"]
    out = np.empty(len(const))
    for i, (_, row) in enumerate(const.iterrows()):
        masses = np.array([row[c] for c in m_cols], float)
        eles = [row[c] for c in e_cols]
        uniq, counts = np.unique(eles, return_counts=True)
        single = [e for e, c in zip(uniq, counts) if c == 1]
        if len(single) == 1:
            j = eles.index(single[0])
        else:
            j = int(np.argmax(masses))
        out[i] = masses[j] / masses.sum()
    return out


def harmonic_reference(df: pd.DataFrame) -> pd.DataFrame:
    """返回解析近似的两个参考列（S、Cp）。

    两个用途：
    * 作图：零训练的对照曲线；
    * 训练：Cp / S / Φ / H−H(Tr) 四条曲线的闭式 RRHO 残差基线
      （本函数只返回 S、Cp 两列；Φ/H−H 由 ``baselines`` 的 phi_rrho/H_rrho 给出，
      见 ``config.RESIDUAL_BASELINE`` 与
      ``residual.ResidualRegressor``）。

    只依赖光谱常数与 T，不含目标值，测试行同样可算，不构成标签泄漏。
    """
    f = build_physics_features(df) if "s_harmonic" not in df else df
    return pd.DataFrame({
        "molecule": f["molecule"].to_numpy(),
        "T/K": f["T/K"].to_numpy(float),
        "S_harmonic": f["s_harmonic"].to_numpy(float),
        "Cp_harmonic": f["cp_harmonic"].to_numpy(float),
    })


def diagnostic_table(df: pd.DataFrame) -> pd.DataFrame:
    """解析近似 vs 实测的逐目标 R²（当前只返回 S / Cp 两项）。"""
    f = build_physics_features(df)
    rows = []
    from sklearn.metrics import mean_absolute_error, r2_score
    pairs = [("S", "s_harmonic"), ("Cp", "cp_harmonic")]
    for tgt, pred in pairs:
        y, p = f[tgt].to_numpy(float), f[pred].to_numpy(float)
        rows.append(dict(target=tgt, r2=r2_score(y, p),
                         mae=mean_absolute_error(y, p),
                         bias=float(np.mean(p - y)),
                         unit=TARGETS[tgt]["unit"]))
    return pd.DataFrame(rows)


__all__ = ["build_physics_features", "harmonic_reference", "diagnostic_table",
           "is_linear", "symmetry_number", "vibration_frequencies"]
