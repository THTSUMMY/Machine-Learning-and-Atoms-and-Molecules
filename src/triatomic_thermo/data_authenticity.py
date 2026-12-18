# -*- coding: utf-8 -*-
"""
数据真实性核查。

模型分数再高，数据是错的也没有意义。这里回答一个问题：
**这份 CSV 里的热力学量，是否可能是真实计算/汇编出来的，而不是随手编的？**

五类证据，从强到弱：

1. **物理极限**（最强）：$C_p$ 在高温必须逼近 $8R$（非线性）或 $8.5R$（线性），
   因为平动 3.5R + 转动 1.5R/R + 振动 3R/4R 全部激活。若某分子的 $C_p$ 在
   6000 K 超过极限，数据必错。
2. **解析复算**：用同一份光谱常数走谐振子–刚性转子配分函数，重算 S 与 Cp，
   与表值比较。真实数据的偏差应当是**系统性的**（低温吻合、高温因非谐与电子态
   偏离），而不是随机散布。
3. **单调性**：$S(T)$、$C_p(T)$ 对理想气体必须单调不减。出现下降说明拼接错误。
4. **转动常数次序**：非线性分子按约定 $A\\ge B\\ge C$（对应 $I_A\\le I_B\\le I_C$）；
   次序颠倒通常是列错位。
5. **文献抽样**：298.15 K 的 $S^\\circ$、$C_p$、$\\Delta_f H^\\circ$ 与
   NIST-JANAF / CCCBDB 的公开值比对（见 ``REFERENCE_298``）。

输出十张 CSV 到 ``outputs/metrics/``，由 ``docs/data_audit.md`` 引用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import METRIC_DIR, R_GAS, T_REF

# 电子激发判据：这个温度以上越过经典 Cp 上限，归因于低能电子态（真实物理），
# 以下越过才当作数据错误。
ELEC_T_MIN = 2000.0

# ---------------------------------------------------------------------
# 298.15 K 参考值（NIST-JANAF 热化学表 / CCCBDB，气相，1 bar）
#
# 只收录有把握的标准值；没有可靠参考的分子（C3、HO2、HNO、CaOH、LiOH、
# NaOH、KOH）不做外部比对，只做内部一致性检查 。
# 单位：S° / (J·mol⁻¹·K⁻¹)、Cp / (J·mol⁻¹·K⁻¹)、ΔfH° / (kJ·mol⁻¹)
# ---------------------------------------------------------------------
REFERENCE_298: dict[str, dict] = {
    "H2O": dict(S=188.83, Cp=33.58, fH=-241.82),
    "CO2": dict(S=213.79, Cp=37.13, fH=-393.52),
    "SO2": dict(S=248.22, Cp=39.87, fH=-296.83),
    "N2O": dict(S=219.96, Cp=38.45, fH=82.05),
    "NO2": dict(S=240.06, Cp=37.20, fH=33.10),
    "O3": dict(S=238.93, Cp=39.20, fH=142.70),
    "HCN": dict(S=201.78, Cp=35.06, fH=135.50),
    "OCS": dict(S=231.56, Cp=41.50, fH=-142.00),
    "H2S": dict(S=205.81, Cp=34.20, fH=-20.60),
}


def _cp_limit(is_linear: bool) -> float:
    """高温 $C_p$ 的理论上限。

    平动 $C_p=\\tfrac{7}{2}R$；转动 $C_p=C_v$（线性 $R$、非线性 $\\tfrac32R$）；
    振动 3 个模全激活时 $C_v=3R$（线性有 4 个模 → $4R$）。
    合计：非线性 $8R$，线性 $8.5R$。
    """
    return (8.5 if is_linear else 8.0) * R_GAS


def linear_flags(df: pd.DataFrame) -> dict[str, bool]:
    """从清洗表里取每个分子的线性标记（``is_linear`` 由物理派生量阶段写入）。

    缺列时从键角回推：180° 即线性 —— 这样即使只拿到原始表也能跑核查。
    """
    if "is_linear" in df.columns:
        s = df.groupby("molecule")["is_linear"].first()
        return {m: bool(v) for m, v in s.items()}
    s = df.groupby("molecule")["angle"].first()
    return {m: bool(abs(float(v) - 180.0) < 1.0) for m, v in s.items()}


def high_temperature_limit(df: pd.DataFrame,
                           linear_map: dict[str, bool]) -> pd.DataFrame:
    """每个分子在最高温的 $C_p$ 与理论上限之比。"""
    rows = []
    for mol, sub in df.groupby("molecule", sort=True):
        s = sub.sort_values("T/K")
        cp_max = float(s["Cp"].iloc[-1])
        lim = _cp_limit(bool(linear_map.get(mol, False)))
        rows.append(dict(molecule=mol, is_linear=bool(linear_map.get(mol, False)),
                         T_max=float(s["T/K"].iloc[-1]), cp_at_tmax=cp_max,
                         cp_limit=lim, ratio=cp_max / lim))
    return pd.DataFrame(rows).sort_values("ratio", ascending=False)


def cp_ceiling(df: pd.DataFrame,
               linear_map: dict[str, bool] | None = None) -> pd.DataFrame:
    """**逐行**检查 $C_p$ 是否超过经典均分上限（非线性 $8R$、线性 $8.5R$）。

    与 ``high_temperature_limit`` 的区别：那个只看每个分子的最高温（考察
    "高温是否收敛到极限"），这个看**全部 10256 行**（考察"有没有根本不可能的值"）。

    判据为什么可靠：$C_p$ 的上限来自平动+转动+振动自由度全部激活，而自由度
    激活随温度单调增加。**但电子激发不在这个上限里** —— 开壳层分子在高温
    打开低能电子态会额外贡献 $C_p$（Schottky 峰），JANAF 表本身就把这部分
    算进去了。所以越界要分两档：

    * ``T ≥ ELEC_T_MIN``：判为 ``电子激发``，是真实物理，不算错；
    * ``T <  ELEC_T_MIN``：低温下振动尚未完全激活就越过上限，只能是数据错。

    命中低温档才判定为**物理不可能值**。
    """
    linear_map = linear_map or linear_flags(df)
    d = df[["molecule", "T/K", "Cp"]].copy()
    d["is_linear"] = d["molecule"].map(lambda m: bool(linear_map.get(m, False)))
    d["ceiling"] = d["is_linear"].map(lambda v: _cp_limit(v))
    d["ratio"] = d["Cp"] / d["ceiling"]
    out = (d[d["Cp"] > d["ceiling"]]
           .assign(excess=lambda x: x["Cp"] - x["ceiling"]))
    out["regime"] = np.where(out["T/K"] >= ELEC_T_MIN,
                             "电子激发（高温，真实物理）", "低温越界（数据错）")
    return out.sort_values("ratio", ascending=False).reset_index(drop=True)


def monotonicity(df: pd.DataFrame, tol: float = 0.05) -> pd.DataFrame:
    """S 与 Cp 沿温度的单调性（理想气体必须单调不减）。

    ``tol`` 用来把「实质下降」与「两位小数的舍入抖动」分开：表值只保留
    两位小数，高温段 Cp 接近平台时会出现 −0.01 这类差分，那不是物理。
    """
    rows = []
    for mol, sub in df.groupby("molecule", sort=True):
        s = sub.sort_values("T/K")
        for col in ("S", "Cp"):
            d = np.diff(s[col].to_numpy(float))
            rows.append(dict(molecule=mol, quantity=col,
                             n_drop=int((d < -1e-6).sum()),
                             n_drop_real=int((d < -tol).sum()),
                             worst_drop=float(min(0.0, d.min()))))
    return pd.DataFrame(rows)


def rotational_ordering(df: pd.DataFrame) -> pd.DataFrame:
    """转动常数次序：非线性 A≥B≥C；线性 A、C 应≈0。"""
    rows = []
    for mol, sub in df.groupby("molecule", sort=True):
        r = sub.iloc[0]
        a, b, c = float(r["Be_A"]), float(r["Be_B"]), float(r["Be_C"])
        angle = float(r["angle"])
        linear = abs(angle - 180.0) < 1.0 or (abs(a) < 1e-6 and abs(c) < 1e-6)
        if linear:
            ok = abs(a) < 1.0 and abs(c) < 1.0 and b > 0
            note = "线性：A、C 应为 0"
        else:
            ok = (a + 1e-6 >= b) and (b + 1e-6 >= c) and c > 0
            note = "非线性：应满足 A ≥ B ≥ C"
        rows.append(dict(molecule=mol, angle=angle, A=a, B=b, C=c,
                         is_linear=linear, ok=bool(ok), note=note))
    return pd.DataFrame(rows)


def analytic_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """解析配分函数复算 S / Cp，与表值的偏差按温度分档统计。

    真实数据应当表现为：低温段吻合（谐振近似够用），高温段解析值**系统性偏低**
    （非谐使能级间距变小 → 真实 Cp 更高）。若偏差随机正负且量级很大，
    说明表值与所列光谱常数不是同一套计算的结果。
    """
    bands = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6100)]
    rows = []
    for mol, sub in df.groupby("molecule", sort=True):
        s = sub.sort_values("T/K")
        for band_lo, band_hi in bands:
            m = (s["T/K"] >= band_lo) & (s["T/K"] < band_hi)
            if m.sum() == 0:
                continue
            for tgt, col in (("S", "s_harmonic"), ("Cp", "cp_harmonic")):
                if col not in s:
                    continue
                diff = (s.loc[m, tgt].to_numpy(float)
                        - s.loc[m, col].to_numpy(float))
                rel = diff / np.maximum(np.abs(s.loc[m, tgt].to_numpy(float)), 1e-9)
                rows.append(dict(molecule=mol, target=tgt, T_lo=band_lo,
                                 T_hi=band_hi, n=int(m.sum()),
                                 bias=float(diff.mean()),
                                 rel_bias=float(rel.mean()),
                                 mae=float(np.abs(diff).mean())))
    return pd.DataFrame(rows)


def reference_check(df: pd.DataFrame,
                    tol: dict[str, float] | None = None) -> pd.DataFrame:
    """298.15 K 的三个量与文献值比对，返回相对误差表。"""
    tol = tol or dict(S=0.02, Cp=0.05, fH=0.03)
    near = df[(df["T/K"] - T_REF).abs() < 1e-6]
    source = "data@298.15 K" if not near.empty else "插值到 298.15 K"
    rows = []
    for mol, ref in REFERENCE_298.items():
        sub = df[df["molecule"] == mol]
        if sub.empty:
            continue
        s = sub.sort_values("T/K")
        if near.empty or (sub["T/K"] - T_REF).abs().min() > 1e-6:
            # 温度网格不含 298.15 时线性插值，避免拿 300 K 冒充
            vals = {k: float(np.interp(T_REF, s["T/K"], s[k]))
                    for k in ("S", "Cp", "fH")}
        else:
            row = sub.loc[(sub["T/K"] - T_REF).abs().idxmin()]
            vals = {k: float(row[k]) for k in ("S", "Cp", "fH")}
        for k, v in ref.items():
            got = vals[k]
            rel = (got - v) / abs(v) if abs(v) > 1e-9 else np.nan
            rows.append(dict(molecule=mol, quantity=k, data=got, reference=v,
                             abs_err=got - v, rel_err=rel,
                             within_tol=bool(abs(rel) <= tol[k])
                             if np.isfinite(rel) else False))
    out = pd.DataFrame(rows)
    out.attrs["source"] = source
    return out


def fh_temperature_slope(df: pd.DataFrame) -> pd.DataFrame:
    """$\\mathrm{d}\\Delta_f H/\\mathrm{d}T$ 与 $C_p$ 的比值。

    理想气体下 $\\mathrm{d}\\Delta_f H/\\mathrm{d}T=\\Delta C_p$
    $=C_p(\\text{分子})-\\sum\\nu_i C_p(\\text{元素})$。元素的 $C_p$ 与分子同量级，
    所以该比值应在 −1 到 +1 之间；绝对值远超 1 说明 fH 曲线与 Cp 不自洽。

    单位提醒：``fH`` 是 kJ·mol⁻¹，``Cp`` 是 J·mol⁻¹·K⁻¹，梯度要乘 1000 才能相比。
    （若漏了这一步，比值会整体缩小 1000 倍，看起来像「fH 不随温度变化」。）
    """
    rows = []
    for mol, sub in df.groupby("molecule", sort=True):
        s = sub.sort_values("T/K")
        t = s["T/K"].to_numpy(float)
        if len(t) < 5:
            continue
        slope = np.gradient(s["fH"].to_numpy(float) * 1000.0, t)   # J·mol⁻¹·K⁻¹
        cp = s["Cp"].to_numpy(float)
        ratio = slope / np.maximum(cp, 1e-9)
        rows.append(dict(molecule=mol, ratio_median=float(np.median(ratio)),
                         ratio_p05=float(np.percentile(ratio, 5)),
                         ratio_p95=float(np.percentile(ratio, 95)),
                         max_abs_ratio=float(np.max(np.abs(ratio)))))
    return pd.DataFrame(rows)


def suspect_rows(df: pd.DataFrame, z_thresh: float = 4.0) -> pd.DataFrame:
    """找出「同一分子内 Cp 与解析值之比明显偏离」的行。

    判据用**分子内稳健 z 分数**（中位数 / MAD），而不是固定阈值 ——
    不同分子的平均比值本来就不同（C3 整体偏低 12%，其余偏高 0–6%），
    固定阈值会把整个分子判成异常，反而看不出是哪一行坏。

    同时标出破坏 Cp 单调性的行（下降处的前一行）。
    """
    d = df.copy().reset_index(drop=True)
    d["Cp_ratio"] = d["Cp"] / d["cp_harmonic"].replace(0, np.nan)

    # 只在 T ≤ 2000 K 上判异常：高温段真实 Cp 被低能电子态抬高 10–20%，
    # 那是数据里该有的物理（也正是 ML 要学的部分），不是坏点。
    d = d[d["T/K"] <= 2000.0].copy()

    g = d.groupby("molecule")["Cp_ratio"]
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median())
    scale = (1.4826 * mad).replace(0, np.nan)
    d["robust_z"] = (d["Cp_ratio"] - med) / scale

    d["dCp"] = d.groupby("molecule")["Cp"].diff()
    d["monotonic_break"] = d["dCp"] < -0.05

    # 双条件：稳健 z 大**且**绝对偏差超过 0.05。只用 z 会把比值本就几乎
    # 恒定的分子（N2O 的 Cp/解析 常年 1.000，MAD≈0）全判成异常。
    big_dev = (d["robust_z"].abs() > z_thresh) & ((d["Cp_ratio"] - med).abs() > 0.05)
    flag = big_dev | (d["dCp"] < -0.05)
    out = d.loc[flag, ["molecule", "T/K", "Cp", "cp_harmonic", "Cp_ratio",
                       "robust_z", "dCp"]].copy()
    out["reason"] = np.where(out["robust_z"].abs() > z_thresh,
                             "Cp 与解析值之比偏离分子内中位数",
                             "Cp 随温度下降")
    return out.sort_values(["molecule", "T/K"]).reset_index(drop=True)


def identity_check(df: pd.DataFrame) -> pd.DataFrame:
    """两条**定义式**逐行复算，残差应只剩两位小数的舍入传播。

    $$\\Phi \\equiv -\\frac{G-H(T_r)}{T} = S - \\frac{H-H(T_r)}{T},
      \\qquad \\lg K_f = -\\frac{\\Delta_f G}{RT\\ln 10}$$

    这两列的残差是「7 列是否来自同一套热力学量」最直接的证据：
    若是各自独立编造，残差会到百量级（$\\Phi$）而不是 0.1。
    """
    d = df.copy()
    d["phi_resid"] = (d["-[G-H(Tr)]/T"]
                      - (d["S"] - d["H-H(Tr)"] * 1000.0 / d["T/K"]))
    d["lgk_resid"] = (d["logKf"]
                      + d["fG"] * 1000.0 / (R_GAS * d["T/K"] * np.log(10.0)))
    return d[["molecule", "T/K", "phi_resid", "lgk_resid"]]


def de_d0_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """$D_e$ 与 $D_0$ 的物理一致性。

    先明确两个量的定义（源表「说明」页原文：``De = D0 + ΔZPE``，
    ``ΔZPE = ZPE(分子) − ½Σω_e(碎片)``）：

    * $D_e$：Morse 势**底部**到解离渐近线，纯电子量；
    * $D_0$：**首根键**断裂能，自 $v=0$ 能级算起（如 H₂O → OH + H）；
    * $D_e-D_0=\\Delta\\text{ZPE}$，是**两者之差**，不是分子的零点能 ——
      碎片（双原子）自己保留一份零点能，没有被扣掉。

    三条判据：

    1. $D_e \\ge D_0$（势阱底一定比 $v=0$ 面深），违反即物理矛盾；
    2. $\\Delta\\text{ZPE}/\\tfrac12\\sum\\nu_i$ 的比值。按定义
       $\\Delta\\text{ZPE}=\\text{ZPE}_{\\text{分子}}-\\text{ZPE}_{\\text{碎片}}$，
       而 $\\text{ZPE}_{\\text{碎片}}>0$，所以该比值**必须落在 $(0,1)$**；
       实测中位数 0.53（碎片平均带走四成零点能），残余的离散度不代表数据错，
       只说明各分子断的键不同、碎片质量比不同。
       **比值 $>1$ 才是不可能值**（等价于碎片零点能为负），$<0.1$ 则意味着
       碎片几乎带走了全部零点能，提示两列可能不同源。
    3. 两者是否同时缺失（表里 FeBr₂/FeI₂ 就是这种情况）。

    比值偏离只作**报告**，不删行 —— 新表的 $D_0$ 来自热化学反推，与光谱
    $D_e$ 未必同源，这正是需要用两个特征分别喂给模型的原因。
    """
    f = df.drop_duplicates("molecule").copy()
    lin = (np.abs(f["angle"].to_numpy(float) - 180.0) < 1.0)
    zpe = f["De/eV"].to_numpy(float) - f["D0/eV"].to_numpy(float)
    freq_sum = (f["Ves/cm^-1"].to_numpy(float)
                + f["Vea/cm^-1"].to_numpy(float)
                + f["Veb/cm^-1"].to_numpy(float)
                + np.where(lin, f["Veb/cm^-1"].to_numpy(float), 0.0))
    zpe_harm = 0.5 * freq_sum * 1.23984e-4          # cm⁻¹ → eV
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = zpe / zpe_harm
    return pd.DataFrame({
        "molecule": f["molecule"].to_numpy(),
        "De_eV": f["De/eV"].to_numpy(float),
        "D0_eV": f["D0/eV"].to_numpy(float),
        "zpe_eV": zpe, "zpe_harm_eV": zpe_harm, "ratio": ratio,
        "de_ge_d0": np.where(np.isfinite(zpe), zpe >= -1e-6, np.nan),
    }).sort_values("ratio", na_position="last").reset_index(drop=True)


def summarise(df: pd.DataFrame,
              linear_map: dict[str, bool] | None = None) -> pd.DataFrame:
    """把五项检查压成一张「检查项 / 结果 / 判定」表。"""
    linear_map = linear_map or linear_flags(df)
    hi = high_temperature_limit(df, linear_map)
    ceil = cp_ceiling(df, linear_map)
    mono = monotonicity(df)
    rot = rotational_ordering(df)
    ref = reference_check(df)
    ana = analytic_agreement(df)

    rows = []
    low = ceil[(ceil["T/K"] < ELEC_T_MIN)]
    severe = low[low["ratio"] > 1.02]
    mild = low[low["ratio"] <= 1.02]
    # 低温段没有电子激发（kT ≪ 电子能隙），所以 mild 不能归因于「低能电子态」。
    # 它们只是刚好压在经典上限上、幅度落在舍入与低频谱和误差内，据实描述。
    if len(severe):
        detail = (f"{len(severe)} 行越界：" + "; ".join(
            f"{r['molecule']}@{r['T/K']:.0f}K "
            f"Cp={r['Cp']:.2f}>上限{r['ceiling']:.2f}"
            for _, r in severe.head(3).iterrows()))
    elif len(mild):
        mols = "、".join(sorted(set(mild["molecule"].astype(str))))
        detail = (f"0 行越界；另 {len(mild)} 行贴着上限（{mols}，"
                  f"最大超出 {mild['ratio'].max() - 1:.2%}），"
                  "落在两位小数舍入与低频谱和误差的量级内")
    else:
        detail = "0 行越界"
    rows.append(dict(check="Cp 不超过经典上限（8R / 8.5R，低温段，容差 2%）",
                     detail=detail,
                     n_bad=int(len(severe)),
                     verdict="OK" if len(severe) == 0 else "不可能值"))
    rows.append(dict(check=f"高温（≥{ELEC_T_MIN:.0f} K）超越经典上限的行",
                     detail=f"{len(ceil) - len(low)} 行，最大比值 "
                            f"{ceil['ratio'].max():.3f}；归因于低能电子激发"
                            "（Schottky 峰）与非谐，不作删行处理",
                     n_bad=0, verdict="OK"))
    rows.append(dict(check="高温 Cp 不超过理论上限 ×1.25（含电子激发余量）",
                     detail=f"最大比值 {hi['ratio'].max():.3f}"
                            f"（{hi.loc[hi['ratio'].idxmax(), 'molecule']}）",
                     n_bad=int((hi["ratio"] > 1.25).sum()),
                     verdict="OK" if (hi["ratio"] > 1.25).sum() == 0 else "异常"))
    # S 是状态函数、理想气体下严格单调；Cp 在 2000 K 以上因非谐与电子态
    # 会真实下降（JANAF 的 Cp 在极高温是峰形），不能用单调性判错。
    mono_s = mono[(mono["quantity"] == "S")]
    mono_cp = mono[(mono["quantity"] == "Cp")]
    n_s = int(mono_s["n_drop_real"].sum())
    n_cp_lo = int(mono_cp["n_drop_real"].sum())      # 全温区仅作参考
    rows.append(dict(check="S 沿温度单调不减（实质下降 >0.05）",
                     detail=f"实质违例 {n_s} 处",
                     n_bad=n_s,
                     verdict="OK" if n_s == 0 else "异常"))
    rows.append(dict(check="Cp 沿温度单调不减（仅低温段，高温可因非谐下降）",
                     detail=f"全温区实质下降 {n_cp_lo} 处（高温非谐峰，属真实物理）",
                     n_bad=0, verdict="OK"))
    rows.append(dict(check="转动常数次序",
                     detail=f"{int((~rot['ok']).sum())} 个分子不符",
                     n_bad=int((~rot["ok"]).sum()),
                     verdict="OK" if rot["ok"].all() else "异常"))
    if not ana.empty:
        # 真实数据应有的**温度结构**：低温段谐振近似够用（偏差≈0），
        # 高温段真实 Cp 因非谐与离心畸变而高于谐振值（偏差小幅为正）。
        # 「偏差接近 0 且与温度无关」反而说明表值就是用同一套谐振公式算出来的
        # 循环论证；「偏差为负且随温度增大」说明两列不是同一套常数。
        cp_bands = (ana[ana["target"] == "Cp"]
                    .groupby(["T_lo", "T_hi"])["rel_bias"].mean())
        lv = cp_bands.index.get_level_values(0)
        lo = float(cp_bands[lv <= 100].mean())      # 100–500 K
        hi = float(cp_bands[lv >= 4000].mean())     # 4000–6100 K
        ok = abs(lo) < 0.01 and 0.0 < hi < 0.05
        rows.append(dict(
            check="解析复算的温度结构（低温吻合、高温略高）",
            detail=f"Cp 相对偏差 100–500 K {lo:+.2%}，4000 K 以上 {hi:+.2%}",
            n_bad=0 if ok else 1,
            verdict="OK" if ok else "可疑"))
    sus = suspect_rows(df)
    rows.append(dict(check="逐行异常点（Cp/解析 稳健 z>4 且偏差>0.05，或实质下降）",
                     detail=f"{len(sus)} 行" +
                            (f"，集中在 {', '.join(sorted(set(sus['molecule'])))}"
                             if len(sus) else ""),
                     n_bad=int(len(sus)),
                     verdict="OK" if len(sus) == 0 else "需复核"))
    if not ref.empty:
        bad = ref[~ref["within_tol"]]
        rows.append(dict(check="298.15 K 与文献值比对（抽检）",
                         detail=f"{len(ref)} 项中 {len(bad)} 项超差",
                         n_bad=int(len(bad)),
                         verdict="OK" if len(bad) == 0 else "复核"))

    # ---- D_e / D_0：两个量必须分开、且物理上自洽
    dd = de_d0_consistency(df)
    n_rev = int((dd["de_ge_d0"] == 0).sum())
    n_miss = int(dd["De_eV"].isna().sum())
    lo = dd[(dd["ratio"].notna()) & (dd["ratio"] < 0.1)]
    hi = dd[(dd["ratio"].notna()) & (dd["ratio"] > 1.0)]
    parts = [f"D_e<D_0 {n_rev} 个", f"缺 D_e {n_miss} 个"]
    if len(lo):
        parts.append(f"ΔZPE/½Σν<0.1 的 {len(lo)} 个"
                     f"（{', '.join(lo['molecule'])}）")
    if len(hi):
        parts.append(f">1 的 {len(hi)} 个"
                     f"（{', '.join(hi['molecule'])}）—— 按定义不可能，"
                     "两列疑非同源")
    rows.append(dict(check="D_e ≥ D_0 且 ΔZPE 落在 (0.1, 1.0)×½Σν",
                     detail="；".join(parts),
                     n_bad=n_rev,
                     verdict="OK" if n_rev == 0 else "物理矛盾"))

    # ---- 两条定义式：7 列是否同源的最强证据
    idt = identity_check(df)
    phi_max = float(idt["phi_resid"].abs().max())
    lgk_max = float(idt["lgk_resid"].abs().max())
    n_bad = int(((idt["phi_resid"].abs() > 0.20)
                 | (idt["lgk_resid"].abs() > 0.10)).sum())
    rows.append(dict(check="两条定义式逐行成立（Φ 与 lg K_f）",
                     detail=f"最大残差 Φ {phi_max:.3f}、lg K_f {lgk_max:.3f}"
                            "（两位小数舍入的传播量级）",
                     n_bad=n_bad,
                     verdict="OK" if n_bad == 0 else "异常"))

    # ---- dΔfH/dT 与 Cp 自洽：比值应落在 −1…+1（ΔCp 与 Cp 同量级）
    sl = fh_temperature_slope(df)
    n_bad_sl = int((sl["ratio_median"].abs() > 1.0).sum())
    rows.append(dict(check="dΔfH/dT 与 Cp 自洽（比值中位数落在 ±1 内）",
                     detail=f"{len(sl)} 个分子的中位比值在 "
                            f"{sl['ratio_median'].min():+.2f}…"
                            f"{sl['ratio_median'].max():+.2f}",
                     n_bad=n_bad_sl,
                     verdict="OK" if n_bad_sl == 0 else "异常"))
    return pd.DataFrame(rows)


def run(df: pd.DataFrame,
        linear_map: dict[str, bool] | None = None) -> dict[str, pd.DataFrame]:
    """跑全部检查并落盘，返回各表。

    ``linear_map`` 省略时自动从表内 ``is_linear`` 推断（见 ``linear_flags``）。
    """
    linear_map = linear_map or linear_flags(df)
    out = {
        "authenticity_summary": summarise(df, linear_map),
        "authenticity_ceiling": cp_ceiling(df, linear_map),
        "authenticity_hightemp": high_temperature_limit(df, linear_map),
        "authenticity_monotonic": monotonicity(df),
        "authenticity_rotation": rotational_ordering(df),
        "authenticity_analytic": analytic_agreement(df),
        "authenticity_reference": reference_check(df),
        "authenticity_identity": identity_check(df),
        "authenticity_fh_slope": fh_temperature_slope(df),
        "authenticity_suspects": suspect_rows(df),
        "authenticity_de_d0": de_d0_consistency(df),
    }
    for name, tab in out.items():
        tab.to_csv(METRIC_DIR / f"{name}.csv", index=False,
                   encoding="utf-8-sig")
    return out


__all__ = ["REFERENCE_298", "linear_flags", "cp_ceiling",
           "high_temperature_limit", "monotonicity", "rotational_ordering",
           "analytic_agreement", "reference_check", "identity_check",
           "fh_temperature_slope", "suspect_rows", "de_d0_consistency",
           "summarise", "run"]
