# -*- coding: utf-8 -*-
"""
按物理机制分层的评估子集 —— 比只做 GroupKFold 信息量大得多。

出处
----
A 论文（Sim Poly）按相互作用类型造了 PolyPack / PolyDiss / PolyCrop 三个
子集，并在适用域上吃了亏：MACE-OFF 因**没训过 Si** 必须排除含硅聚合物。
本工程对应的做法是把 159 个分子按机制切开单独报：

    几何        线性 / 非线性（转动自由度 3.5R vs 4R，Cp 平台不同）
    元素        含金属 / 不含金属
    电子激发    Q_el 全量程极差 > 阈值 / 基态主导
    低温陡升    解析 L0 在低温段最不够用的一批（用户点名 + 自动 Top-N）
    适用域      按元素组成留一族分子（leave-element-out）

分层不是"多算几个平均数"，而是回答「模型在哪一类分子上失效」——
全局 GroupKFold 的 R² 会把含金属重卤化物的失败平均掉（它们数量少）。

关键发现（当前表实测；电子态列存在时）
----------------------
Q_el **幅度**最大的一批确实是过渡金属卤化物（MoBr₂/MoI₂ 从 1 涨到
20.6，NiCl₂ 有 15 个电子态），但按"是否有显著激发"二分后，63 个分子里
含金属 31 / 不含金属 32 —— 两层**几乎不相关**（CHF、CN₂、O₃ 这类开壳层
非金属分子 g0>1 也会激发）。所以「含金属」与「电子激发」捕捉的是不同
机制，分层不能互相替代，必须都报。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (ELEMENT_HOLDOUT_ELEMENTS, LOW_T_MAX, METAL_ELEMENTS,
                     STEEP_MOLECULES, STEEP_TOP_N, WEIGHT_ELEC_EXC_MIN)

__all__ = ["molecule_strata", "low_temp_steep_set", "element_holdout_splits",
           "stratified_summary", "STRATA_DIMENSIONS"]

# 分层维度：(显示名, 列名, 取值→标签)
STRATA_DIMENSIONS = [
    ("几何", "is_linear", {0: "非线性", 1: "线性"}),
    ("元素", "has_metal", {0: "不含金属", 1: "含金属"}),
    ("电子激发", "has_elec_exc", {0: "基态主导", 1: "激发显著"}),
    ("低温陡升", "is_steep", {0: "其余", 1: "陡升段难拟合"}),
]


def low_temp_steep_set(df: pd.DataFrame, top_n: int = STEEP_TOP_N) -> set[str]:
    """挑出低温陡升段最难拟合的分子。

    用两个口径取**并集**：
    * 用户/文献点名的一批（``config.STEEP_MOLECULES``，Shomate 拟合最差）；
    * 按数据自动挑 Top-N：低温段（T ≤ LOW_T_MAX）解析 L0 的平均绝对残差
      ``|Cp − cp_harmonic|`` 最大者。这个量直接度量"谐振子-刚性转子在
      低温解冻段不够用"的程度，比单看 Cp 上升幅度更贴近建模难度。

    OAlH 以 HAlO 名称出现，点名清单用 HAlO；若表里仍出现 OAlH，
    会按数据口径自动覆盖。
    """
    need = {"molecule", "T/K", "Cp", "cp_harmonic"}
    if not need.issubset(df.columns):
        return set(STEEP_MOLECULES)
    low = df[df["T/K"] <= LOW_T_MAX]
    score = (low.assign(err=lambda x: (x["Cp"] - x["cp_harmonic"]).abs())
             .groupby("molecule")["err"].mean().dropna())
    auto = set(score.sort_values(ascending=False).head(top_n).index)
    named = {m for m in STEEP_MOLECULES if m in set(df["molecule"])}
    return auto | named


def molecule_strata(df: pd.DataFrame) -> pd.DataFrame:
    """每分子一行的分层标签表。

    输出列：
      ``molecule, n_T, is_linear, has_metal, has_elec_exc, g0,
        n_elec_states, low_t_rise, low_t_l0_mae, is_steep, elements``
      外加 ``elem_<E>`` 布尔列（``ELEMENT_HOLDOUT_ELEMENTS``）。
    """
    first = df.drop_duplicates("molecule").set_index("molecule")
    out = pd.DataFrame(index=first.index)
    out["n_T"] = df.groupby("molecule").size()

    # 几何：清洗表已有 is_linear（由 angle / Be 判据算出）
    if "is_linear" in first.columns:
        out["is_linear"] = first["is_linear"].astype(int)
    else:
        out["is_linear"] = (first["angle"].to_numpy(float) > 179.0).astype(int)

    # 元素组成 → 含金属判定、元素清单
    atom_cols = [c for c in ("Atom1", "Atom2", "Atom3") if c in first.columns]
    elems = {}
    for m, row in first.iterrows():
        es = tuple(sorted({str(row[c]).strip() for c in atom_cols
                           if pd.notna(row[c])}))
        elems[m] = es
    out["elements"] = pd.Series({m: ",".join(e) for m, e in elems.items()})
    out["has_metal"] = pd.Series(
        {m: int(any(e in METAL_ELEMENTS for e in es)) for m, es in elems.items()})

    # 电子激发：分子内 q_el_excess 的最大值（Q_el 逐温度，取峰值）
    if "q_el_excess" in df.columns:
        exc = df.groupby("molecule")["q_el_excess"].max()
        out["has_elec_exc"] = (exc > WEIGHT_ELEC_EXC_MIN).astype(int)
    elif "Q_el" in df.columns and "g0" in df.columns:
        spread = df.groupby("molecule")["Q_el"].max() - df.groupby("molecule")["Q_el"].min()
        out["has_elec_exc"] = (spread > 0.01).astype(int)
    else:
        out["has_elec_exc"] = 0
    out["g0"] = (first["g0"] if "g0" in first.columns
                 else pd.Series(1.0, index=out.index))
    out["n_elec_states"] = (first["n_elec_states"] if "n_elec_states" in first.columns
                            else pd.Series(np.nan, index=out.index))

    # 低温陡升：物理上升幅度 + 解析 L0 的平均绝对残差
    low = df[df["T/K"] <= LOW_T_MAX]
    if "cp_harmonic" in low.columns:
        out["low_t_l0_mae"] = (low.assign(
            err=lambda x: (x["Cp"] - x["cp_harmonic"]).abs())
            .groupby("molecule")["err"].mean())
    else:
        out["low_t_l0_mae"] = np.nan
    rise = (low.sort_values("T/K").groupby("molecule")["Cp"]
            .agg(lambda s: float(s.iloc[-1] - s.iloc[0])))
    out["low_t_rise"] = rise

    steep = low_temp_steep_set(df)
    out["is_steep"] = out.index.isin(steep).astype(int)

    # 适用域：每个待留出元素一个布尔列
    for e in ELEMENT_HOLDOUT_ELEMENTS:
        out[f"elem_{e}"] = pd.Series(
            {m: int(e in es) for m, es in elems.items()})
    return out.reset_index()


def element_holdout_splits(df: pd.DataFrame,
                           elements=ELEMENT_HOLDOUT_ELEMENTS):
    """按元素组成留出整族分子（适用域检验）。

    生成 ``(name, train_idx, test_idx)``，其中 test 是**含该元素的所有分子**
    的所有温度行，train 是其余。与 A 论文"MACE-OFF 没训过 Si 必须排除含硅
    聚合物"是同一个问题：训练分布里完全没有该元素时，模型还能不能外推。

    只保留 ``n_test_mol ≥ 3 且 n_train_mol ≥ 20`` 的元素，避免单分子留出
    或训练集过小的无意义划分。
    """
    st = molecule_strata(df).set_index("molecule")
    mol = df["molecule"].to_numpy()
    for e in elements:
        col = f"elem_{e}"
        if col not in st.columns:
            continue
        hold = set(st.index[st[col] == 1])
        te = np.flatnonzero(np.isin(mol, list(hold)))
        tr = np.flatnonzero(~np.isin(mol, list(hold)))
        n_te = len(set(mol[te]))
        n_tr = len(set(mol[tr]))
        if n_te < 3 or n_tr < 20:
            continue
        yield f"leave-{e}-out", np.sort(tr), np.sort(te)


def stratified_summary(per_molecule: pd.DataFrame,
                       df: pd.DataFrame,
                       group_col: str = "model") -> pd.DataFrame:
    """把 :func:`downstream_eval.evaluate_downstream` 的 per_molecule 表按
    各物理机制分层，报关键指标。

    返回长表：``stratum, level, model, n_molecules, curve_rmse,
    low_rmse, high_rmse, mono_excess, inflect_dT``。

    ``group_col`` 指定用哪一列区分"不同模型/路线"：普通评估用 ``model``，
    四模型对照用 ``mode``（否则四种知识注入路线会被混在一起平均）。
    输出列名统一叫 ``model``，调用方可自行 rename。该列缺失时填 ``—``。
    """
    if per_molecule.empty:
        return pd.DataFrame()
    st = molecule_strata(df).set_index("molecule")
    m = per_molecule.join(st, on="molecule", rsuffix="_st")
    if group_col not in m.columns:
        m[group_col] = "—"

    metrics = {"rmse": "curve_rmse", "low_rmse": "low_rmse",
               "high_rmse": "high_rmse", "mono_excess_rate": "mono_excess",
               "inflect_dT": "inflect_dT"}

    rows = []
    dims = list(STRATA_DIMENSIONS)
    dims += [(f"适用域·{e}", f"elem_{e}", {0: f"不含{e}", 1: f"含{e}"})
             for e in ELEMENT_HOLDOUT_ELEMENTS]
    for stratum, col, labels in dims:
        if col not in m.columns:
            continue
        for val, label in labels.items():
            sub = m[m[col] == val]
            if sub.empty:
                continue
            for model, g in sub.groupby(group_col, sort=False):
                r = dict(stratum=stratum, level=label, model=model,
                         n_molecules=int(g["molecule"].nunique()))
                for src, dst in metrics.items():
                    r[dst] = float(g[src].mean()) if src in g else np.nan
                rows.append(r)
    return pd.DataFrame(rows)
