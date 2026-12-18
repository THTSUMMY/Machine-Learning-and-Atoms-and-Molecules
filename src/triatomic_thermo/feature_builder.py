# -*- coding: utf-8 -*-
"""
特征矩阵构造与缺失填补。

特征分两层，直接用 ``config.FEATURE_COLUMNS`` 拼：
    光谱/组成层（22 列） D_e、D_0、三个振动波数、三个转动常数、
                        两条键长、键角、摩尔质量、电负性、原子序数、原子质量
    物理派生层          特征温度 θ/T、振动/转动/平动对 S 与 Cp 的贡献、
                        谐振近似总量、Morse 参数 D_e/θ_v 与 D_0/θ_v、
                        零点能差 ΔZPE、几何不对称度（均只作基线/诊断，不进特征）

不含任何目标量，因此对 7 个目标共用同一份 X。

缺失值政策
----------
最终表已删除非谐常数 ``WeX₁₁/₂₂/₃₃``；FeBr₂/FeI₂ 连 ``D_e/D_0`` 都没有。
这些**行照常使用**：

* 非谐项不再出现在特征矩阵中，也不再有 0 填补；
* ``D_e/D_0`` → 训练行中位数。

填补值 **必须由训练行计算**（``train_fill``），否则测试分子的分布信息会
漏进特征。``build_matrix`` 默认不填、把 NaN 原样返回；只有显式传 ``fill``
才会替换 —— 这样「有没有填、用谁填」在调用点上永远看得见。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, FEATURE_LAYER


def train_fill(df: pd.DataFrame, train_idx, columns: list[str] | None = None
               ) -> pd.Series:
    """只用训练行算出的按列中位数；不再有 WeX 的 0 填补特例。"""
    cols = list(columns or FEATURE_COLUMNS)
    sub = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return sub.iloc[train_idx].median(numeric_only=True)


def build_matrix(df: pd.DataFrame, columns: list[str] | None = None,
                 fill: pd.Series | None = None) -> tuple[pd.DataFrame, list[str]]:
    """返回 (X, 特征名列表)。

    - ``fill`` 为缺失值的填补值（按列），**正确用法是从训练行算**：
      ``fill = train_fill(df, train_idx)``。
    - 传 None 时**不填补**，NaN 原样返回（见下）。训练流程一律传 fill。
    - 保持 DataFrame 以便后续按列名做重要性分析
    """
    cols = list(columns or FEATURE_COLUMNS)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"特征列缺失：{missing}")

    X = df[cols].astype(float).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    if fill is not None:
        X = X.fillna(fill)
    # fill=None 时**保持 NaN 原样返回**：D_e/D_0 仍有少数缺失，NaN 必须
    # 一路留到 trainer 的折内填补那一步。任何需要数值输入的地方
    # （model.fit / permutation_importance）自己负责填。
    return X, cols


def feature_meta(columns: list[str]) -> pd.DataFrame:
    """特征清单：名字、层次、中文标签，用于表格与作图。"""
    from .config import FEATURE_CN
    return pd.DataFrame({
        "feature": columns,
        "layer": [FEATURE_LAYER.get(c, "其他") for c in columns],
        "label": [FEATURE_CN.get(c, c) for c in columns],
    })


def missing_report(df: pd.DataFrame, columns: list[str] | None = None
                   ) -> pd.DataFrame:
    """每个特征缺多少行 / 多少个分子，落盘备查。"""
    cols = list(columns or FEATURE_COLUMNS)
    rows = []
    for c in cols:
        s = df[c]
        rows.append(dict(feature=c, n_missing=int(s.isna().sum()),
                         pct_missing=float(s.isna().mean()),
                         n_molecules_missing=int(
                             df.loc[s.isna(), "molecule"].nunique())))
    return pd.DataFrame(rows).sort_values("n_missing", ascending=False)


__all__ = ["build_matrix", "train_fill", "feature_meta", "missing_report",
           "periodic_shell_features"]

_TM_Z = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))

# Ground-state atomic open d-shell electron counts (d^1..d^9; closed d^0/d^10 -> 0)
_OPEN_D_ELECTRONS = {
    21: 1, 22: 2, 23: 3, 24: 5, 25: 5, 26: 6, 27: 7, 28: 8,
    39: 1, 40: 2, 41: 4, 42: 5, 43: 5, 44: 7, 45: 8,
    57: 1, 72: 2, 73: 3, 74: 4, 75: 5, 76: 6, 77: 7, 78: 9,
}


def _atomic_valence_electrons(z: int) -> int:
    """Periodic-table valence electron count for Z=1..86 (main group 1..8, d-block 3..12)."""
    if z <= 2:
        return z
    if z <= 10:
        return z - 2
    if z <= 18:
        return z - 10
    if z <= 30:
        return z - 18
    if z <= 36:
        return z - 28
    if z <= 48:
        return z - 36
    if z <= 54:
        return z - 46
    if z <= 56:
        return z - 54
    if z <= 71:
        return z - 54
    if z <= 80:
        return z - 68
    if z <= 86:
        return z - 78
    return max(1, z - 86)


def periodic_shell_features(df: pd.DataFrame,
                            g0_values: np.ndarray | pd.Series | None = None
                            ) -> pd.DataFrame:
    """Zero-cost periodic-table shell & spin descriptors from (Z1, Z2, Z3) and optional g0."""
    z1 = df["number1"].astype(int)
    z2 = df["number2"].astype(int)
    z3 = df["number3"].astype(int)
    out = pd.DataFrame(index=df.index)
    out["n_tm_atoms"] = (
        z1.isin(_TM_Z).astype(float)
        + z2.isin(_TM_Z).astype(float)
        + z3.isin(_TM_Z).astype(float)
    )
    out["d_open_sum"] = (
        z1.map(lambda z: _OPEN_D_ELECTRONS.get(z, 0)).astype(float)
        + z2.map(lambda z: _OPEN_D_ELECTRONS.get(z, 0)).astype(float)
        + z3.map(lambda z: _OPEN_D_ELECTRONS.get(z, 0)).astype(float)
    )
    out["val_e_sum"] = (
        z1.map(_atomic_valence_electrons).astype(float)
        + z2.map(_atomic_valence_electrons).astype(float)
        + z3.map(_atomic_valence_electrons).astype(float)
    )
    out["is_odd_e"] = ((z1 + z2 + z3) % 2).astype(float)
    if g0_values is not None:
        g0_arr = np.asarray(g0_values, dtype=float)
        out["ln_g0_true"] = np.log(np.clip(g0_arr, 1.0, None))
    return out
