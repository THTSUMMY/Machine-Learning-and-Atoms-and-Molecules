# -*- coding: utf-8 -*-
"""按物理机制分层与适用域的不变量测试。

直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_strata.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import strata as S  # noqa: E402
from triatomic_thermo.config import (CLEAN_CSV, METAL_ELEMENTS,  # noqa: E402
                                    STEEP_MOLECULES)


def _df():
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")


def test_labels_complete():
    df = _df()
    st = S.molecule_strata(df)
    assert len(st) == df.molecule.nunique()
    for _, col, _ in S.STRATA_DIMENSIONS:
        assert col in st.columns
        assert set(st[col].unique()).issubset({0, 1}), col
    assert "elements" in st.columns and "g0" in st.columns
    print(f"  [ok] {len(st)} 个分子全部打上四层标签")


def test_named_steep_molecules_present():
    df = _df()
    steep = S.low_temp_steep_set(df)
    present = set(df.molecule)
    named = {m for m in STEEP_MOLECULES if m in present}
    assert named.issubset(steep), (named - steep)
    assert len(steep) >= len(named)
    print(f"  [ok] 点名的 {len(named)} 个陡升分子全部入选，集合共 {len(steep)} 个")


def test_metal_detection():
    df = _df()
    st = S.molecule_strata(df).set_index("molecule")
    assert st.loc["AlCl2", "has_metal"] == 1
    assert st.loc["H2O", "has_metal"] == 0
    assert "Al" in st.loc["AlCl2", "elements"]
    assert "Al" in METAL_ELEMENTS
    print("  [ok] 金属判定正确（AlCl2 含 / H2O 不含）")


def test_electronic_stratum_not_identical_to_metal():
    df = _df()
    st = S.molecule_strata(df)
    # 34 列主表没有 Q_el/g0/E1/g1；strata 会把 has_elec_exc 置 0。
    # 此时「电子激发」这一维不可用，交叉表检验没有意义 —— 显式跳过，
    # 而不是为了让测试通过去伪造电子态列。
    if st.has_elec_exc.nunique() < 2:
        print("  [skip] 当前数据表无电子态列，has_elec_exc 恒为 0；"
              "电子激发分层不可用")
        return
    cross = pd.crosstab(st.has_metal, st.has_elec_exc)
    assert cross.shape == (2, 2)
    # 两层不能互相替代：含金属且激发 / 不含金属但激发 都要非零
    assert cross.loc[1, 1] > 0 and cross.loc[0, 1] > 0
    print(f"  [ok] 电子激发与含金属不重合（交叉表 \n{cross.to_string()}）")


def test_element_holdout_no_leakage():
    df = _df()
    mol = df.molecule.to_numpy()
    splits = list(S.element_holdout_splits(df))
    assert len(splits) >= 3
    for name, tr, te in splits:
        assert len(set(mol[tr]) & set(mol[te])) == 0, name
        assert len(tr) > 0 and len(te) > 0
        # 留出族的元素确实全在测试侧
        e = name.replace("leave-", "").replace("-out", "")
        st = S.molecule_strata(df).set_index("molecule")
        hold = set(st.index[st[f"elem_{e}"] == 1])
        assert set(mol[te]) == hold, name
    print(f"  [ok] {len(splits)} 个 leave-element-out 划分零分子重叠")


def test_stratified_summary_group_col():
    df = _df()
    st = S.molecule_strata(df)
    per = st[["molecule"]].copy()
    per["mode"] = "demo"
    per["rmse"] = 1.0
    per["low_rmse"] = per["high_rmse"] = per["inflect_dT"] = 1.0
    per["mono_excess_rate"] = 0.0
    tab = S.stratified_summary(per, df, group_col="mode")
    assert set(tab["model"].unique()) == {"demo"}
    assert len(tab) >= 8
    print(f"  [ok] group_col='mode' 生效，分层表 {len(tab)} 行")


if __name__ == "__main__":
    print("test_strata")
    for fn in (test_labels_complete, test_named_steep_molecules_present,
               test_metal_detection, test_electronic_stratum_not_identical_to_metal,
               test_element_holdout_no_leakage, test_stratified_summary_group_col):
        fn()
    print("ALL PASS")
