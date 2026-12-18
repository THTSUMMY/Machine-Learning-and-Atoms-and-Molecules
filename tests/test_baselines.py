# -*- coding: utf-8 -*-
"""物理基线与特征消融的最小契约。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import baselines, config as C, feature_builder, uplift  # noqa: E402
from triatomic_thermo.ablation_features import (FEATURE_GROUPS,  # noqa: E402
                                                _model, _prepare)
from triatomic_thermo.data_splitter import molecule_holdout_three_way  # noqa: E402


def test_rrho_h_rel_zero_at_298_and_variants():
    df = pd.read_csv(C.CLEAN_CSV)
    out = baselines.add_rrho_terms(df)
    at298 = out[np.isclose(out["T/K"], 298.0)]
    assert at298["H_rrho"].abs().max() < 1e-9
    pred = baselines.predict_rrho(df, "molecule3")
    assert {"rrho_anchor", "rrho_anchor_elem"} <= set(pred["variant"])
    assert pred[["Cp", "S", "H-H(Tr)", "fH", "fG", "logKf"]].notna().all().all()
    # H-H 与 fH 不是同一列：H-H 在 298 必须为 0，fH 是绝对值
    hh = pred[np.isclose(pred["T/K"], 298.0)]["H-H(Tr)"].abs().max()
    assert hh < 1e-9


def test_anchor_does_not_use_test_fh():
    df = pd.read_csv(C.CLEAN_CSV)
    tr, _va, te = molecule_holdout_three_way(df["molecule"].to_numpy())
    base = baselines.predict_rrho(df, "molecule3")
    changed = df.copy()
    changed.loc[te, "fH"] = 1e6
    alt = baselines.predict_rrho(changed, "molecule3")
    a = base[base["split"] == "test"].sort_values(["variant", "row_id"])
    b = alt[alt["split"] == "test"].sort_values(["variant", "row_id"])
    # fG 的 298 锚对训练分子用真值、测试分子用元素锚；测试 fH 改动不应
    # 改变测试行的预测（元素增量只用训练行）。
    assert np.allclose(a["fH"].to_numpy(), b["fH"].to_numpy(), atol=1e-8)
    assert np.allclose(a["fG"].to_numpy(), b["fG"].to_numpy(), atol=1e-8)


def test_nasa7_only_temperature3():
    df = pd.read_csv(C.CLEAN_CSV)
    assert baselines.predict_nasa7(df, "molecule3").empty
    nasa = baselines.predict_nasa7(df, "temperature3")
    assert len(nasa) > 0
    assert (nasa["variant"] == "nasa7").all()
    assert nasa[["fH", "fG", "logKf"]].notna().all().all()


def test_ablation_feature_groups_are_subset_and_model_runs():
    df = pd.read_csv(C.CLEAN_CSV)
    tr, va, _te = molecule_holdout_three_way(df["molecule"].to_numpy())
    fit = np.concatenate([tr, va])
    x, cols = _prepare(df, fit)
    assert set(cols) == set(C.FEATURE_COLUMNS)
    for group, items in FEATURE_GROUPS.items():
        assert set(items) <= set(cols), group
    m = _model(42)
    y = df["Cp"].to_numpy(float)
    m.fit(x.loc[fit, cols], y[fit])
    p = m.predict(x.loc[fit, cols])
    assert len(p) == len(fit)
    assert np.isfinite(p).all()


def test_uplift_table_uses_fair_baseline_and_arithmetic():
    tab = uplift.build_table("molecule3")
    assert len(tab) == 7
    phi = tab[tab["target"] == "-[G-H(Tr)]/T"].iloc[0]
    assert phi["baseline"] == "rrho_anchor"
    assert abs(phi["delta_r2"] - (phi["ml_r2"] - phi["baseline_r2"])) < 1e-12
    assert isinstance(bool(phi["ml_better"]), bool)
    fg = tab[tab["target"] == "fG"].iloc[0]
    assert fg["baseline"] == "rrho_anchor_elem"
    assert fg["delta_r2"] > 0
