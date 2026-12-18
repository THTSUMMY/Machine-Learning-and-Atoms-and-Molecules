# -*- coding: utf-8 -*-
"""SHAP 模块的轻量契约测试（不跑全量解释）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import config, shap_explain  # noqa: E402


def test_pick_rows_keeps_extremes_and_caps_count():
    n = 1000
    y = np.zeros(n)
    pred = np.zeros(n)
    pred[0] = 100.0          # worst
    rows = shap_explain._pick_rows(y, pred, max_rows=10, seed=42)
    assert len(rows) == 10
    assert 0 in rows
    assert rows.dtype.kind in "iu"


def test_pick_rows_returns_all_when_small():
    y = np.arange(5.0)
    pred = y.copy()
    rows = shap_explain._pick_rows(y, pred, max_rows=10, seed=0)
    assert np.array_equal(rows, np.arange(5))


def test_feature_count_is_23_without_wex():
    assert len(config.FEATURE_COLUMNS) == 23
    assert len(config.RAW_SPECTRAL_COLUMNS) == 22
    assert not hasattr(config, "WEX_COLUMNS")
    names = " ".join(config.FEATURE_COLUMNS)
    assert "WeX" not in names and "wex" not in names


def test_inner_model_passthrough_for_plain_estimator():
    from sklearn.linear_model import LinearRegression

    base = LinearRegression()
    assert shap_explain._inner_model(base) is base


def test_needs_permutation_for_linear_and_tree():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    assert shap_explain._needs_permutation(LinearRegression()) is True
    assert shap_explain._needs_permutation(RandomForestRegressor()) is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [ok] {name}")
    print("ALL PASS")
