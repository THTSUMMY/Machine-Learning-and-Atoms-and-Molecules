# -*- coding: utf-8 -*-
"""三段划分（整分子 70/15/15、整温区 3000/5000 K）的不变量测试。

不依赖 pytest，直接运行：

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_split3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (config as C, data_splitter, feature_builder,  # noqa: E402
                              tuning, trainer)
from triatomic_thermo.config import CLEAN_CSV, MOLECULE_SPLIT              # noqa: E402


def _df() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")


def _subset(n_mol: int = 30) -> pd.DataFrame:
    df = _df()
    keep = set(sorted(df["molecule"].unique())[:n_mol])
    return df[df["molecule"].isin(keep)].reset_index(drop=True)


# ------------------------------------------------------------------ 分子三段
def test_molecule3_ratio_and_disjoint():
    df = _df()
    mol = df["molecule"].to_numpy()
    tr, va, te = data_splitter.molecule_holdout_three_way(mol)
    assert len(tr) + len(va) + len(te) == len(df)
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    n = len(df)
    assert abs(len(tr) / n - MOLECULE_SPLIT[0]) < 0.02
    assert abs(len(va) / n - MOLECULE_SPLIT[1]) < 0.02
    assert abs(len(te) / n - MOLECULE_SPLIT[2]) < 0.02


def test_molecule3_never_splits_a_molecule():
    df = _df()
    mol = df["molecule"].to_numpy()
    tr, va, te = data_splitter.molecule_holdout_three_way(mol)
    sets = [set(mol[i]) for i in (tr, va, te)]
    assert not sets[0] & sets[1]
    assert not sets[0] & sets[2]
    assert not sets[1] & sets[2]


def test_molecule3_reproducible_and_seed_sensitive():
    mol = _df()["molecule"].to_numpy()
    a = data_splitter.molecule_holdout_three_way(mol, seed=42)
    b = data_splitter.molecule_holdout_three_way(mol, seed=42)
    c = data_splitter.molecule_holdout_three_way(mol, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


# ------------------------------------------------------------------ 温度三段
def test_temperature3_boundaries():
    temp = _df()["T/K"].to_numpy(float)
    tr, va, te = data_splitter.temperature_train_val_test(temp)
    assert len(tr) + len(va) + len(te) == len(temp)
    assert temp[tr].max() < 3000.0
    assert temp[va].min() >= 3000.0 and temp[va].max() < 5000.0
    assert temp[te].min() >= 5000.0
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)


def test_temperature3_out_of_range_raises():
    temp = np.array([100.0, 2000.0, 6000.0])
    try:
        data_splitter.temperature_train_val_test(temp)
    except ValueError:
        return
    raise AssertionError("空验证段时应报错，而不是静默返回空数组")


# ------------------------------------------------------------------ 调参网格
def test_tuning_grids_are_bounded():
    for name in ("random_forest", "gradient_boosting", "xgboost",
                 "neural_network"):
        assert 1 <= len(tuning.candidate_params(name)) <= C.TUNE_MAX_TRIALS
    assert len(tuning.candidate_params("gaussian_process")) == 1


# ------------------------------------------------------------------ 三段训练
def test_three_way_trainer_uses_val_and_test_once():
    df = _subset(30)
    X, cols = feature_builder.build_matrix(df)
    before = tuning.TUNE_MAX_TRIALS
    tuning.TUNE_MAX_TRIALS = 1     # 测试只验证流程，不跑满 30 组候选
    try:
        m, tp, vp, fitted = trainer.run_benchmark_three_way(
            df, X, cols, "molecule3", models=["random_forest"],
            targets=["Cp"], verbose=False)
    finally:
        tuning.TUNE_MAX_TRIALS = before

    assert len(m) == 1
    r = m.iloc[0]
    assert r["selection"] == "val_rmse"
    assert r["n_trials"] == 1
    assert r["best_params"] and isinstance(r["best_params"], str)
    assert r["n_train"] > 0 and r["n_val"] > 0 and r["n_test"] > 0
    assert r["n_train"] + r["n_val"] + r["n_test"] == len(df)
    assert np.isfinite(r["val_r2"]) and np.isfinite(r["r2"])

    assert set(tp["split"]) == {"test"}
    assert set(vp["split"]) == {"val"}
    assert not set(tp["molecule"]) & set(vp["molecule"])
    assert ("random_forest", "Cp") in fitted


def test_temperature3_trainer_never_tests_on_training_temperature():
    df = _subset(24)
    X, cols = feature_builder.build_matrix(df)
    before = tuning.TUNE_MAX_TRIALS
    tuning.TUNE_MAX_TRIALS = 1
    try:
        m, tp, vp, _ = trainer.run_benchmark_three_way(
            df, X, cols, "temperature3", models=["random_forest"],
            targets=["Cp"], verbose=False)
    finally:
        tuning.TUNE_MAX_TRIALS = before
    assert float(tp["T/K"].min()) >= 5000.0
    assert float(vp["T/K"].min()) >= 3000.0
    assert float(vp["T/K"].max()) < 5000.0
    assert m.iloc[0]["n_test"] > 0 and m.iloc[0]["n_val"] > 0


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:                        # noqa: BLE001
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(tests)} 通过")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
