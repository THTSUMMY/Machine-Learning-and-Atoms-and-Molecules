# -*- coding: utf-8 -*-
"""下游一等评估的不变量测试。

直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_downstream.py

守的是三条最容易被悄悄破坏的性质：
  1. 完美预测的曲线误差、拐点误差、一致性「超出下限」必须全为 0；
  2. 数值下限（真值自身残差）必须被单独报出，不能拿绝对残差当模型错误；
  3. 加噪声后各项指标单调变差，且分段 RMSE 保持原始量纲。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import downstream_eval as D  # noqa: E402
from triatomic_thermo.config import CLEAN_CSV  # noqa: E402


def _synthetic(noise: float) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")
    sub = df[df.molecule.isin(["H2O", "CO2", "O3", "FeF2"])].copy()
    rng = np.random.default_rng(7)
    rows = []
    for model, sd in (("perfect", 0.0), ("noisy", noise)):
        for t in D.CURVE_TARGETS:
            y = sub[t].to_numpy(float)
            p = y + rng.normal(0, sd, len(y)) if sd else y.copy()
            rows.append(pd.DataFrame(dict(
                model=model, molecule=sub.molecule.to_numpy(),
                **{"T/K": sub["T/K"].to_numpy(float)},
                target=t, y_true=y, y_pred=p)))
    return pd.concat(rows, ignore_index=True)


def test_perfect_prediction_is_zero():
    pred = _synthetic(1.5)
    s, per = D.evaluate_downstream(pred)
    p = s.loc[s.model == "perfect"].iloc[0]
    assert p["curve_rmse_mean"] < 1e-9
    assert p["inflect_dT_mean"] < 1e-9
    assert p["mono_excess_rate_mean"] < 1e-9
    assert p["cp_dHdT_excess_mean"] < 1e-9
    assert p["h_integral_excess_mean"] < 1e-9
    assert p["phi_closure_excess_mean"] < 1e-9
    assert p["consistency_ok"] == "OK"
    # 一致性数值下限确实非零且被单独报出
    assert p["cp_dHdT_floor_mean"] > 0.1, p["cp_dHdT_floor_mean"]
    assert p["cp_dHdT_rmse_mean"] >= p["cp_dHdT_floor_mean"] - 1e-9
    # 真值自身的高温非谐下降被识别为物理、不算模型缺陷
    assert p["mono_viol_rate_true_mean"] > 0
    assert abs(p["mono_viol_rate_mean"] - p["mono_viol_rate_true_mean"]) < 1e-9
    print("  [ok] 完美预测误差全 0；数值下限与真值物理下降被单列")


def test_noise_increases_all():
    pred = _synthetic(1.5)
    s, _ = D.evaluate_downstream(pred)
    a = s.loc[s.model == "perfect"].iloc[0]
    b = s.loc[s.model == "noisy"].iloc[0]
    for c in ("curve_rmse_mean", "low_rmse_mean", "high_rmse_mean",
              "mono_excess_rate_mean", "inflect_dT_mean",
              "cp_dHdT_excess_mean", "phi_closure_excess_mean"):
        assert b[c] > a[c], (c, a[c], b[c])
    assert b["consistency_ok"] == "需复核"
    print("  [ok] 加噪声后七项指标全部单调变差")


def test_segments_in_original_units():
    pred = _synthetic(1.5)
    _, per = D.evaluate_downstream(pred)
    n = per.loc[per.model == "noisy"].iloc[0]
    # Cp 量级是几十 J/(mol·K)，分段 RMSE 也必须是这个量级，不是 0–1 归一化值
    for c in ("low_rmse", "mid_rmse", "high_rmse"):
        assert np.isfinite(n[c]) and n[c] > 0.1, (c, n[c])
    assert n["low_n"] > 0 and n["mid_n"] > 0 and n["high_n"] > 0
    print("  [ok] 低温/中温/高温分段 RMSE 均为原始量纲且样本非空")


def test_missing_target_gives_nan_consistency():
    pred = _synthetic(0.0)
    pred = pred[pred.target != "H-H(Tr)"]
    s, _ = D.evaluate_downstream(pred)
    p = s.loc[s.model == "perfect"].iloc[0]
    assert np.isnan(p["cp_dHdT_rmse_mean"])
    assert p["curve_rmse_mean"] < 1e-9        # 曲线误差仍可算
    print("  [ok] 缺目标时一致性记 NaN，曲线指标不受影响")


if __name__ == "__main__":
    print("test_downstream")
    for fn in (test_perfect_prediction_is_zero, test_noise_increases_all,
               test_segments_in_original_units,
               test_missing_target_gives_nan_consistency):
        fn()
    print("ALL PASS")
