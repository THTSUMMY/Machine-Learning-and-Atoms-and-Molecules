# -*- coding: utf-8 -*-
"""
安全区加权损失 —— 借用 B 论文的 WMAE 思路，按 Cp(T) 的物理分区改造。

为什么要加权
------------
Cp 曲线中温段（600–3000 K）平坦、点数多且误差小，均匀 MSE 几乎全由它
贡献；真正有物理信息的是两端：

    低温振动解冻区  T ≤ LOW_T_MAX     谐振子近似失效、曲线陡升、拐点在这里
    高温电子激发区  T ≥ HIGH_T_MIN    非谐 + Q_el 打开，Cp 越过经典极限
    真有电子激发的行 q_el_excess 显著  过渡金属卤化物的 Schottky 峰

B 论文给结焦关键段（距中心 <0.5 m 的节点）加权，代价是整体 MAE 变差；
作者因此把 Twext,max / dcoke,max **回原始量纲单独报**，不只看归一化 MAE。
这里完全同构：加权后整体 MAE 会变差，必须靠 :mod:`downstream_eval` 的
``low_rmse`` / ``high_rmse``（J·mol⁻¹·K⁻¹ 原始量纲）单独验收关键段。

怎么加权
--------
权重取各条件的**最大值**而不是相乘，避免低温+高温+激发叠加出十几倍的
极端权重。缺省权重 1.0，落在任一关键段就提到该段的权重。

估计器兼容
----------
:class:`WeightedRegressor` 优先把 ``sample_weight`` 透传给底层 ``fit``
（RF / GBR / XGB 原生支持，效率高、无采样噪声）；遇到不支持的估计器
（GPR / MLP 的 Pipeline、``SubsampleRegressor``）会抛 TypeError，此时
自动退回**按权重的有放回重采样**，并把实际采用的方式记在
``weighted_by_`` 里，报告里必须披露，不能假装所有模型都是同一种加权。
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .config import (HIGH_T_MIN, LOW_T_MAX, RANDOM_STATE, WEIGHT_BASE,
                     WEIGHT_ELEC_EXC, WEIGHT_ELEC_EXC_MIN, WEIGHT_HIGH_T,
                     WEIGHT_LOW_T)

__all__ = ["safety_weights", "uniform_weights", "WeightedRegressor",
           "weighting_diagnostic"]


def uniform_weights(n: int) -> np.ndarray:
    """均匀权重（对照组）。"""
    return np.full(int(n), WEIGHT_BASE, float)


def safety_weights(df) -> np.ndarray:
    """逐行安全区权重。``df`` 需含 ``T/K``；``q_el_excess`` 可选。"""
    T = df["T/K"].to_numpy(float)
    w = np.full(len(df), WEIGHT_BASE, float)
    w = np.maximum(w, np.where(T <= LOW_T_MAX, WEIGHT_LOW_T, WEIGHT_BASE))
    w = np.maximum(w, np.where(T >= HIGH_T_MIN, WEIGHT_HIGH_T, WEIGHT_BASE))
    if "q_el_excess" in df.columns:
        exc = df["q_el_excess"].to_numpy(float)
        w = np.maximum(w, np.where(exc > WEIGHT_ELEC_EXC_MIN,
                                   WEIGHT_ELEC_EXC, WEIGHT_BASE))
    return w


def weighting_diagnostic(df) -> "object":
    """各分区的行数、权重、占比 —— 写进报告，说明"加权到底动了哪些样本"。"""
    import pandas as pd
    T = df["T/K"].to_numpy(float)
    exc = (df["q_el_excess"].to_numpy(float)
           if "q_el_excess" in df.columns else np.zeros(len(df)))
    masks = [
        ("低温振动解冻区", f"T ≤ {LOW_T_MAX:.0f} K", T <= LOW_T_MAX, WEIGHT_LOW_T),
        ("中温平坦区", f"{LOW_T_MAX:.0f} < T < {HIGH_T_MIN:.0f} K",
         (T > LOW_T_MAX) & (T < HIGH_T_MIN), WEIGHT_BASE),
        ("高温电子激发区", f"T ≥ {HIGH_T_MIN:.0f} K", T >= HIGH_T_MIN, WEIGHT_HIGH_T),
        ("确已打开电子态", f"q_el_excess > {WEIGHT_ELEC_EXC_MIN:g}",
         exc > WEIGHT_ELEC_EXC_MIN, WEIGHT_ELEC_EXC),
    ]
    w = safety_weights(df)
    rows = []
    for name, rule, mask, nominal in masks:
        rows.append(dict(region=name, rule=rule, n_rows=int(mask.sum()),
                         pct=float(mask.mean()), nominal_weight=nominal,
                         mean_weight=float(w[mask].mean()) if mask.any() else np.nan,
                         weight_sum_share=float(w[mask].sum() / w.sum())
                         if mask.any() else np.nan))
    # 注：低温/高温/电子激发三个分区**有重叠**（同一行可同时落在高温段且
    # 电子态已打开），weight_sum_share 因此加总会 >1，这是分区口径而非错误。
    return pd.DataFrame(rows)


class WeightedRegressor(BaseEstimator, RegressorMixin):
    """给任意回归器加样本权重，预测时透明。

    用法与 :class:`residual.ResidualRegressor` 一致，可叠加::

        est = WeightedRegressor(ResidualRegressor(make("random_forest"), "cp_harmonic"),
                                weights=safety_weights(df_train_rows))
        est.fit(X_tr, y_tr)
        p = est.predict(X_te)     # 自动是原始尺度

    ``weights`` 是**训练行**的权重数组，长度必须等于 ``fit`` 的样本数。
    预测不需要权重。
    """

    def __init__(self, estimator=None, weights=None, seed: int = RANDOM_STATE):
        self.estimator = estimator
        self.weights = weights
        self.seed = seed

    def fit(self, X, y, **fit_params):
        n = len(np.asarray(y))
        w = (np.ones(n, float) if self.weights is None
             else np.asarray(self.weights, float))
        if w.shape[0] != n:
            raise ValueError(f"权重长度 {w.shape[0]} ≠ 训练样本数 {n}")
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        self.estimator_ = self.estimator
        try:
            self.estimator_.fit(X, y, sample_weight=w, **fit_params)
            self.weighted_by_ = "sample_weight"
        except (TypeError, ValueError) as exc:
            # sklearn 的 Pipeline 用 ValueError（"does not accept the
            # sample_weight parameter"），裸估计器用 TypeError，
            # 两者都要能识别；不含该关键字的真实错误必须原样抛出。
            if "sample_weight" not in str(exc):
                raise
            # 不支持 sample_weight → 按权重有放回重采样（固定 seed 可复现）
            rng = np.random.default_rng(self.seed)
            p = w / w.sum()
            pick = rng.choice(n, size=n, replace=True, p=p)
            Xr = X.iloc[pick] if hasattr(X, "iloc") else X[pick]
            yr = np.asarray(y)[pick]
            self.estimator_.fit(Xr, yr, **fit_params)
            self.weighted_by_ = "resampling"
            self.n_resampled_ = n
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(X), float)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_

    @property
    def n_fit_(self):
        return self.estimator_.n_fit_
