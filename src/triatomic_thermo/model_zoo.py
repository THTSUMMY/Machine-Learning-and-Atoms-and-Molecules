# -*- coding: utf-8 -*-
"""
五个回归模型的工厂。

统一签名 ``make(name, n_features, seed)``，方便在训练循环里按名字取模型。
每个模型都显式固定 ``random_state``，保证任何一次重跑得到同一结果。

设计取舍
--------
* **RF / XGB / GBR 是树模型**：不需要标准化，对特征量级不敏感，能自动捕捉
  θ_v/T 这类非线性；缺点是外推能力为零（树只在训练值域内插值）。
* **GPR 是核方法**：给出预测方差，适合小样本；代价是 O(n³)。新表 10255 行
  无法精确拟合，因此用 :class:`SubsampleRegressor` 只在训练行的随机子集
  （``GPR_FIT_CAP = 2500``）上拟合，预测仍覆盖全部测试行。
* **NN 是参数模型**：需要标准化，且对超参敏感；它的价值在于把高维特征
  压成光滑函数，能部分外推。

超参数从哪来
------------
默认值仍是手工设定；三段划分（``molecule3`` / ``temperature3``）会在
训练集上拟合、**验证集**上选参，候选网格由 ``tuning.py`` 提供。测试集
不参与任何候选评分。``make(..., params=...)`` 只覆盖传入的键，其余沿用
默认值，因此 random / group / temperature 口径的行为保持不变。
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import GPR_FIT_CAP, MODEL_ORDER, RANDOM_STATE

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:                                  # pragma: no cover
    HAS_XGBOOST = False


class SubsampleRegressor(BaseEstimator, RegressorMixin):
    """先随机抽 ``cap`` 行训练、再对全量预测的包装器。

    GPR 的 Cholesky 分解是 O(n³)，8200 行要跑到小时量级；抽到 2500 行后
    单次拟合仍在分钟量级，分数略降但仍在同一量级。``n_fit_`` 记录实际参与拟合的
    行数，报告里必须披露，否则会让人误以为 GPR 用了全量训练集。
    """

    def __init__(self, estimator=None, cap: int = GPR_FIT_CAP,
                 seed: int = RANDOM_STATE):
        self.estimator = estimator
        self.cap = cap
        self.seed = seed

    def fit(self, X, y):
        n = len(np.asarray(y))
        if n > self.cap:
            rng = np.random.default_rng(self.seed)
            pick = np.sort(rng.choice(n, self.cap, replace=False))
            X = X.iloc[pick] if hasattr(X, "iloc") else X[pick]
            y = np.asarray(y)[pick]
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.n_fit_ = len(np.asarray(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def make(name: str, n_features: int, seed: int = RANDOM_STATE,
         params: dict | None = None):
    """按名字构造回归器。``n_features`` 仅用于个别模型的初始化。

    ``params`` 只覆盖显式给出的键；未给出的沿用下面的默认值。三段划分的
    调参只通过这个入口换超参，不复制模型定义。
    """
    p = dict(params or {})

    if name == "random_forest":
        kw = dict(n_estimators=400, max_features=0.6, min_samples_leaf=1,
                  n_jobs=-1, random_state=seed)
        kw.update(p)
        return RandomForestRegressor(**kw)

    if name == "gradient_boosting":
        # Hist 版比传统 GBR 快一个量级，且原生支持缺失值
        kw = dict(max_iter=600, learning_rate=0.06, max_leaf_nodes=31,
                  min_samples_leaf=12, l2_regularization=1e-3,
                  early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=40, random_state=seed)
        kw.update(p)
        return HistGradientBoostingRegressor(**kw)

    if name == "gaussian_process":
        # 各向同性 RBF：数十维上做 ARD（每个特征一个长度尺度）会把每次拟合
        # 拖到几分钟，而本工程数据的信噪比不足以支撑 61 个长度尺度。
        # 下面三个数只是**初值**：fit 时用 L-BFGS-B 最大化对数边际似然重新求解，
        # 结果存在 estimator_.kernel_ 里（estimator_.kernel 永远是初值，别拿它检查）。
        kernel = (ConstantKernel(1.0, (1e-2, 1e3))
                  * RBF(length_scale=5.0, length_scale_bounds=(1e-1, 1e3))
                  + WhiteKernel(noise_level=1e-2,
                                noise_level_bounds=(1e-6, 1e1)))
        return Pipeline([
            ("scale", StandardScaler()),
            ("gpr", SubsampleRegressor(
                GaussianProcessRegressor(
                    kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                    random_state=seed),
                cap=GPR_FIT_CAP, seed=seed)),
        ])

    if name == "xgboost":
        if not HAS_XGBOOST:                          # pragma: no cover
            raise ImportError("未安装 xgboost")
        kw = dict(n_estimators=700, learning_rate=0.05, max_depth=6,
                  subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0,
                  min_child_weight=3, tree_method="hist", n_jobs=-1,
                  random_state=seed, verbosity=0)
        if os.environ.get("TRIATOMIC_XGB_GPU") == "1" and "device" not in p:
            kw["device"] = "cuda"
        kw.update(p)
        return XGBRegressor(**kw)

    if name == "neural_network":
        # MLP 对 y 的量级敏感：fH/fG 是 kJ/mol（-1198…636），Cp/S 是
        # J/mol/K（100…540）。只标准化 X 会让输出层被大量级目标主导；
        # 当前版本同时标准化 X 与 y，是否入选由验证集决定；
        # 预测时自动反变换回原单位。
        kw = dict(hidden_layer_sizes=(128, 64), activation="relu",
                  solver="adam", alpha=1e-3, learning_rate_init=3e-3,
                  batch_size=128, max_iter=400, early_stopping=True,
                  validation_fraction=0.12, n_iter_no_change=20,
                  random_state=seed)
        kw.update(p)
        return TransformedTargetRegressor(
            regressor=Pipeline([
                ("scale", StandardScaler()),
                ("mlp", MLPRegressor(**kw)),
            ]),
            transformer=StandardScaler(),
        )

    raise ValueError(f"未知模型：{name}（可选 {MODEL_ORDER}）")


def available() -> list[str]:
    """实际可用的模型名（未装 xgboost 时自动剔除）。"""
    return [m for m in MODEL_ORDER if m != "xgboost" or HAS_XGBOOST]


def supports_native_importance(name: str) -> bool:
    """是否自带 feature_importances_（GPR / NN 没有，只能做置换重要性）。"""
    return name in ("random_forest", "gradient_boosting", "xgboost")


__all__ = ["make", "available", "supports_native_importance", "HAS_XGBOOST",
           "SubsampleRegressor"]
