# -*- coding: utf-8 -*-
"""三段划分与嵌套交叉验证的超参数随机搜索空间（回应审稿意见 M9）。

原则
----
* 每个模型提供 **≥ 30 组可复现的确定性随机搜索配置**（固定种子抽样，前 4 组
  保留基础参考配置，其余 26 组覆盖表 3 / SI 表 T-N 声明的完整超参空间）。
* 表格参数范围与 ``PARAM_SPACES`` 唯一真源绑定，保证正文表 3、SI 表 T-N 与
  代码执行完全一致。
* 验证集/内层折只用于选参；测试集不进入任何候选的评分。
"""
from __future__ import annotations

import zlib

import numpy as np

from .config import TUNE_MAX_TRIALS

__all__ = ["candidate_params", "PARAM_GRIDS", "PARAM_SPACES", "search_space_table"]


# 唯一真源：四类主学习器的实际超参搜索空间（用于正文表 3 与 SI 表 T-N）
PARAM_SPACES: dict[str, dict] = {
    "random_forest": {
        "estimator": "RandomForestRegressor",
        "n_estimators": [200, 300, 400, 500, 600, 800],
        "max_features": [0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0],
        "min_samples_leaf": [1, 2, 3, 5, 8],
        "max_depth": [None, 12, 18, 24],
    },
    "gradient_boosting": {
        "estimator": "HistGradientBoostingRegressor",
        "max_iter": [300, 400, 500, 600, 700, 900],
        "learning_rate": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10],
        "max_leaf_nodes": [15, 23, 31, 47, 63],
        "min_samples_leaf": [5, 10, 12, 20, 30],
        "l2_regularization": [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
    },
    "xgboost": {
        "estimator": "XGBRegressor (hist)",
        "n_estimators": [300, 400, 500, 600, 700, 800, 1000],
        "learning_rate": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "subsample": [0.70, 0.80, 0.85, 0.90, 1.0],
        "colsample_bytree": [0.60, 0.70, 0.80, 0.90, 1.0],
        "reg_lambda": [0.1, 0.5, 1.0, 3.0, 10.0],
        "min_child_weight": [1, 3, 5, 10],
    },
    "neural_network": {
        "estimator": "MLPRegressor (StandardScaler X & y)",
        "hidden_layer_sizes": [
            (64, 32), (64, 64), (128, 64), (128, 128),
            (256, 128), (128, 64, 32), (256, 128, 64),
        ],
        "alpha": [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "learning_rate_init": [1e-3, 2e-3, 3e-3, 5e-3],
        "activation": ["relu", "tanh"],
        "batch_size": [128, 256],
    },
    "gaussian_process": {
        "estimator": "GaussianProcessRegressor (RBF+White, cap=2500)",
    },
}


# 基础锚点配置（前 4 组与原始版本兼容，其余由确定性随机抽样补齐至 30 组）
_BASE_GRIDS: dict[str, list[dict]] = {
    "random_forest": [
        dict(n_estimators=300, max_features=0.50, min_samples_leaf=2, max_depth=None),
        dict(n_estimators=500, max_features=0.60, min_samples_leaf=1, max_depth=None),
        dict(n_estimators=300, max_features=0.40, min_samples_leaf=3, max_depth=None),
        dict(n_estimators=600, max_features=0.50, min_samples_leaf=2, max_depth=24),
    ],
    "gradient_boosting": [
        dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=12, l2_regularization=1e-3),
        dict(max_iter=700, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=12, l2_regularization=1e-3),
        dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=12, l2_regularization=1e-3),
        dict(max_iter=700, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=12, l2_regularization=1e-3),
    ],
    "xgboost": [
        dict(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.85, colsample_bytree=0.80, reg_lambda=1.0, min_child_weight=3),
        dict(n_estimators=700, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.80, reg_lambda=1.0, min_child_weight=3),
        dict(n_estimators=500, learning_rate=0.06, max_depth=5, subsample=0.85, colsample_bytree=0.80, reg_lambda=1.0, min_child_weight=3),
        dict(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.85, colsample_bytree=0.80, reg_lambda=1.0, min_child_weight=3),
    ],
    "neural_network": [
        dict(hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=3e-3, activation="relu", batch_size=128),
        dict(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=3e-3, activation="relu", batch_size=128),
        dict(hidden_layer_sizes=(128, 64), alpha=1e-4, learning_rate_init=3e-3, activation="relu", batch_size=128),
        dict(hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=3e-3, activation="relu", batch_size=128),
    ],
    "gaussian_process": [dict()],
}


def _build_grid(name: str, target_size: int = 32, seed: int = 202601) -> list[dict]:
    base = [dict(x) for x in _BASE_GRIDS.get(name, [dict()])]
    space = {k: v for k, v in PARAM_SPACES.get(name, {}).items() if k != "estimator"}
    if not space:
        return base
    rng = np.random.default_rng(seed + zlib.crc32(name.encode("utf-8")) % 10000)
    seen = {tuple(sorted(x.items())) for x in base}
    keys = sorted(space.keys())
    tries = 0
    while len(base) < target_size and tries < target_size * 50:
        tries += 1
        cand = {}
        for k in keys:
            vals = space[k]
            cand[k] = vals[int(rng.integers(0, len(vals)))]
        sig = tuple(sorted(cand.items()))
        if sig not in seen:
            seen.add(sig)
            base.append(cand)
    return base


# 确定性 32 组候选网格（固定种子，保证跨运行完全一致；默认取前 TUNE_MAX_TRIALS=30 组）
PARAM_GRIDS: dict[str, list[dict]] = {
    "random_forest": _build_grid("random_forest", 32, seed=202601),
    "gradient_boosting": _build_grid("gradient_boosting", 32, seed=202602),
    "xgboost": _build_grid("xgboost", 32, seed=202603),
    "neural_network": _build_grid("neural_network", 32, seed=202604),
    "gaussian_process": [dict()],
}


def candidate_params(name: str, max_trials: int | None = None) -> list[dict]:
    """返回某模型的候选超参列表（最多 ``max_trials`` 组，默认 30 组）。"""
    grid = PARAM_GRIDS.get(name)
    if grid is None:
        return [dict()]
    n = TUNE_MAX_TRIALS if max_trials is None else int(max_trials)
    return [dict(x) for x in grid[:max(1, n)]]


def search_space_table() -> list[dict]:
    """导出超参搜索空间摘要（供正文表 3 与 SI 表 T-N 直接生成）。"""
    rows = []
    for name, sp in PARAM_SPACES.items():
        if name == "gaussian_process":
            continue
        params_desc = "; ".join(
            f"{k}∈{v}" for k, v in sp.items() if k != "estimator"
        )
        rows.append(dict(
            model=name,
            estimator=sp["estimator"],
            n_trials=len(candidate_params(name)),
            search_space=params_desc,
        ))
    return rows
