# -*- coding: utf-8 -*-
"""残差学习与 L0 对照。

    y = b(X) + g(X)

b 是已有的闭式解析基线（四条曲线分别为 ``cp_harmonic`` / ``s_harmonic`` /
``phi_rrho`` / ``H_rrho``），只由光谱常数与 T 算出，不含目标值；测试行
同样能算，不构成标签泄漏。g 由模型学习。三个生成量（fH/fG/logKf）没有
对应解析列，保持直接回归。

:class:`ResidualRegressor` 把「减基线 / 加回基线」封在估计器内部：

    fit(X, y)   -> 训练 g(X) = y - X[baseline_col]    （X 先去掉该列）
    predict(X)  -> 返回 X[baseline_col] + g.predict(X)

关键约定（2026-11-25 起）：``baseline_col`` 是**载体列**，不是特征。
2026-11-25 的口径收缩把 36 个解析派生量从特征矩阵里删干净了，但
``cp_harmonic`` / ``s_harmonic`` / ``phi_rrho`` / ``H_rrho`` 仍要在预测时
算得出来（它们只依赖光谱常数与 T）。因此本类在 ``fit`` / ``predict`` 里
**先把该列取出来当 b，再 drop 掉**，内部估计器永远看不到它 —— 与"b 是外部
物理模型，不是模型输入"的语义一致。特征数与模型超参只按 ``X.shape[1] - 1`` 计。

只对 config.RESIDUAL_BASELINE 里登记的四个目标启用；其余三个生成量没有
对应解析列，保持直接回归（``baseline_col=None`` 时本类退化为透明代理）。
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class ResidualRegressor(BaseEstimator, RegressorMixin):
    """在目标尺度上训练 delta、在原尺度上预测。"""

    def __init__(self, estimator=None, baseline_col: str | None = None):
        self.estimator = estimator
        self.baseline_col = baseline_col

    def _split(self, X) -> tuple:
        """返回 (喂给内部估计器的 X, 基线 b)。b 为 None 时原样返回。"""
        if not self.baseline_col:
            return X, None
        if not hasattr(X, "columns"):
            raise TypeError("ResidualRegressor 需要带列名的 DataFrame 才能定位基线列")
        if self.baseline_col not in X.columns:
            raise KeyError(
                f"基线列 {self.baseline_col!r} 不在特征矩阵中；请用 "
                "residual.attach_baseline(df, X, idx, col) 临时附加载体列")
        b = np.asarray(X[self.baseline_col], float)
        if not np.isfinite(b).all():
            raise ValueError(
                f"基线列 {self.baseline_col!r} 含 NaN/inf；解析基线必须完整，"
                "不能用训练集中位数填补后再当 b(X)")
        # 载体列**不进模型**：删掉后再 fit / predict
        return X.drop(columns=[self.baseline_col]), b

    def fit(self, X, y, **fit_params):
        Xm, b = self._split(X)
        target = np.asarray(y, float)
        if b is not None:
            target = target - b
        self.estimator_ = self.estimator
        self.estimator_.fit(Xm, target, **fit_params)
        self.n_features_in_ = Xm.shape[1]
        return self

    def predict(self, X):
        Xm, b = self._split(X)
        p = np.asarray(self.estimator_.predict(Xm), float)
        return p if b is None else p + b

    # 让 native_importance / GPR 抽样披露这类检查照常工作
    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_

    @property
    def n_fit_(self):
        return self.estimator_.n_fit_


def skill_score(mse_ml: float, mse_l0: float) -> float:
    """SS = 1 − MSE_ML / MSE_L0。L0 为解析基线直接当预测。"""
    if not np.isfinite(mse_l0) or mse_l0 <= 0:
        return float("nan")
    return float(1.0 - mse_ml / mse_l0)


def verdict(skill: float, has_baseline: bool) -> str:
    if not has_baseline:
        return "无解析基线（保持直接回归）"
    if not np.isfinite(skill):
        return "无法判定"
    return "正增益" if skill > 0 else "负结果"


def fold_baseline_metrics(y_true, y_pred, baseline, crosses_zero: bool = False) -> dict:
    """单折的 L0 对照：RMSE_L0、SS，以及用于跨折池化的两个 MSE。"""
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    b = np.asarray(baseline, float)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(b)
    mse_ml = float(np.mean((p[ok] - y[ok]) ** 2))
    mse_l0 = float(np.mean((b[ok] - y[ok]) ** 2))
    return dict(mse_ml=mse_ml, mse_l0=mse_l0,
                rmse_l0=float(np.sqrt(mse_l0)),
                skill_score=skill_score(mse_ml, mse_l0))


def attach_baseline(df, X, idx, baseline_col: str | None):
    """把解析基线作为**载体列**附加到 X（只给 ResidualRegressor 用）。

    ``idx`` 是原表行号（与 ``df`` 对齐，不是 X 的位置索引）。返回新的
    DataFrame，不改原对象；``baseline_col`` 为空时原样返回。
    """
    if not baseline_col:
        return X
    if baseline_col not in df.columns:
        raise KeyError(f"数据表里没有基线列 {baseline_col!r}")
    b = df[baseline_col].to_numpy(float)
    out = X.copy()
    out[baseline_col] = b[np.asarray(idx, int)]
    return out


def model_n_features(X, baseline_col: str | None) -> int:
    """内部估计器实际看到的特征数（载体列不算）。"""
    return int(X.shape[1] - (1 if baseline_col else 0))


__all__ = ["ResidualRegressor", "skill_score", "verdict",
           "fold_baseline_metrics", "attach_baseline", "model_n_features"]
