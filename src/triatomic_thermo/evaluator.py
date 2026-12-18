# -*- coding: utf-8 -*-
"""
回归指标。

为什么不只用 R²
----------------
R² = 1 − SSE/SST，分母是目标自身的方差。同一个模型在低温段 MSE 更小、
但方差也更小，R² 反而更低 —— 只报 R² 会得出"低温更难"的反向结论。
所以这里固定输出 R² / RMSE / MAE / 偏差 / 最大绝对误差 五项，
MAPE 只在真值不过零时才给（Δ_fH、Δ_fG、lg K_f 会穿过 0，分母趋零时
MAPE 能算出 10¹¹ % 这种无意义的数字）。
"""
from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred, crosses_zero: bool = False) -> dict:
    """计算五项核心指标 + 可选的 MAPE。"""
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]

    err = p - y
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")

    out = dict(
        n=int(len(y)),
        r2=float(r2),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        mae=float(np.mean(np.abs(err))),
        bias=float(np.mean(err)),
        max_abs=float(np.max(np.abs(err))),
        mape=float("nan"),
    )
    if not crosses_zero:
        denom = np.abs(y)
        good = denom > 1e-9
        if good.any():
            out["mape"] = float(np.mean(np.abs(err[good] / denom[good])) * 100.0)
    return out


def r2_by_group(group: np.ndarray, y_true, y_pred) -> "object":
    """分组 R²：每个分子单独算一次，用于看"哪些分子被预测坏了"。"""
    import pandas as pd
    g = pd.Series(np.asarray(group))
    y = pd.Series(np.asarray(y_true, float))
    p = pd.Series(np.asarray(y_pred, float))
    rows = []
    for key, idx in g.groupby(g).groups.items():
        yy, pp = y.loc[idx].to_numpy(), p.loc[idx].to_numpy()
        sst = float(np.sum((yy - yy.mean()) ** 2))
        rows.append(dict(molecule=key, n=len(idx),
                         r2=1.0 - float(np.sum((pp - yy) ** 2)) / sst if sst > 0 else np.nan,
                         rmse=float(np.sqrt(np.mean((pp - yy) ** 2))),
                         bias=float(np.mean(pp - yy))))
    return pd.DataFrame(rows).sort_values("rmse", ascending=False)


def pooled_by_target_model(preds, crosses_zero_map: dict | None = None) -> "object":
    """把 K 折的逐点预测**拼起来**重算指标（每行只出现一次）。

    为什么需要它
    ------------
    分组口径下报告给的是「5 折 R² 的均值」，那个数字**不对应任何一张散点图**：
    每折的 R² 用该折自己的方差做分母，池化后的 R² 用全样本方差做分母，两者不等。

    parity 图、模型对比柱状图必须与散点严格一致，所以这里单独算一份池化的。
    两份指标各存一个 CSV，并在图上注明用的是哪一份。
    """
    import pandas as pd
    from .config import TARGETS

    cz = crosses_zero_map or {t: m["crosses_zero"] for t, m in TARGETS.items()}
    rows = []
    for (tgt, model), sub in preds.groupby(["target", "model"], sort=False):
        m = regression_metrics(sub["y_true"], sub["y_pred"],
                               crosses_zero=bool(cz.get(tgt, False)))
        m.update(target=tgt, model=model, protocol="group_pooled")
        rows.append(m)
    cols = ["target", "model", "protocol", "n", "r2", "rmse", "mae",
            "bias", "max_abs", "mape"]
    return pd.DataFrame(rows)[cols]


__all__ = ["regression_metrics", "r2_by_group", "pooled_by_target_model"]

