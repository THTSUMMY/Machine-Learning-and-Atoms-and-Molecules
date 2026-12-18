# -*- coding: utf-8 -*-
"""逐目标剔弱模型的唯一入口。

策略写在 ``config.PRUNED_MODELS`` 里，本模块只负责把它翻译成三种用法：

    active_models(tgt, models)   训练/重要性循环里该跑哪些模型
    drop(df)                     过滤任何带 target+model 两列的指标/预测长表
    summary()                    当前策略的可读清单（报告与日志用）

为什么单独成模块而不是散在调用点：训练、绘图、报告三处必须用**同一份**
策略。任何一处漏过滤，就会出现「图里少一个模型、表里多一个模型」的不一致，
而这种不一致在 5 模型 × 7 目标的矩阵里很难靠肉眼发现。
"""
from __future__ import annotations

import pandas as pd

from .config import (MODEL_ORDER, MODEL_SHORT, PRUNED_MODELS, PRUNED_REASON,
                     TARGETS)

__all__ = ["active_models", "drop", "excluded", "footnote", "is_pruned",
           "summary"]


def excluded(target: str) -> tuple[str, ...]:
    """该目标被剔除的模型名（配置里没写的目标视为不剔）。"""
    return tuple(PRUNED_MODELS.get(target, ()))


def is_pruned(target: str, model: str) -> bool:
    return model in excluded(target)


def active_models(target: str, models=None) -> list[str]:
    """该目标实际要跑的模型，保持传入顺序（默认按 ``MODEL_ORDER``）。"""
    base = list(models) if models is not None else list(MODEL_ORDER)
    drop = set(excluded(target))
    return [m for m in base if m not in drop]


def drop(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """过滤掉被剔除的 (target, model) 行。

    输入可以是指标长表、逐点预测长表或置换重要性长表 —— 只要同时有
    ``target`` 与 ``model`` 两列。没有这两列时原样返回，方便调用点不加判断
    直接套用（例如分组口径的 pooled 表缺 model 之外还会缺 target 的情况）。
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "target" not in df.columns or "model" not in df.columns:
        return df
    bad = {(t, m) for t, ms in PRUNED_MODELS.items() for m in ms}
    keep = [(t, m) not in bad for t, m in zip(df["target"], df["model"])]
    if all(keep):
        return df
    return df.loc[keep].reset_index(drop=True)


def summary() -> pd.DataFrame:
    """一行一个被剔组合，附累计剔掉的目标数，便于写进报告脚注。"""
    rows = []
    for tgt in TARGETS:
        for model in excluded(tgt):
            rows.append({"target": tgt,
                         "target_short": TARGETS[tgt]["short"],
                         "model": model,
                         "model_short": MODEL_SHORT.get(model, model)})
    return pd.DataFrame(rows)


def footnote() -> str:
    """报告脚注：按模型归并目标，并附剔除理由（config.PRUNED_REASON）。"""
    rows = summary()
    if rows.empty:
        return ""
    parts = []
    for model, g in rows.groupby("model", sort=False):
        short = MODEL_SHORT.get(model, model)
        tgt_txt = "、".join(g["target_short"])
        reason = PRUNED_REASON.get(model)
        parts.append(f"**{short}**（{tgt_txt}）"
                     + (f" —— {reason}" if reason else ""))
    return "；".join(parts)
