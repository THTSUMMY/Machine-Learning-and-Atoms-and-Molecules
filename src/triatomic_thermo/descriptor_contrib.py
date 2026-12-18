# -*- coding: utf-8 -*-
r"""
描述符权重：每个热力学量里，各描述符占多少比重。

只做一件事，不做别的
--------------------
对每个 (划分口径, 目标) 取该口径下的**最优模型**，在留出集上逐列置换，
量出「打乱这一列，$R^2$ 掉多少」；负贡献截断到 0，再归一化成占比
$\sum_d w_{d,t}=1$。落一张表 + 一张柱状图。

$$w_{d,t}=\frac{\max(I_{d,t},0)}{\sum_{d'}\max(I_{d',t},0)},\qquad
I_{d,t}=\Delta R^2_{\text{perm}(d)}$$

口径约定
--------
* 特征矩阵 23 列：22 个原始光谱/组成常数 + 温度 $T$。解析派生量已退出特征，
  只作 $C_p$、$S^\circ$、$\Phi$、$\Delta H$ 四条曲线的残差基线与 L0 仿真器。
* 两种划分各算一套：随机 8:2（分子内插值）与分组 5 折（整分子留出）。
  同一套阈值、同一份最优模型选择规则，差异只来自「测试集里有没有见过这个分子」。
* 随机口径只有 1 折；分组口径 5 折，权重取**折均贡献**再归一化
  （逐折归一化再平均会让贡献小的折被放大）。``weight_sd`` 是逐折权重的
  SD，用来判断这个占比稳不稳 —— 分组口径下它常常和均值同量级。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import interpreter, model_zoo, pruning, residual, trainer
from .config import (CONTRIB_MAX_ROWS, CONTRIB_MIN_WEIGHT, CONTRIB_REPEATS,
                     FEATURE_COLUMNS, METRIC_DIR, METRIC_DIR_G,
                     N_FOLDS_GROUP, RANDOM_STATE, RESIDUAL_BASELINE,
                     TARGET_ORDER)
from .data_splitter import group_kfold, random_holdout

__all__ = ["best_model_map", "shared_splits", "run_weights", "save_weights",
           "load_weights", "PROTOCOLS", "PROTO_CN", "F_WEIGHT"]

F_WEIGHT = "descriptor_weight.csv"

PROTOCOLS = ("random", "group")
PROTO_CN = {"random": "随机 8:2（插值）", "group": "分组 5 折（整分子留出）"}
_DUMMY = "random_forest"


# ==================================================================== 取数
def best_model_map(metric_dir: Path | None = None,
                   metric_dir_g: Path | None = None) -> dict:
    """从已落盘指标表读每个 (口径, 目标) 的**最优模型**。

    分组口径读 ``metrics_group_kfold.csv`` 的折均 $R^2$，随机口径读
    ``metrics_random_split.csv``。表不存在时退回随机森林 —— 宁可跑一个
    有据可查的默认值，也不要因为缺表让整段分析崩掉。
    """
    out: dict[tuple[str, str], str] = {}
    spec = (("random", Path(metric_dir or METRIC_DIR) / "metrics_random_split.csv"),
            ("group", Path(metric_dir_g or METRIC_DIR_G) / "metrics_group_kfold.csv"))
    for proto, path in spec:
        if not path.exists():
            continue
        try:
            m = pruning.drop(pd.read_csv(path, encoding="utf-8-sig"))
        except (KeyError, pd.errors.EmptyDataError):
            continue
        if m.empty or "r2" not in m.columns:
            continue
        for tgt, g in m.groupby("target"):
            out[(proto, tgt)] = str(g.loc[g["r2"].idxmax(), "model"])
    return out


def shared_splits(df: pd.DataFrame, protocol: str,
                  folds: int = N_FOLDS_GROUP,
                  seed: int = RANDOM_STATE) -> list[tuple]:
    """全表统一的折结构（7 个目标共用，保证跨目标可比）。"""
    if protocol == "random":
        tr, te = random_holdout(len(df), seed=seed)
        return [(0, np.asarray(tr), np.asarray(te))]
    mol = df["molecule"].to_numpy()
    return [(k, np.asarray(a), np.asarray(b)) for k, (a, b)
            in enumerate(group_kfold(mol, n_splits=folds, seed=seed))]


# ==================================================================== 拟合
def _mask(idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    """只保留该目标有真值的行。"""
    idx = np.asarray(idx, int)
    return idx[np.isfinite(y[idx])]


def _fit(df, X, tr_a, te_a, y, model, b_col, seed):
    """拟合一个 (目标, 折) 的模型，返回 (估计器, X_eval, y_eval)。"""
    A, B = trainer._prepare_fold(df, X, tr_a, te_a, b_col)
    est = model_zoo.make(model, residual.model_n_features(A, b_col), seed=seed)
    if b_col:
        est = residual.ResidualRegressor(est, b_col)
    est.fit(A, y[tr_a])
    return est, B, y[te_a]


def _normalize(imp: np.ndarray) -> np.ndarray:
    """负贡献截断后归一化；全非正时退回绝对值，再不行就均匀。"""
    w = np.clip(np.asarray(imp, float), CONTRIB_MIN_WEIGHT, None)
    w = np.where(np.isfinite(w), w, 0.0)
    s = float(w.sum())
    if s <= 0:
        w = np.abs(np.asarray(imp, float))
        w = np.where(np.isfinite(w), w, 0.0)
        s = float(w.sum())
    if s <= 0:
        w = np.ones(len(w))
        s = float(len(w))
    return w / s


# ==================================================================== 主流程
def run_weights(df: pd.DataFrame, X: pd.DataFrame,
                cols: list[str] | None = None,
                protocols=PROTOCOLS,
                targets: list[str] | None = None,
                folds: int = N_FOLDS_GROUP,
                seed: int = RANDOM_STATE,
                logger=print) -> dict:
    """跑「贡献 → 权重占比」：两口径 × 7 目标 × 最优模型。"""
    say = logger or print
    cols = list(cols or FEATURE_COLUMNS)
    targets = list(targets or TARGET_ORDER)
    bmap = best_model_map()
    rows, per_row = [], []

    for proto in protocols:
        splits = shared_splits(df, proto, folds=folds, seed=seed)
        say(f"  [{proto}] {len(splits)} 折，共 {len(targets)} 个目标")
        for tgt in targets:
            y = df[tgt].to_numpy(float)
            b_col = RESIDUAL_BASELINE.get(tgt)
            model = bmap.get((proto, tgt), _DUMMY)
            imps = []
            for fold, tr, te in splits:
                tr_a, te_a = _mask(tr, y), _mask(te, y)
                if len(tr_a) < 50 or len(te_a) < 10:
                    continue
                est, Xe, ye = _fit(df, X, tr_a, te_a, y, model, b_col,
                                   seed + fold)
                tab = interpreter.permutation_importance(
                    est, Xe, ye, n_repeats=CONTRIB_REPEATS,
                    max_rows=CONTRIB_MAX_ROWS, seed=seed + 50 + fold,
                    columns=cols)
                imps.append(tab.set_index("feature")
                            .loc[cols, "importance"].to_numpy(float))
            if not imps:
                say(f"    {tgt:>13s} | 跳过（有效行不足）")
                continue
            I = np.vstack(imps)
            imp_mean = I.mean(axis=0)
            w_mean = _normalize(imp_mean)
            w_folds = np.vstack([_normalize(r) for r in I])
            rows += [dict(protocol=proto, target=tgt, model=model,
                          feature=c, importance=float(a), weight=float(b))
                     for c, a, b in zip(cols, imp_mean, w_mean)]
            per_row += [dict(protocol=proto, target=tgt, model=model,
                             feature=c, weight_sd=float(sd))
                        for c, sd in zip(cols, w_folds.std(axis=0))]
            top = np.argsort(-w_mean)[:3]
            say(f"    {tgt:>13s} | {model:<18s} 首位 "
                + "、".join(f"{cols[i]} {w_mean[i]:.2f}" for i in top))

    w = pd.DataFrame(rows)
    if not w.empty and per_row:
        w = w.merge(pd.DataFrame(per_row),
                    on=["protocol", "target", "model", "feature"], how="left")
        w["rank"] = (w.groupby(["protocol", "target"])["weight"]
                     .rank(ascending=False, method="first").astype(int))
        w = w.sort_values(["protocol", "target", "rank"]).reset_index(drop=True)
    return dict(weight=w, cols=cols, targets=targets,
                protocols=tuple(protocols))


# ==================================================================== 落盘
def save_weights(out: dict, out_dir: Path | None = None) -> dict:
    d = Path(out_dir or METRIC_DIR)
    d.mkdir(parents=True, exist_ok=True)
    w = out["weight"]
    if w.empty:
        return {}
    p = d / F_WEIGHT
    w.to_csv(p, index=False, encoding="utf-8-sig")
    return {F_WEIGHT: str(p)}


def load_weights(out_dir: Path | None = None) -> pd.DataFrame:
    p = Path(out_dir or METRIC_DIR) / F_WEIGHT
    if not p.exists():
        raise FileNotFoundError(f"缺权重表 {p}；先跑 python run_pipeline.py weights")
    return pd.read_csv(p, encoding="utf-8-sig")
