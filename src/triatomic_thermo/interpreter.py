# -*- coding: utf-8 -*-
"""
描述符贡献分析（置换重要性）。

为什么用置换而不是 ``feature_importances_``
--------------------------------------------
树模型的 ``feature_importances_`` 是「分裂增益」的归一化，偏向高基数特征，
且 GPR / NN 根本没有这个属性。置换重要性是**与模型无关**的：把某一列
随机打乱，看测试集 R² 掉多少。掉得越多，说明该描述符承载的信息越不可替代。
这样各模型才能放在同一根轴上比较。

实现细节
--------
* 在**测试集**上做，不看训练集（否则测的是记忆而非泛化）；
* 行数上限 ``max_rows``：GPR 的 predict 是 O(n·m)，全量 220 行足够稳定；
* 重复 ``n_repeats`` 次取均值，同时记录 SD，避免单次打乱抽到极端情况；
* 用 R² 下降而不是 RMSE 增量，便于跨目标比较（不同目标量纲差 3 个数量级）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .config import RANDOM_STATE


def permutation_importance(model, X: pd.DataFrame, y: np.ndarray,
                           n_repeats: int = 4, max_rows: int = 260,
                           seed: int = RANDOM_STATE,
                           columns: list[str] | None = None) -> pd.DataFrame:
    """返回长表：feature / importance（R² 下降均值）/ sd。

    参数
    ----
    model : 已拟合的估计器
    X     : 测试集特征（DataFrame）
    y     : 测试集真值
    """
    cols = list(columns or X.columns)
    rng = np.random.default_rng(seed)

    # 保持 DataFrame：模型是在带列名的 DataFrame 上 fit 的，喂 numpy 会让
    # sklearn 每次 predict 都发一条 "X does not have valid feature names"，
    # 175 个模型 × 53 列 × 4 次重复会产生上万条警告，把真正的警告淹掉。
    #
    # ``columns`` 只限定**被置换**的列，不裁剪喂给模型的矩阵：残差目标
    # （Cp/S）的估计器还要从 X 里读载体列 b，裁掉就会 KeyError。载体列
    # 本身不参与置换，因此不会伪装成高重要性。
    Xd = X.astype(float)
    yv = np.asarray(y, float)

    if len(yv) > max_rows:
        pick = rng.choice(len(yv), size=max_rows, replace=False)
        Xd, yv = Xd.iloc[pick], yv[pick]

    # 特征里可能带 NaN（FeBr2/FeI2 缺 D_e）。模型训练时用的是
    # 折内填补值，这里没有那份 fill，就用本子集的中位数顶上 —— 置换重要性
    # 只比较"打乱前后"，同一套填补对所有特征一致，不影响排序。
    if Xd.isna().any().any():
        Xd = Xd.fillna(Xd.median(numeric_only=True)).fillna(0.0)

    base = r2_score(yv, model.predict(Xd))
    rows = []
    for name in cols:
        col = Xd[name].to_numpy(float)
        drops = []
        for _ in range(n_repeats):
            Xp = Xd.copy()
            Xp[name] = rng.permutation(col)      # 打乱该列，其余列不动
            drops.append(base - r2_score(yv, model.predict(Xp)))
        rows.append(dict(feature=name, importance=float(np.mean(drops)),
                         sd=float(np.std(drops)), base_r2=float(base)))
    out = pd.DataFrame(rows).sort_values("importance", ascending=False)
    return out.reset_index(drop=True)


def native_importance(model, columns: list[str]) -> pd.DataFrame | None:
    """树模型自带的增益重要性，仅用于交叉验证置换结果。"""
    if not hasattr(model, "feature_importances_"):
        return None
    imp = np.asarray(model.feature_importances_, float)
    if len(imp) != len(columns):
        return None
    return (pd.DataFrame({"feature": columns, "gain_importance": imp})
            .sort_values("gain_importance", ascending=False)
            .reset_index(drop=True))


def top_features(table: pd.DataFrame, k: int = 12) -> list[str]:
    """取前 k 个重要特征（忽略负值 —— 负值意味着打乱后反而更准，属噪声）。"""
    pos = table[table["importance"] > 0]
    return list(pos.head(k)["feature"])


def summarize_across_models(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """把多个模型的重要性表拼成宽表，列为模型，行为特征。

    用于「描述符 × 模型」的分组柱状图：同一特征在不同模型下是否都重要，
    能区分「数据的性质」与「某个算法的偏好」。
    """
    frames = []
    for model, tab in tables.items():
        frames.append(tab[["feature", "importance"]].rename(
            columns={"importance": model}))
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="feature", how="outer")
    out = out.fillna(0.0)
    out["mean"] = out.drop(columns="feature").mean(axis=1)
    return out.sort_values("mean", ascending=False).reset_index(drop=True)


def permutation_importance_folds(fitted: dict, X: pd.DataFrame,
                                 y_by_target: dict, folds: list,
                                 n_repeats: int = 4, max_rows: int = 260,
                                 seed: int = RANDOM_STATE,
                                 molecules: np.ndarray | None = None,
                                 df: pd.DataFrame | None = None,
                                 columns: list[str] | None = None
                                 ) -> pd.DataFrame:
    """分组口径的置换重要性：每折用该折模型在**该折留出分子**上做，再跨折加权平均。

    为什么不能只在一折上算
    ----------------------
    某一折只含 3–4 个分子。只拿那一折做置换，量到的是"这几个分子的特性"，
    而不是"描述符对预测的普遍贡献"。这里对 5 折分别做，按折样本量加权平均，
    同时记录**折间 SD** —— 它直接说明这个描述符的重要性是否稳定。

    参数
    ----
    fitted : {(模型, 目标, 折号): 已拟合估计器}
    y_by_target : {目标: 全长真值数组}
    folds : [(训练下标, 测试下标), ...] 或 [(折号, 训练下标, 测试下标), ...]
    molecules : 全表分子列。给了它以后，含缺测的目标（fH/fG/logKf 共 229 行）
        会**按该目标的有效行重新切折**，与 ``trainer`` 训练时的划分严格一致；
        不给则退回 ``folds`` 的原始索引（只适用于 7 个目标都齐全的数据）。
    """
    from .data_splitter import group_kfold

    # 按**折号**建索引，不用列表位置：group_kfold 在分子数少于折数时会跳过
    # 空折，此时 enumerate 出来的序号与折号不再一致，取错测试集就会把
    # 重要性算到别的分子上。
    if folds and len(folds[0]) == 3:
        test_of = {int(k): te for k, _, te in folds}
    else:
        test_of = {k: te for k, (_, te) in enumerate(folds)}

    mol = None if molecules is None else np.asarray(molecules)
    cache: dict[str, dict[int, np.ndarray]] = {}

    def _test_index(tgt: str, fold: int) -> np.ndarray:
        """该折在该目标**有效行子集**上的测试行号（已映射回原表行号）。

        trainer 是按目标过滤 NaN 后重新切折的（见 run_benchmark）。这里若
        直接沿用全表折索引，会同时犯两个错：① 行号错位；② 折里混进模型
        训练时见过的行，重要性被系统性低估。
        """
        y_all = np.asarray(y_by_target[tgt], float)
        if mol is None or np.all(np.isfinite(y_all)):
            return test_of[fold]
        if tgt not in cache:
            ok = np.flatnonzero(np.isfinite(y_all))
            # 同一份分子集合 + 同一个种子 → 与 trainer 完全相同的折
            folds_t = group_kfold(mol[ok])
            cache[tgt] = {k: ok[te] for k, (_, te) in enumerate(folds_t)}
        return cache[tgt][fold]

    rows = []
    for key, est in fitted.items():
        # fitted 里同时有**按折**的键 ``(模型, 目标, 折号)`` 和**代表模型**的键
        # ``(模型, 目标)``（后者供 save_best_models 落盘）。这里只要前者 ——
        # 代表模型已经在某一折里出现过，重复计算只会让权重多算一次。
        if len(key) != 3:
            continue
        model, tgt, fold = key
        if fold not in test_of:
            continue
        te = _test_index(tgt, fold)
        Xte = X.iloc[te]
        if df is not None:
            # 残差目标的估计器需要载体列 b；它不参与置换（见 columns）
            from . import residual
            from .config import RESIDUAL_BASELINE
            b = RESIDUAL_BASELINE.get(tgt)
            Xte = residual.attach_baseline(df, Xte, Xte.index, b)
        tab = permutation_importance(est, Xte,
                                     np.asarray(y_by_target[tgt])[te],
                                     n_repeats=n_repeats, max_rows=max_rows,
                                     seed=seed,
                                     columns=columns or list(X.columns))
        tab = tab.assign(model=model, target=tgt, fold=fold, n=len(te))
        rows.append(tab)
    if not rows:
        # 不能静默返回空表：空表会被原样写成 CSV，下游作图只会画出一张空图，
        # 而日志里显示"重要性完成"。这里直接报错，指向最可能的原因。
        raise ValueError(
            "没有找到按折的估计器（键应为 (模型, 目标, 折号)）。"
            f"当前 fitted 的键长度分布：{sorted({len(k) for k in fitted})}；"
            "请用 trainer.run_benchmark(..., protocol='group', keep_folds=True)")

    all_tab = pd.concat(rows, ignore_index=True)
    all_tab["w"] = (all_tab["n"] /
                    all_tab.groupby(["target", "model"])["n"].transform("sum"))
    all_tab["wimp"] = all_tab["importance"] * all_tab["w"]

    agg = (all_tab.groupby(["target", "model", "feature"], as_index=False)
           .agg(importance=("wimp", "sum"),
                sd=("importance", "std"),          # 折间离散，不是打乱噪声
                base_r2=("base_r2", "mean"),
                n_folds=("fold", "nunique")))
    return agg.sort_values(["target", "model", "importance"],
                           ascending=[True, True, False]).reset_index(drop=True)


__all__ = ["permutation_importance", "permutation_importance_folds",
           "native_importance", "top_features", "summarize_across_models"]

