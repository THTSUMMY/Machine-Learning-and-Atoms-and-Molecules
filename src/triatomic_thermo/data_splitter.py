# -*- coding: utf-8 -*-
"""
数据划分策略。

本工程的主评估口径是**训练 / 验证 / 测试三段划分**，分两大板块：

    整分子留出（molecule3）
        159 个分子按 70/15/15 切成 train / val / test。同一分子的全部温度点
        只能落在同一段；验证集用于调参，测试集只在最后评估一次。

    整温度区间留出（temperature3）
        T < 3000 K 训练；3000 ≤ T < 5000 K 验证；T ≥ 5000 K 测试。
        测试温区完全不参与拟合与调参。

此外保留三种可选复核口径作对照，不参与新的主评估：
    random_holdout             行级随机 8:2（分子内插值）
    group_kfold                整分子 5 折
    temperature_holdout        留出一段温区、两侧训练（宽间隔插值）
    temperature_extrapolation  低温训练、高温测试（温度轴真外推）

所有口径共用同一份特征与同一套模型，差异只来自划分。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (GROUP_SHUFFLE, MOLECULE_SPLIT, N_FOLDS_GROUP,
                     RANDOM_STATE, TEMP3_TRAIN_MAX, TEMP3_VAL_MAX,
                     TEST_SIZE)


# ------------------------------------------------------------------ 随机（主口径）
def random_holdout(n_rows: int, test_size: float = TEST_SIZE,
                   seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """行级随机划分 —— 插值口径。

    返回 (训练下标, 测试下标)。
    """
    idx = np.arange(n_rows)
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed,
                              shuffle=True)
    return np.sort(tr), np.sort(te)


def repeated_random_holdout(n_rows: int, test_size: float = TEST_SIZE,
                            n_repeats: int = 10,
                            base_seed: int = RANDOM_STATE):
    """重复多次随机划分的**下标生成器**（只切数据，不训练）。

    注意：实际的重复训练走 ``trainer.repeat_random`` —— 它直接调用
    ``random_holdout`` 并记录每次的指标，本函数仅用于"只想遍历划分、
    不训练"的场景（如检查划分稳定性）。
    """
    for k in range(n_repeats):
        yield k, random_holdout(n_rows, test_size, base_seed + k)


# ------------------------------------------------------------------ 三段划分（主口径）
def molecule_holdout_three_way(
        molecule: np.ndarray,
        val_size: float = MOLECULE_SPLIT[1],
        test_size: float = MOLECULE_SPLIT[2],
        seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整分子 train / val / test 三段划分。

    以**分子**为最小单位切分：同一个分子的所有温度点只会进入同一段。
    先把分子清单排序，再按 seed 切两刀（train vs holdout，holdout 内部再切
    val/test），因此结果与输入行序无关，重跑可复现。

    返回 ``(train_idx, val_idx, test_idx)``，均为原表行号且已排序。
    """
    mol = np.asarray(molecule)
    uniq = np.sort(pd.unique(mol))
    n = len(uniq)
    if n < 6:
        raise ValueError(f"分子数 {n} 太少，无法切 train/val/test 三段")
    if not (0.0 < val_size < 1.0 and 0.0 < test_size < 1.0):
        raise ValueError(f"val_size/test_size 必须在 (0,1)：{val_size}, {test_size}")
    hold = val_size + test_size
    if not (0.0 < hold < 1.0):
        raise ValueError(f"val+test 比例必须在 (0,1)：{hold}")

    train_m, hold_m = train_test_split(uniq, test_size=hold,
                                       random_state=seed)
    # 在 holdout 内部按 test/(val+test) 再切一刀，得到 val/test
    val_m, test_m = train_test_split(hold_m, test_size=test_size / hold,
                                     random_state=seed)

    split_of = {m: 0 for m in train_m}
    split_of.update({m: 1 for m in val_m})
    split_of.update({m: 2 for m in test_m})
    assign = np.array([split_of[m] for m in mol])
    return (np.sort(np.where(assign == 0)[0]),
            np.sort(np.where(assign == 1)[0]),
            np.sort(np.where(assign == 2)[0]))


def molecule_split_table(molecule: np.ndarray, tr: np.ndarray,
                         va: np.ndarray, te: np.ndarray) -> pd.DataFrame:
    """每分子一行：所属段、行数。用于落盘追溯与作图。"""
    mol = np.asarray(molecule)
    rows = []
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        s = pd.Series(mol[idx]).value_counts()
        for m, n in s.items():
            rows.append(dict(molecule=m, split=name, n_rows=int(n)))
    order = {"train": 0, "val": 1, "test": 2}
    return (pd.DataFrame(rows)
            .assign(_o=lambda d: d["split"].map(order))
            .sort_values(["_o", "molecule"])
            .drop(columns="_o")
            .reset_index(drop=True))


def temperature_train_val_test(
        temp: np.ndarray,
        train_max: float = TEMP3_TRAIN_MAX,
        val_max: float = TEMP3_VAL_MAX
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整温度区间三段划分。

    边界约定（保证互斥且覆盖全表）：
        train: T < train_max
        val:   train_max ≤ T < val_max
        test:  T ≥ val_max
    因此 3000 K 归验证、5000 K 归测试，不会同时落进两段。
    """
    t = np.asarray(temp, float)
    if not (train_max < val_max):
        raise ValueError(f"温度切点必须递增：{train_max} < {val_max}")
    tr = np.where(t < train_max)[0]
    va = np.where((t >= train_max) & (t < val_max))[0]
    te = np.where(t >= val_max)[0]
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        raise ValueError(
            f"温度三段划分出现空段：<{train_max} K {len(tr)} 行，"
            f"[{train_max},{val_max}) K {len(va)} 行，≥{val_max} K {len(te)} 行")
    return np.sort(tr), np.sort(va), np.sort(te)


# ------------------------------------------------------------------ 分组（对照口径）
def group_kfold(molecule: np.ndarray, n_splits: int = N_FOLDS_GROUP,
                shuffle: bool = GROUP_SHUFFLE, seed: int = RANDOM_STATE):
    """按分子分组的 K 折。同一分子的所有温度点必在同一侧。

    为什么不用 ``sklearn.GroupKFold``
    ---------------------------------
    GroupKFold **不打乱**，折的构成完全由样本的行顺序决定。同一份数据只要
    换一次行序（重新排序 CSV、合并新分子），折的成员就变，R² 也跟着变，
    等于结果不可复现。

    这里改为：先按种子打乱**分子**顺序，再顺序切成 K 组。分子数 18 → 每折
    3–4 个分子，且折成员只由 seed 决定，与行序无关。
    """
    mol = np.asarray(molecule)
    # 先按字典序固定分子清单，再打乱：pd.unique 返回的是"首次出现"顺序，
    # 直接用它会让折的构成随 CSV 行序漂移，排序后行序才真正无关。
    uniq = np.sort(pd.unique(mol))
    if shuffle:
        rng = np.random.default_rng(seed)
        uniq = uniq[rng.permutation(len(uniq))]

    fold_of = {m: i % n_splits for i, m in enumerate(uniq)}
    assign = np.array([fold_of[m] for m in mol])

    for k in range(n_splits):
        te = np.where(assign == k)[0]
        tr = np.where(assign != k)[0]
        if len(te) == 0:                     # 分子数少于折数时跳过空折
            continue
        yield np.sort(tr), np.sort(te)


def fold_molecules(molecule: np.ndarray, n_splits: int = N_FOLDS_GROUP,
                   shuffle: bool = GROUP_SHUFFLE,
                   seed: int = RANDOM_STATE) -> pd.DataFrame:
    """每折含哪些分子、多少行 —— 落到 CSV 便于追溯某折分数为何偏低。"""
    mol = np.asarray(molecule)
    rows = []
    for k, (tr, te) in enumerate(group_kfold(mol, n_splits, shuffle, seed)):
        m_te = sorted(set(mol[te]))
        rows.append(dict(fold=k, n_train=len(tr), n_test=len(te),
                         n_mol_test=len(m_te),
                         molecules=", ".join(m_te)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 温区留出
def temperature_holdout(temp: np.ndarray, lo: float, hi: float):
    """留出 [lo, hi) 温度区间作为测试集，两侧温度留在训练集。"""
    t = np.asarray(temp, float)
    te = np.where((t >= lo) & (t < hi))[0]
    tr = np.where(~((t >= lo) & (t < hi)))[0]
    return tr, te


def temperature_extrapolation(temp: np.ndarray, train_max: float):
    """低温（≤ train_max）训练、高温（> train_max）测试。

    这是真正的温度外推：树模型在测试温度上没有训练点，只能输出训练域
    边界附近的分段常数；解析 ``lnq`` 层则可以把温度函数延拓出去。两条
    口径的差值就是「温度外推代价」。
    """
    t = np.asarray(temp, float)
    tr = np.where(t <= train_max)[0]
    te = np.where(t > train_max)[0]
    return tr, te


# ------------------------------------------------------------------ 描述
def describe_split(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> dict:
    """划分诊断：分子重叠数、温度重叠、每个分子在测试集的点数。"""
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    tr_mol, te_mol = set(mol[tr]), set(mol[te])
    return dict(
        n_train=len(tr), n_test=len(te),
        n_mol_train=len(tr_mol), n_mol_test=len(te_mol),
        n_mol_overlap=len(tr_mol & te_mol),
        test_T_min=float(temp[te].min()) if len(te) else np.nan,
        test_T_max=float(temp[te].max()) if len(te) else np.nan,
        test_T_unique=int(len(np.unique(temp[te]))) if len(te) else 0,
        test_mol_share=len(te_mol) / max(len(tr_mol | te_mol), 1),
    )


def describe_three_way(df: pd.DataFrame, tr: np.ndarray, va: np.ndarray,
                       te: np.ndarray) -> dict:
    """三段划分诊断：行数、分子数、段间重叠、温度范围。

    ``n_mol_overlap_*`` 必须为 0；非零就说明同一分子跨段泄漏。
    """
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    sets = {k: set(mol[idx]) for k, idx in
            (("train", tr), ("val", va), ("test", te))}
    return dict(
        n_train=len(tr), n_val=len(va), n_test=len(te),
        n_mol_train=len(sets["train"]), n_mol_val=len(sets["val"]),
        n_mol_test=len(sets["test"]),
        n_mol_overlap_train_val=len(sets["train"] & sets["val"]),
        n_mol_overlap_train_test=len(sets["train"] & sets["test"]),
        n_mol_overlap_val_test=len(sets["val"] & sets["test"]),
        train_T_min=float(temp[tr].min()), train_T_max=float(temp[tr].max()),
        val_T_min=float(temp[va].min()), val_T_max=float(temp[va].max()),
        test_T_min=float(temp[te].min()), test_T_max=float(temp[te].max()),
        n_T_train=int(len(np.unique(temp[tr]))),
        n_T_val=int(len(np.unique(temp[va]))),
        n_T_test=int(len(np.unique(temp[te]))),
    )


__all__ = ["random_holdout", "repeated_random_holdout",
           "molecule_holdout_three_way", "molecule_split_table",
           "temperature_train_val_test", "group_kfold", "fold_molecules",
           "temperature_holdout", "temperature_extrapolation",
           "describe_split", "describe_three_way"]
