# -*- coding: utf-8 -*-
"""划分协议与指标口径的不变量测试。

不依赖 pytest（本机环境未安装），直接运行：

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_protocols.py

每个 test_* 函数用 assert 表达一条**必须成立**的性质。这些性质是
"两套产物可以并列汇报"的前提 —— 一旦某条被打破，分组口径的数字就
不能再当作外推能力来读。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import data_splitter, evaluator, feature_builder, trainer  # noqa: E402
from triatomic_thermo.config import CLEAN_CSV, N_FOLDS_GROUP    # noqa: E402


def _df() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")


# ------------------------------------------------------------------ 随机
def test_random_split_sizes_and_disjoint():
    n = len(_df())          # 不写死行数：换数据表后这条测试应自动跟随
    tr, te = data_splitter.random_holdout(n)
    assert len(tr) + len(te) == n, "训练+测试必须覆盖全部行"
    assert len(set(tr) & set(te)) == 0, "训练与测试不得有交集"
    assert abs(len(te) / n - 0.2) < 0.01, "测试比例应接近 20%"


def test_random_split_keeps_every_molecule():
    df = _df()
    tr, te = data_splitter.random_holdout(len(df))
    mol = df["molecule"].to_numpy()
    assert set(mol[tr]) == set(mol[te]), "随机口径下每个分子两侧都应有"


# ------------------------------------------------------------------ 分组
def test_group_folds_cover_all_rows_once():
    df = _df()
    mol = df["molecule"].to_numpy()
    seen = np.zeros(len(df), int)
    for tr, te in data_splitter.group_kfold(mol):
        assert len(set(tr) & set(te)) == 0
        seen[te] += 1
    assert seen.min() == 1 and seen.max() == 1, "每行必须恰好被留出一次"


def test_group_folds_never_share_molecule():
    df = _df()
    mol = df["molecule"].to_numpy()
    for tr, te in data_splitter.group_kfold(mol):
        assert set(mol[tr]).isdisjoint(set(mol[te])), "测试分子不得出现在训练集"


def test_group_fold_count_and_balance():
    mol = _df()["molecule"].to_numpy()
    folds = list(data_splitter.group_kfold(mol))
    assert len(folds) == N_FOLDS_GROUP
    sizes = [len(set(mol[te])) for _, te in folds]
    assert sum(sizes) == len(set(mol)), "各折分子数之和应等于分子总数"
    assert max(sizes) - min(sizes) <= 1, "分子应尽量均分到各折"


def test_group_folds_reproducible_and_seed_dependent():
    mol = _df()["molecule"].to_numpy()
    a = [set(mol[te]) for _, te in data_splitter.group_kfold(mol, seed=42)]
    b = [set(mol[te]) for _, te in data_splitter.group_kfold(mol, seed=42)]
    c = [set(mol[te]) for _, te in data_splitter.group_kfold(mol, seed=7)]
    assert a == b, "同一种子必须得到同一套折"
    assert a != c, "不同种子应改变折的构成（否则分组前打乱没生效）"


def test_group_split_independent_of_row_order():
    """换行序不应改变折的构成 —— 这是弃用 GroupKFold 的原因。"""
    df = _df()
    mol = df["molecule"].to_numpy()
    shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    mol2 = shuffled["molecule"].to_numpy()

    def signature(m):
        return [frozenset(m[te]) for _, te in data_splitter.group_kfold(m)]

    assert signature(mol) == signature(mol2), "折成员应与行序无关"


# ------------------------------------------------------------------ 温度
def test_temperature_holdout_is_interval():
    df = _df()
    t = df["T/K"].to_numpy(float)
    tr, te = data_splitter.temperature_holdout(t, 2000.0, 3000.0)
    assert len(tr) > 0 and len(te) > 0
    assert len(tr) + len(te) == len(t)
    assert set(tr).isdisjoint(te)
    assert np.all((t[te] >= 2000.0) & (t[te] < 3000.0)), "测试必须全在留出区间"
    assert np.all((t[tr] < 2000.0) | (t[tr] >= 3000.0)), "训练必须在区间两侧"


def test_temperature_extrapolation_is_ordered():
    df = _df()
    t = df["T/K"].to_numpy(float)
    tr, te = data_splitter.temperature_extrapolation(t, 2000.0)
    assert len(tr) > 0 and len(te) > 0
    assert len(tr) + len(te) == len(t)
    assert t[tr].max() <= 2000.0 < t[te].min(), "训练温度必须全部低于测试温度"


def test_temperature_extrapolation_protocol_runs():
    """trainer 的温度外推分支要能跑通，且指标表带正确的 protocol。"""
    df = _df()
    X, cols = feature_builder.build_matrix(df)
    m, p, _ = trainer.run_benchmark(
        df, X, cols, models=["gradient_boosting"], targets=["Cp"],
        protocol="temperature_extrapolation", temp_train_max=2000.0,
        verbose=False)
    assert len(m) == 1, "应只产生一个 (目标, 模型) 组合"
    assert m.iloc[0]["protocol"] == "temperature_extrapolation"
    assert int(m.iloc[0]["n"]) > 0
    assert set(p["T/K"].unique()).issubset(set(df.loc[df["T/K"] > 2000.0, "T/K"]))


# ------------------------------------------------------------------ 指标
def test_pooled_metrics_matches_direct_r2():
    df = _df()
    y = df["Cp"].to_numpy(float)
    rng = np.random.default_rng(0)
    p = y + rng.normal(0, 2.0, len(y))
    preds = pd.DataFrame({"target": "Cp", "model": "m",
                          "y_true": y, "y_pred": p})
    got = evaluator.pooled_by_target_model(preds)
    r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
    assert abs(float(got.loc[0, "r2"]) - r2) < 1e-10, "池化 R² 必须与手算一致"
    assert int(got.loc[0, "n"]) == len(y)


def test_fold_mean_differs_from_pooled():
    """两类指标的数值不应相同 —— 若相同说明其中一处算错了。"""
    df = _df()
    mol = df["molecule"].to_numpy()
    y = df["Cp"].to_numpy(float)
    rows, preds = [], []
    for k, (tr, te) in enumerate(data_splitter.group_kfold(mol)):
        # 一个刻意有偏的"模型"：用训练均值预测，保证各折误差不同
        p = np.full(len(te), y[tr].mean())
        rows.append(evaluator.regression_metrics(y[te], p)["r2"])
        preds.append(pd.DataFrame({"target": "Cp", "model": "m",
                                   "y_true": y[te], "y_pred": p}))
    fold_mean = float(np.mean(rows))
    pooled = float(evaluator.pooled_by_target_model(
        pd.concat(preds, ignore_index=True)).loc[0, "r2"])
    assert fold_mean != pooled


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:                        # noqa: BLE001
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(tests)} 通过")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
