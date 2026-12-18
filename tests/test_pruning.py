# -*- coding: utf-8 -*-
"""剔弱策略的不变量测试。

不依赖 pytest，直接运行::

    E:\\VS\\ml-env\\Scripts\\python.exe tests\\test_pruning.py

守的是三条容易被悄悄破坏的性质：

    1. 策略只从 config 来，别处不许另写一份剔除名单
    2. 训练循环真的跳过被剔组合（不是画图时才过滤）
    3. 落盘产物里不出现被剔组合的图与 joblib（否则下次跑图会复活）
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import feature_builder, pruning, trainer  # noqa: E402
from triatomic_thermo.config import (CLEAN_CSV, FIG_DIR, FIG_DIR_G,  # noqa: E402
                                     METRIC_DIR, METRIC_DIR_G, MODEL_DIR,
                                     MODEL_DIR_G, MODEL_ORDER, PRUNED_MODELS,
                                     TARGETS, TARGET_ORDER)


def test_policy_shape():
    """每个被剔的目标与模型都必须是已知名称，否则过滤会静默失效。"""
    for tgt, models in PRUNED_MODELS.items():
        assert tgt in TARGET_ORDER, f"未知目标：{tgt}"
        for m in models:
            assert m in MODEL_ORDER, f"未知模型：{m}"


def test_active_models_per_target():
    """被剔的组合不出现，其余保持 MODEL_ORDER 的顺序与数量。"""
    for tgt in TARGET_ORDER:
        got = pruning.active_models(tgt)
        assert set(got).isdisjoint(set(pruning.excluded(tgt)))
        assert len(got) == len(MODEL_ORDER) - len(pruning.excluded(tgt))
        assert got == [m for m in MODEL_ORDER if m in got], "顺序被改变"
    # 具体口径：GPR 全目标停用；P0 后 NN 在 Cp/S/Phi 也放开
    assert all("gaussian_process" not in pruning.active_models(t)
               for t in TARGET_ORDER)
    assert pruning.active_models("Cp") == ["random_forest", "gradient_boosting",
                                          "xgboost", "neural_network"]
    assert "neural_network" in pruning.active_models("fH")


def test_drop_is_exact_and_idempotent():
    """drop 只删登记的 (目标, 模型)，且重复调用不再变化。"""
    rows = [(t, m, 0.5) for t in TARGET_ORDER for m in MODEL_ORDER]
    df = pd.DataFrame(rows, columns=["target", "model", "r2"])
    out = pruning.drop(df)
    n_pruned = sum(len(v) for v in PRUNED_MODELS.values())
    assert len(df) - len(out) == n_pruned
    assert pruning.drop(out) is out or len(pruning.drop(out)) == len(out)

    # 没有 target/model 两列的表原样返回（筛选不该误伤别的 CSV）
    other = pd.DataFrame({"a": [1, 2]})
    assert pruning.drop(other) is other
    assert pruning.drop(None) is None


def test_trainer_skips_pruned_pairs():
    """只点 GPR 跑 Cp：应当一行指标都不产出，而不是报错或偷偷跑。"""
    df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig").head(320)
    X, cols = feature_builder.build_matrix(df)
    metrics, preds, fitted = trainer.run_benchmark(
        df, X, cols, models=["gaussian_process"], targets=["Cp"],
        protocol="random", verbose=False)
    assert metrics.empty and preds.empty and not fitted

    # 换成留存模型，同一份数据必须跑得出结果
    metrics, preds, _ = trainer.run_benchmark(
        df, X, cols, models=["random_forest"], targets=["Cp"],
        protocol="random", verbose=False)
    assert len(metrics) == 1 and len(preds) > 0


def test_artifacts_have_no_pruned_models():
    """落盘的图与 joblib 里不能有被剔组合（有就说明过滤漏了一处）。"""
    checked = 0
    for tgt, models in PRUNED_MODELS.items():
        folder = TARGETS[tgt]["folder"]
        for m in models:
            for root in (FIG_DIR, FIG_DIR_G):
                for ext in (".png", ".pdf"):
                    p = root / folder / f"fig02_parity_{m}{ext}"
                    assert not p.exists(), f"残留图表：{p}"
            for root in (MODEL_DIR, MODEL_DIR_G):
                p = root / f"model_{TARGETS[tgt]['short']}_{m}.joblib"
                assert not p.exists(), f"残留模型：{p}"
            checked += 1
    assert checked == sum(len(v) for v in PRUNED_MODELS.values())


def test_metric_tables_have_no_pruned_rows():
    """两套口径的指标表都不应再出现被剔组合（表是报告的唯一数据源）。"""
    for d in (METRIC_DIR, METRIC_DIR_G):
        for name in ("metrics_random_split.csv", "metrics_group_kfold.csv"):
            p = d / name
            if not p.exists():
                continue
            df = pd.read_csv(p, encoding="utf-8-sig")
            after = pruning.drop(df)
            assert len(after) == len(df), f"{p} 仍含被剔组合"
            assert set(df["model"]) <= set(MODEL_ORDER)


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"  [OK] {name}")
    print(f"\n{len(tests)} 项全部通过")


if __name__ == "__main__":
    _run_all()
