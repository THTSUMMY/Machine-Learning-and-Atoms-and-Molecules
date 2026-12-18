# -*- coding: utf-8 -*-
"""因果模块的纯函数不变量测试（不需要落盘产物、不重训模型）。

不依赖 pytest，直接运行::

    python tests/test_causal.py

覆盖 ``causal_invariance`` 的四个数值核：单变量 OLS、聚类充分统计量 / 重抽
bootstrap、残差化与偏相关。这些是把"不变性证据"算出来的最小可验证单元；
任何一次改了判据口径而没改测试，这里的 assert 会先失败。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo.causal_invariance import (  # noqa: E402
    _beta_from_sums,
    _cluster_bootstrap,
    _cluster_stats,
    _ols,
    _partial_corr,
    _residualize,
)

RNG = np.random.default_rng(20261212)


def test_ols_exact_slope() -> None:
    """y = 2 + 3x 上 OLS 必须精确还原 (β, R², n)。"""
    x = RNG.normal(size=200)
    y = 2.0 + 3.0 * x
    beta, r2, n = _ols(x, y)
    assert n == 200
    assert abs(beta - 3.0) < 1e-12, beta
    assert abs(r2 - 1.0) < 1e-12, r2


def test_ols_degenerate_is_nan() -> None:
    """常数 x、样本不足都返回 NaN 而不是抛异常（对应 role=weak 的触发点）。"""
    beta, r2, n = _ols(np.ones(50), RNG.normal(size=50))
    assert np.isnan(beta) and np.isnan(r2) and n == 50
    for k in (0, 1, 2):
        beta, r2, n = _ols(RNG.normal(size=k), RNG.normal(size=k))
        assert np.isnan(beta) and np.isnan(r2) and n == k


def test_cluster_stats_matches_ols() -> None:
    """按簇聚合后重算的 β 必须与直接 OLS 一致（bootstrap 的正确性前提）。"""
    k, m = 12, 25
    x = RNG.normal(size=k * m)
    y = 0.5 - 1.7 * x + 0.3 * RNG.normal(size=k * m)
    codes = np.repeat(np.arange(k), m)
    st = _cluster_stats(x, y, codes, k)
    assert st.shape == (k, 5)
    beta_direct, _, _ = _ols(x, y)
    beta_agg = _beta_from_sums(st.sum(axis=0, keepdims=True))[0]
    assert abs(beta_agg - beta_direct) < 1e-10, (beta_agg, beta_direct)


def test_beta_from_sums_guards() -> None:
    """n<3 或 Σ(x-x̄)²=0 的簇权重行必须给 NaN，不能给 0。"""
    agg = np.array([[50.0, 0.0, 1.0, 0.0, 0.0],      # 常数 x → 分母 0
                    [2.0, 1.0, 1.0, 1.0, 1.0],       # n=2
                    [10.0, 1.0, 2.0, 5.0, 3.0]])     # 正常
    out = _beta_from_sums(agg)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert np.isfinite(out[2])


def test_cluster_bootstrap_is_deterministic() -> None:
    """同 seed 两次重抽给出同一区间，且 lo ≤ 中位 ≤ hi（A5 可复算性的单测）。"""
    k, m = 10, 40
    codes = np.repeat(np.arange(k), m)
    x_tr = RNG.normal(size=k * m)
    y_tr = 1.0 + 0.9 * x_tr + 0.1 * RNG.normal(size=k * m)
    x_te = RNG.normal(size=k * m)
    y_te = 1.0 + 0.6 * x_te + 0.1 * RNG.normal(size=k * m)
    kw = dict(n_boot=200, seed=7, ci_level=0.9, eps=1e-8)
    a = _cluster_bootstrap(x_tr, y_tr, codes, x_te, y_te, codes, k, **kw)
    b = _cluster_bootstrap(x_tr, y_tr, codes, x_te, y_te, codes, k, **kw)
    assert a == b, (a, b)
    lo, hi, sd, n_ok, med = a
    assert n_ok == 200
    assert lo <= hi and lo <= med <= hi
    assert sd >= 0.0


def test_cluster_bootstrap_insufficient_is_nan() -> None:
    """簇内 x 恒定（这里只有 1 个簇、1 行）时每次重抽都退化，必须整体 NaN。"""
    x = np.array([1.0])
    y = np.array([2.0])
    codes = np.zeros(1, dtype=int)
    lo, hi, sd, n_ok, med = _cluster_bootstrap(
        x, y, codes, x, y, codes, 1,
        n_boot=50, seed=1, ci_level=0.9, eps=1e-8)
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(med) and np.isnan(sd)
    assert n_ok < 10


def test_residualize_removes_linear_trend() -> None:
    """残差化后与设计矩阵（含截距）正交；design=None 时等于去均值。"""
    z = RNG.normal(size=300)
    v = 2.0 + 5.0 * z + 0.1 * RNG.normal(size=300)
    design = np.column_stack([np.ones(300), z])
    r = _residualize(v, design)
    assert abs(float(r @ design[:, 1])) < 1e-10
    assert abs(float(r.mean())) < 1e-10
    d = _residualize(v, None)
    assert abs(float(d.mean())) < 1e-12


def test_partial_corr_sign_flip_is_detected() -> None:
    """边际相关≈0 但控制 z 后强负：这正是"稳定代理、非不变驱动"要识别的形态。"""
    z = RNG.normal(size=2000)
    u = RNG.normal(size=2000)
    x = z + u
    y = z - u
    marginal = float(np.corrcoef(x, y)[0, 1])
    partial, n = _partial_corr(x, y, [z])
    assert n == 2000
    assert abs(marginal) < 0.1, marginal
    assert partial < -0.95, partial


def test_partial_corr_guards() -> None:
    """样本不足、控制后方差为 0 都返回 NaN。"""
    r, n = _partial_corr(RNG.normal(size=4), RNG.normal(size=4), [])
    assert np.isnan(r) and n == 4
    z = RNG.normal(size=100)
    r, n = _partial_corr(z, RNG.normal(size=100), [z])   # x 被控制集完全解释
    assert np.isnan(r) and n == 100


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"\n{len(tests)} passed")
    return 0

# ------------------------------------------------- 稳健性审计的小单元（`causal_robustness`）
def test_webb_weights_are_standardized() -> None:
    """Webb 6 点权重必须 E[w]=0、E[w²]=1（wild-t 的构造前提）。"""
    from triatomic_thermo.causal_robustness import _WEBB

    assert len(_WEBB) == 6
    assert abs(float(np.mean(_WEBB))) < 1e-12
    assert abs(float(np.mean(_WEBB ** 2)) - 1.0) < 1e-12
    # 对称：排序后 w[i] == -w[-1-i]
    s = np.sort(_WEBB)
    assert np.allclose(s, -s[::-1], atol=1e-12)


def test_rank_cf_vs_grad_matches_known_order() -> None:
    """|CE| 与 |grad| 完全同序时 ρ=1、n_same=n；且按分子分组排名。"""
    from triatomic_thermo.causal_robustness import rank_cf_vs_grad

    feats = ["Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "T/K"]
    cf_rows, gr_rows = [], []
    for mol in ("M1", "M2"):
        for d in (-10.0, 10.0):
            for i, f in enumerate(feats):
                cf_rows.append(dict(molecule=mol, **{"T/K": 300.0},
                                    delta_pct=d, feature=f,
                                    cf_effect=float(len(feats) - i)))
        for i, f in enumerate(feats):
            gr_rows.append(dict(molecule=mol, **{"T/K": 300.0}, feature=f,
                                grad_taylor=float(len(feats) - i)))
    import pandas as pd

    out = rank_cf_vs_grad(pd.DataFrame(cf_rows), pd.DataFrame(gr_rows),
                          tuple(feats), logger=lambda *_: None)
    assert len(out) == 4
    assert np.allclose(out["rho_rank"].to_numpy(float), 1.0)
    assert (out["n_same"] == out["n"]).all()


def test_valid_intervention_targets_are_features() -> None:
    """`CAUSAL_CF_VALID_TARGETS` 里的特征必须在 23 维特征表里，否则排名会空。"""
    from triatomic_thermo import config as C

    for feats in C.CAUSAL_CF_VALID_TARGETS.values():
        for f in feats:
            assert f in C.FEATURE_COLUMNS, f
    # 离散列不能被声明为合法连续干预
    for feats in C.CAUSAL_CF_VALID_TARGETS.values():
        assert not (set(feats) & set(C.CAUSAL_CF_DISCRETE))


def test_fmt_helpers_survive_nan() -> None:
    from triatomic_thermo.causal_robustness import _f, _fmt_p

    assert _f(float("nan")) == "—"
    assert _fmt_p(float("inf")) == "—"
    assert _fmt_p(None) == "—"
    assert _f(1.23456, 2) == "1.23"


if __name__ == "__main__":
    raise SystemExit(main())
