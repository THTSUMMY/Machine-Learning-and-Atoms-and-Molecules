"""噪声地板：随机重划分下的 Δβ 分布（解释阈值 0.25 的实测依据）。

为什么需要它：``Δβ`` 是"两段斜率之差 / 训练段斜率"，即使两段**同分布**，
抽样噪声也会让 Δβ 不为 0；弱关系（|β| 很小）的相对漂移天然更大。
本脚本对每个 ``(target, feature)`` 做 ``--reps`` 次**随机重划分**
（保持真实 train/test 的行数，按分子或温度单元整块打乱），
得到"没有任何系统性差异时"的 Δβ 分布，取 90% 分位作为噪声地板。

用法::

    python tools/causal_noise_floor.py                 # 两协议 × 4 组
    python tools/causal_noise_floor.py --reps 500

输出 ``outputs_split3/causal/noise_floor.csv``。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import causal_invariance as CI          # noqa: E402
from triatomic_thermo import config as C                     # noqa: E402

# (target, feature) —— 覆盖"不变驱动候选"与"稳定代理候选"两类
PAIRS: tuple[tuple[str, str], ...] = (
    ("H-H(Tr)", "T/K"),
    ("fH", "EleX"),
    ("fG", "EleX"),
    ("logKf", "EleX"),
    ("Cp", "Ves/cm^-1"),
)


def _unit_codes(df: pd.DataFrame, protocol: str) -> np.ndarray:
    """重采样的整块单元：整分子协议按分子，温区协议按温度值。"""
    key = "molecule" if protocol.startswith("molecule") else "T/K"
    return pd.factorize(df[key], sort=True)[0]


def run_protocol(protocol: str, reps: int, seed: int, logger=print) -> pd.DataFrame:
    df, X, cols = CI.load_frame()
    tr, va, te = CI.load_split_indices(protocol, df)
    pool = np.concatenate([tr, te])            # 只用真实 train∪test 的行
    n_tr, n_te = int(tr.size), int(te.size)

    codes_pool = _unit_codes(df.iloc[pool].reset_index(drop=True), protocol)
    n_unit = int(codes_pool.max()) + 1
    unit_rows = [np.where(codes_pool == k)[0] for k in range(n_unit)]

    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for target, feature in PAIRS:
        if target not in C.TARGETS or feature not in cols:
            logger(f"  [跳过] {target} ~ {feature}（不在目标/特征里）")
            continue
        y = pd.to_numeric(df[target], errors="coerce").to_numpy(float)[pool]
        xf = pd.to_numeric(X[feature], errors="coerce").to_numpy(float)[pool]

        real = None
        for _ in range(1):                     # 真实划分的 Δβ（与 summary 对齐）
            m_tr = np.isin(pool, tr)
            b_tr, _, _ = CI._ols(xf[m_tr], y[m_tr])
            b_te, _, _ = CI._ols(xf[~m_tr], y[~m_tr])
            den = max(abs(b_tr), C.CAUSAL_EPS)
            real = abs(b_te - b_tr) / den

        deltas = np.empty(reps, dtype=float)
        for r in range(reps):
            order = rng.permutation(n_unit)
            idx = np.concatenate([unit_rows[k] for k in order])
            p_tr, p_te = idx[:n_tr], idx[n_tr:n_tr + n_te]
            b1, _, _ = CI._ols(xf[p_tr], y[p_tr])
            b2, _, _ = CI._ols(xf[p_te], y[p_te])
            if not (np.isfinite(b1) and np.isfinite(b2)):
                deltas[r] = np.nan
                continue
            deltas[r] = abs(b2 - b1) / max(abs(b1), C.CAUSAL_EPS)

        q50, q90 = (float(np.nanpercentile(deltas, q)) for q in (50.0, 90.0))
        rows.append(dict(protocol=protocol, target=target, feature=feature,
                         delta_beta_real=float(real), noise_q50=q50,
                         noise_q90=q90, reps=reps, n_train=n_tr, n_test=n_te,
                         n_units=n_unit))
        logger(f"  {target:>10s} ~ {feature:<10s} 实测 Δβ={real:7.4f}  "
               f"重划分 90% 分位={q90:7.4f}  中位={q50:7.4f}")
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocols", nargs="+",
                    default=["molecule3", "temperature3"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=C.CAUSAL_SEED)
    ap.add_argument("--out", default=str(C.CAUSAL_DIR / "noise_floor.csv"))
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    print("=" * 78)
    print("噪声地板：随机重划分下 Δβ 的 90% 分位")
    print(f"  重划分次数 {args.reps} 次 / 协议，种子 {args.seed}")
    print("=" * 78)
    out = []
    for p in args.protocols:
        print(f"\n[{p}]")
        out.append(run_protocol(p, args.reps, args.seed))
    tbl = pd.concat(out, ignore_index=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6g")
    print(f"\n→ {path}")
    print(f"用时 {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
