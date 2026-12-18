# -*- coding: utf-8 -*-
"""核对"偏相关在 test 段是否反转/减半"的独立实现（与因果模块解耦，可交叉验证）。

    python tools/causal_preview_pcorr.py

只读 `CLEAN_CSV` 与两份划分 CSV，不写任何文件。这里的 ``pcorr`` 刻意不调用
`causal_invariance._partial_corr`：两条独立实现给出同一批数字，才能说明
`partial_corr.csv` 里的比值不是某个实现的自证。
控制集与模块一致，为 `{T/K, M}` 去掉特征自身。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import config as C                     # noqa: E402
from triatomic_thermo.feature_builder import build_matrix     # noqa: E402

PAIRS = [("EleX", "fH"), ("EleX", "fG"), ("EleX", "logKf"), ("EleX", "Cp"),
         ("T/K", "H-H(Tr)"), ("T/K", "S"), ("T/K", "Cp"), ("T/K", "logKf"),
         ("M", "fH"), ("Ele1", "fH")]


def pcorr(x: np.ndarray, y: np.ndarray, ctrl: list[np.ndarray]) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    for c in ctrl:
        ok &= np.isfinite(c)
    x, y = x[ok], y[ok]
    Cm = np.column_stack([np.ones(int(ok.sum()))] + [c[ok] for c in ctrl])
    bx, *_ = np.linalg.lstsq(Cm, x, rcond=None)
    by, *_ = np.linalg.lstsq(Cm, y, rcond=None)
    rx, ry = x - Cm @ bx, y - Cm @ by
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, _cols = build_matrix(df)

    s = pd.read_csv(C.METRIC_DIR_3 / "split_molecule3.csv", encoding="utf-8-sig")
    seg = df["molecule"].map(dict(zip(s["molecule"], s["split"])))
    t = pd.read_csv(C.METRIC_DIR_3 / "split_temperature3.csv", encoding="utf-8-sig")
    segt = df["T/K"].map(dict(zip(t["T/K"], t["split"])))
    SP = {"molecule3": (np.where(seg == "train")[0], np.where(seg == "test")[0]),
          "temperature3": (np.where(segt == "train")[0], np.where(segt == "test")[0])}

    for proto, (tr, te) in SP.items():
        print("=" * 72)
        print(proto)
        for f, tgt in PAIRS:
            xv = X[f].to_numpy(float)
            yv = df[tgt].to_numpy(float)
            ctrl = [X[c].to_numpy(float) for c in ("T/K", "M") if c != f]
            r0 = pcorr(xv[tr], yv[tr], [c[tr] for c in ctrl])
            r1 = pcorr(xv[te], yv[te], [c[te] for c in ctrl])
            ratio = abs(r1) / abs(r0) if r0 else float("nan")
            print(f"  {f:>6s} -> {tgt:>10s}  r_tr={r0:+.3f} r_te={r1:+.3f} "
                  f"ratio={ratio:+.3f} flip={np.sign(r0) != np.sign(r1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
