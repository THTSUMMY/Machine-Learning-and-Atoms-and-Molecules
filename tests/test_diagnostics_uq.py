"""误差分解 / conformal / OOD 的小单元测试（不训练模型）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import diagnostics as D  # noqa: E402
from triatomic_thermo import uq  # noqa: E402


def _df():
    return pd.DataFrame({
        "molecule": ["H2O", "H2O", "NaCl", "NaCl", "CO2", "CO2"],
        "Atom1": ["H", "H", "Na", "Na", "C", "C"],
        "Atom2": ["O", "O", "Cl", "Cl", "O", "O"],
        "Atom3": ["H", "H", "", "", "O", "O"],
        "M": [18.0, 18.0, 58.0, 58.0, 44.0, 44.0],
        "T/K": [300.0, 1000.0, 300.0, 1000.0, 300.0, 1000.0],
        "Cp": [33.0, 40.0, 50.0, 52.0, 37.0, 45.0],
    })


def test_molecule_meta_family():
    m = D.molecule_meta(_df()).set_index("molecule")
    assert m.loc["H2O", "family"] == "oxide"
    assert m.loc["NaCl", "family"] == "metal halide"
    assert set(m.loc["H2O", "elements"].split(";")) == {"H", "O"}


def test_t_bin_boundaries():
    s = pd.Series([299.0, 300.0, 500.0, 6000.0])
    b = D.t_bin(s).astype(str).tolist()
    assert b[0].startswith("100") and b[1].startswith("300")
    assert b[2].startswith("500")
    assert b[3].startswith("6000")


def test_decompose_predictions_has_nmol():
    rows, preds = [], []
    for mol, atoms, base in [("H2O", ("H", "O", "H"), 33.0),
                             ("NaCl", ("Na", "Cl", ""), 50.0)]:
        for k in range(20):
            t = 300.0 + 100.0 * k
            y = base + 0.01 * k
            rows.append({"molecule": mol, "Atom1": atoms[0],
                         "Atom2": atoms[1], "Atom3": atoms[2],
                         "M": 18.0 if mol == "H2O" else 58.0,
                         "T/K": t, "Cp": y})
            preds.append({"target": "Cp", "model": "m", "molecule": mol,
                          "T/K": t, "y_true": y, "y_pred": y + 1.0})
    df = pd.DataFrame(rows)
    tab = D.decompose_predictions(pd.DataFrame(preds), df)
    assert set(tab) == {"by_temperature", "by_family", "by_element",
                        "by_molecule"}
    assert "n_mol" in tab["by_family"].columns
    assert tab["by_family"]["n_mol"].max() == 1


def test_conformal_quantile_monotone():
    scores = np.arange(1.0, 101.0)
    q90 = uq._conformal_quantile(scores, 0.10)
    q95 = uq._conformal_quantile(scores, 0.05)
    assert q95 >= q90 >= 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [OK] {name}")
    print("ALL PASS")
