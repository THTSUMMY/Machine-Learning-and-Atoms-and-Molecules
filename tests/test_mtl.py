import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from triatomic_thermo import mtl

def test_fit_one_single_and_physics_smoke():
    rng = np.random.default_rng(0)
    n, p = 80, 7
    Xtr = rng.normal(size=(n, p)).astype(float)
    Xva = rng.normal(size=(20, p)).astype(float)
    ytr = rng.normal(size=(n, 1)).astype(float)
    yva = rng.normal(size=(20, 1)).astype(float)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    ym, ys = ytr.mean(0), ytr.std(0); ys[ys == 0] = 1
    m, v, ep = mtl._fit_one(Xtr, ytr, Xva, yva, 1, 0, False, 0.0, 0,
                            mu, sd, ym, ys, max_epochs=4, patience=2)
    pred = mtl._predict(m, Xva, mu, sd, ym, ys)
    assert pred.shape == (20, 1) and np.isfinite(pred).all()

    Ytr = rng.normal(size=(n, 7)).astype(float)
    Yva = rng.normal(size=(20, 7)).astype(float)
    ym7, ys7 = Ytr.mean(0), Ytr.std(0); ys7[ys7 == 0] = 1
    m2, v2, ep2 = mtl._fit_one(Xtr, Ytr, Xva, Yva, 7, 0, True, 0.001, 0,
                               mu, sd, ym7, ys7, max_epochs=4, patience=2)
    pred2 = mtl._predict(m2, Xva, mu, sd, ym7, ys7)
    assert pred2.shape == (20, 7) and np.isfinite(pred2).all()

if __name__ == "__main__":
    test_fit_one_single_and_physics_smoke()
    print("ALL PASS")
