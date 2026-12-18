#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统一 RRHO 基线口径下的「随机 8:2」与「整分子五折」复评（7 个目标）。

背景
----
论文主表的解析基线是 ``baselines.predict_rrho`` 的 ``rrho_anchor`` 变体
（Cp/S 取 cp_harmonic/s_harmonic，H 由 cp_harmonic 从 298 K 积分，
Phi = S - 1000H/T，生成量 = rrho + 298 K 锚/元素增量），但仓库既有的随机 8:2
与整分子五折指标**没有接入**这套基线，因此不能与主表并列。本脚本在同一划分、
同一测试段上重跑模型与基线，并复用 ``outputs_split3/metrics`` 里已有的
分子三段 / 温区三段结果，拼出四口径对照。

用法
----
    python tools/unified_split_compare.py --out "<...>\\_revision"
    python tools/unified_split_compare.py --check-only     # 只做基线等价性检查

约束
----
* 单次运行、无网格搜索：config 默认超参（RF 400 树），随机口径从训练段再切 15%
  作验证段选模，整分子五折取 RF 一族。
* 所有随机源统一 ``--seed``（默认 0）。
* 基线只在训练段拟合：fG 的 298 K 锚若取自测试分子会泄漏标签，故仅当该分子的
  298 K 行落在训练段时才用其自身值，否则退回元素锚（与 predict_rrho 在
  molecule3 / temperature3 上的行为逐位一致，脚本启动时自动校验）。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from triatomic_thermo import config as C  # noqa: E402
from triatomic_thermo.baselines import (  # noqa: E402
    R_GAS,
    T_REF,
    _fit_element_anchor,
    _fit_element_increments,
    _gibbs_from_h,
    _ref_value,
    add_rrho_terms,
    element_matrix,
    predict_rrho,
)
from triatomic_thermo.data_splitter import group_kfold, random_holdout  # noqa: E402
from triatomic_thermo.feature_builder import build_matrix, train_fill  # noqa: E402
from triatomic_thermo.model_zoo import make  # noqa: E402
from triatomic_thermo.statistical_thermo import build_physics_features  # noqa: E402

DEFAULT_OUT = Path(r"E:\重要备份\A石晋豪\研究生\科研论文产出\Paper\20261212\_revision")

TARGETS = list(C.TARGETS)
TARGET_VARIANT = {
    "Cp": "rrho_anchor",
    "S": "rrho_anchor",
    "-[G-H(Tr)]/T": "rrho_anchor",
    "H-H(Tr)": "rrho_anchor",
    "fH": "rrho_anchor_elem",
    "fG": "rrho_anchor_elem",
    "logKf": "rrho_anchor_elem",
}
TARGET_TEX = {
    "Cp": r"$C_p$",
    "S": r"$S^{\circ}$",
    "-[G-H(Tr)]/T": r"$\Phi$",
    "H-H(Tr)": r"$\Delta H$",
    "fH": r"$\Delta_f H$",
    "fG": r"$\Delta_f G$",
    "logKf": r"$\lg K_f$",
}
SHORT = {
    "random_forest": "RF",
    "gradient_boosting": "GBR",
    "xgboost": "XGB",
    "neural_network": "NN",
    "gaussian_process": "GPR",
}
PROTO_LABEL = {
    "random8:2": "随机 8:2",
    "group5fold": "整分子五折",
    "molecule3": "整分子三段",
    "temperature3": "温区三段",
}
RANDOM_MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
GROUP_MODEL = "random_forest"
METRIC_COLS = ["protocol", "target", "model", "baseline_variant", "r2", "rmse",
               "n_test", "baseline_r2", "baseline_rmse"]

LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(str(msg))


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(r2_score(y, p))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# --------------------------------------------------------------------------- #
# 1. 数据
# --------------------------------------------------------------------------- #
def load_frame() -> pd.DataFrame:
    df = pd.read_csv(C.CLEAN_CSV)
    df = df.reset_index(drop=True)
    df = build_physics_features(df)          # 与 baselines.run_protocol 一致
    df = df.reset_index(drop=True)
    need = TARGETS + ["molecule", "T/K", "cp_harmonic", "s_harmonic",
                      "Atom1", "Atom2", "Atom3"] + list(C.FEATURE_COLUMNS)
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"[FATAL] 数据缺少列: {miss}")
    log(f"[data] {C.CLEAN_CSV.name}: {len(df)} 行 × {df['molecule'].nunique()} 分子 "
        f"× {df['T/K'].nunique()} 温度点")
    return df


# --------------------------------------------------------------------------- #
# 2. 统一 RRHO 基线（本地实现 + 等价性检查）
# --------------------------------------------------------------------------- #
def rrho_local(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> dict:
    """按 predict_rrho 的 rrho_anchor / rrho_anchor_elem 规则给出 7 个目标。

    与 predict_rrho 的唯一差别是 fG 的 298 K 锚：只有该分子的 298 K 行确实落在
    训练段时才用其自身 fG，否则退回元素锚 —— 对 random/group 划分而言这是防泄漏，
    对 molecule3/temperature3 则与原实现完全一致（脚本会逐位校验）。
    """
    d = add_rrho_terms(df)
    z = element_matrix(d)
    zt = z.to_numpy(float)
    fh298 = _ref_value(d, "fH").to_numpy(float)
    fg298 = _ref_value(d, "fG").to_numpy(float)
    anchor_h = zt @ _fit_element_anchor(d, train_idx, z, "fH")
    anchor_g = zt @ _fit_element_anchor(d, train_idx, z, "fG")
    inc = _fit_element_increments(d, train_idx, z)

    T = d["T/K"].to_numpy(float)
    cp = d["cp_harmonic"].to_numpy(float)
    s = d["s_harmonic"].to_numpy(float)
    h = d["H_rrho"].to_numpy(float)

    in_train = np.zeros(len(d), dtype=bool)
    in_train[train_idx] = True
    train_t = set(np.round(T[train_idx], 6))
    test_t = set(np.round(T[test_idx], 6))
    groups = {mol: np.asarray(ix, dtype=int) for mol, ix in d.groupby("molecule").groups.items()}

    out: dict[str, pd.DataFrame] = {}
    for variant, use_elem in (("rrho_anchor", False), ("rrho_anchor_elem", True)):
        corr = np.zeros(len(d), dtype=float)
        if use_elem:
            for tv, e in inc.items():
                m = np.isclose(T, tv, rtol=0.0, atol=1e-6)
                corr[m] = zt[m] @ e
            if not test_t.issubset(train_t):      # 与 predict_rrho 一致：回退到锚
                corr[:] = 0.0
        fh = anchor_h + h - corr
        fg = np.full(len(d), np.nan, dtype=float)
        logk = np.full(len(d), np.nan, dtype=float)
        for mol, ix in groups.items():
            order = ix[np.argsort(T[ix], kind="stable")]
            ref = int(ix[int(np.argmin(np.abs(T[ix] - T_REF)))])
            g0 = fg298[ref] if in_train[ref] else anchor_g[int(order[0])]
            g = np.asarray(_gibbs_from_h(T[order], fh[order], g0), dtype=float)
            fg[order] = g
            logk[order] = -1000.0 * g / (R_GAS * T[order] * math.log(10.0))
        out[variant] = pd.DataFrame(
            {
                "Cp": cp,
                "S": s,
                "-[G-H(Tr)]/T": s - 1000.0 * h / T,
                "H-H(Tr)": h,
                "fH": fh,
                "fG": fg,
                "logKf": logk,
            },
            index=d.index,
        )
    return out


def check_equivalence(df: pd.DataFrame) -> None:
    """在 molecule3 / temperature3 的测试段上逐位比对 predict_rrho。"""
    for protocol in ("molecule3", "temperature3"):
        rr = predict_rrho(df, protocol)
        base = rr[rr["variant"] == "rrho_anchor"]
        tr = base.loc[base["split"] == "train", "row_id"].to_numpy(dtype=int)
        te = base.loc[base["split"] == "test", "row_id"].to_numpy(dtype=int)
        mine = rrho_local(df, tr, te)
        for variant, table in mine.items():
            sub = (rr[(rr["variant"] == variant) & (rr["split"] == "test")]
                   .set_index("row_id").sort_index())
            sub.index = sub.index.astype(int)
            for target in TARGETS:
                a = table.loc[sub.index, target].to_numpy(dtype=float)
                b = sub[target].to_numpy(dtype=float)
                m = np.isfinite(a) & np.isfinite(b)
                dmax = float(np.max(np.abs(a[m] - b[m]))) if m.any() else float("nan")
                if not (dmax < 1e-8):
                    raise SystemExit(
                        f"[FATAL] 基线复现失败: {protocol}/{variant}/{target} "
                        f"max|diff|={dmax:.3e}")
        log(f"[check] {protocol}: rrho_anchor & rrho_anchor_elem 与 predict_rrho "
            f"测试段逐位一致 (n_test={len(te)})")
    log("[check] 基线实现校验通过，可安全用于 random/group 划分")


# --------------------------------------------------------------------------- #
# 3. 随机 8:2
# --------------------------------------------------------------------------- #
def run_random(df: pd.DataFrame, seed: int, models: list[str]) -> tuple[pd.DataFrame, dict, dict]:
    n = len(df)
    tr_full, te = random_holdout(n, C.TEST_SIZE, seed)
    tr, va = train_test_split(tr_full, test_size=0.15, random_state=seed)
    tr = np.sort(np.asarray(tr, dtype=int))
    va = np.sort(np.asarray(va, dtype=int))
    te = np.sort(np.asarray(te, dtype=int))
    log(f"[random] 训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)} (seed={seed})")

    base = rrho_local(df, tr, te)
    fill = train_fill(df, tr, columns=None)
    X, cols = build_matrix(df, fill=fill)
    y = {t: df[t].to_numpy(dtype=float) for t in TARGETS}
    log(f"[random] 特征 {len(cols)} 列，训练段补值")

    rows: list[dict] = []
    for target in TARGETS:
        variant = TARGET_VARIANT[target]
        b = base[variant][target].to_numpy(dtype=float)
        b_r2, b_rmse = r2(y[target][te], b[te]), rmse(y[target][te], b[te])
        for name in models:
            t0 = time.time()
            est = make(name, n_features=len(cols), seed=seed)
            est.fit(X.iloc[tr], y[target][tr])
            pv = est.predict(X.iloc[va])
            pt = est.predict(X.iloc[te])
            rows.append(dict(
                protocol="random8:2", target=target, model=name,
                baseline_variant=variant,
                r2=r2(y[target][te], pt), rmse=rmse(y[target][te], pt),
                n_test=len(te),
                baseline_r2=b_r2, baseline_rmse=b_rmse,
                val_r2=r2(y[target][va], pv), val_rmse=rmse(y[target][va], pv),
                selected=False, n_train=len(tr), n_val=len(va),
                baseline_fit="train_rows",
            ))
            log(f"[random] {target:>14s} {name:<17s} R2={rows[-1]['r2']:.4f} "
                f"val={rows[-1]['val_r2']:.4f} ({time.time()-t0:.1f}s)")
    out = pd.DataFrame(rows)
    pick = out.sort_values("val_rmse").groupby("target", sort=False).head(1).index
    out.loc[pick, "selected"] = True
    vals = []
    for t in TARGETS:
        best = out[(out.target == t) & out.selected].iloc[0]
        vals.append(f"{t}:{SHORT[best.model]}={best.r2:.3f}")
    log("[random] 验证段选模 → " + ", ".join(vals))
    return out, {"train": len(tr), "val": len(va), "test": len(te)}, {"tr": tr, "te": te,
                                                                    "base": base}


def fg_diag_values(df: pd.DataFrame, ctx: dict) -> dict:
    """随机口径下 fG 基线为何会被拉负：元素锚误差在高温端放大。"""
    tr, base = ctx["tr"], ctx["base"]
    d = add_rrho_terms(df)
    z = element_matrix(d)
    ag = z.to_numpy(float) @ _fit_element_anchor(d, tr, z, "fG")
    fg298 = _ref_value(d, "fG").to_numpy(float)
    T = d["T/K"].to_numpy(float)
    in_tr = np.zeros(len(d), dtype=bool)
    in_tr[tr] = True
    recs = []
    for mol, g in d.groupby("molecule"):
        idx = np.asarray(g.index, dtype=int)
        ref = int(idx[int(np.argmin(np.abs(T[idx] - T_REF)))])
        if not in_tr[ref]:
            recs.append((str(mol), float(ag[ref] - fg298[ref])))
    err = np.array([e for _, e in recs], dtype=float)
    worst = max(recs, key=lambda kv: abs(kv[1]))
    pred = base["rrho_anchor_elem"]["fG"].to_numpy(dtype=float)
    y = df["fG"].to_numpy(dtype=float)
    m = np.isfinite(pred) & np.isfinite(y)
    per_t = (pd.DataFrame({"T": T[m], "err": pred[m] - y[m]})
             .groupby("T")["err"].agg(lambda s: float(np.sqrt(np.mean(np.square(s))))))
    return {
        "n_mol": len(recs),
        "rmse298": float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan"),
        "worst_mol": worst[0],
        "worst_err": abs(worst[1]),
        "per_t": per_t,
        "overall": float(np.sqrt(np.mean((pred[m] - y[m]) ** 2))),
    }


# --------------------------------------------------------------------------- #
# 4. 整分子五折
# --------------------------------------------------------------------------- #
def run_group(df: pd.DataFrame, seed: int, model: str) -> tuple[pd.DataFrame, dict]:
    mol = df["molecule"].to_numpy()
    folds = list(group_kfold(mol, C.N_FOLDS_GROUP, C.GROUP_SHUFFLE, seed))
    n = len(df)
    y = {t: df[t].to_numpy(dtype=float) for t in TARGETS}
    oof = {t: np.full(n, np.nan) for t in TARGETS}
    boof = {t: np.full(n, np.nan) for t in TARGETS}
    fold_r2 = {t: [] for t in TARGETS}
    bfold_r2 = {t: [] for t in TARGETS}
    n_train = []
    log(f"[group] {len(folds)} 折 (seed={seed})，每折分子数 "
        f"{[int(np.unique(mol[tei]).size) for _, tei in folds]}")
    for k, (tri, tei) in enumerate(folds, 1):
        tri = np.asarray(tri, dtype=int)
        tei = np.asarray(tei, dtype=int)
        n_train.append(len(tri))
        base = rrho_local(df, tri, tei)
        X, cols = build_matrix(df, fill=train_fill(df, tri, columns=None))
        for target in TARGETS:
            variant = TARGET_VARIANT[target]
            b = base[variant][target].to_numpy(dtype=float)
            boof[target][tei] = b[tei]
            bfold_r2[target].append(r2(y[target][tei], b[tei]))
            est = make(model, n_features=len(cols), seed=seed)
            est.fit(X.iloc[tri], y[target][tri])
            oof[target][tei] = est.predict(X.iloc[tei])
            fold_r2[target].append(r2(y[target][tei], oof[target][tei]))
        log(f"[group] fold {k}/{len(folds)} 完成 (train={len(tri)}, test={len(tei)})")

    rows = []
    for target in TARGETS:
        m = np.isfinite(oof[target])
        r2p, rmsep = r2(y[target][m], oof[target][m]), rmse(y[target][m], oof[target][m])
        b_r2, b_rmse = r2(y[target][m], boof[target][m]), rmse(y[target][m], boof[target][m])
        rows.append(dict(
            protocol="group5fold", target=target, model=model,
            baseline_variant=TARGET_VARIANT[target],
            r2=r2p, rmse=rmsep, n_test=int(m.sum()),
            baseline_r2=b_r2, baseline_rmse=b_rmse,
            val_r2=float("nan"), val_rmse=float("nan"),
            selected=True, n_train=int(np.median(n_train)), n_val=0,
            baseline_fit="fold_train_rows",
        ))
        log(f"[group] {target:>14s} RF R2={r2p:.4f} (fold sd={np.std(fold_r2[target]):.4f}) "
            f"baseline R2={b_r2:.4f}")
    return pd.DataFrame(rows), {"folds": len(folds), "test": int(sum(len(t) for _, t in folds))}


# --------------------------------------------------------------------------- #
# 5. 既有分子三段 / 温区三段
# --------------------------------------------------------------------------- #
def read_existing() -> dict:
    mdir = C.METRIC_DIR_3
    bench = pd.read_csv(mdir / "benchmark_summary.csv")
    ml = {}
    for proto in ("molecule3", "temperature3"):
        ml[proto] = pd.read_csv(mdir / f"ml_vs_baseline_{proto}.csv")
    per_model = {
        "molecule3": pd.read_csv(mdir / "metrics_molecule3.csv"),
        "temperature3": pd.read_csv(mdir / "metrics_temperature3.csv"),
    }
    best = {}
    for proto in ("molecule3", "temperature3"):
        sub = bench[bench["protocol"] == proto].copy()
        sub = sub.sort_values(["target", "val_r2"], ascending=[True, False])
        sub = sub.drop_duplicates("target", keep="first").set_index("target")
        best[proto] = sub
    return {"bench": bench, "ml": ml, "per_model": per_model, "best": best}


# --------------------------------------------------------------------------- #
# 6. 三口径对照表
# --------------------------------------------------------------------------- #
def four_way_table(rand: pd.DataFrame, grp: pd.DataFrame, ex: dict) -> dict:
    four: dict[str, dict[str, tuple[float, str]]] = {p: {} for p in PROTO_LABEL}
    for t in TARGETS:
        row = rand[(rand.target == t) & rand.selected].iloc[0]
        four["random8:2"][t] = (float(row.r2), str(row.model))
        row = grp[grp.target == t].iloc[0]
        four["group5fold"][t] = (float(row.r2), str(row.model))
        for proto in ("molecule3", "temperature3"):
            r = ex["best"][proto].loc[t]
            four[proto][t] = (float(r.r2), str(r.model))
    return four


def four_way_baseline(rand: pd.DataFrame, grp: pd.DataFrame, ex: dict) -> dict:
    out: dict[str, dict[str, float]] = {p: {} for p in PROTO_LABEL}
    for t in TARGETS:
        out["random8:2"][t] = float(rand[(rand.target == t) & rand.selected].iloc[0].baseline_r2)
        out["group5fold"][t] = float(grp[grp.target == t].iloc[0].baseline_r2)
        for proto in ("molecule3", "temperature3"):
            sub = ex["ml"][proto]
            row = sub[sub["target"] == t].iloc[0]
            out[proto][t] = float(row["baseline_r2"])
    return out


def write_four_way_csv(path: Path, rand: pd.DataFrame, grp: pd.DataFrame, ex: dict) -> None:
    """四口径逐格数值（图与表的底稿），保证段落里每个数都能在这里查到。"""
    rows = []
    for t in TARGETS:
        row = rand[(rand.target == t) & rand.selected].iloc[0]
        rows.append(dict(protocol="random8:2", target=t, model=row.model,
                         r2=float(row.r2), rmse=float(row.rmse), n_test=int(row.n_test),
                         baseline_variant=TARGET_VARIANT[t],
                         baseline_r2=float(row.baseline_r2),
                         baseline_rmse=float(row.baseline_rmse),
                         source="unified_split_metrics.csv[selected]"))
        row = grp[grp.target == t].iloc[0]
        rows.append(dict(protocol="group5fold", target=t, model=row.model,
                         r2=float(row.r2), rmse=float(row.rmse), n_test=int(row.n_test),
                         baseline_variant=TARGET_VARIANT[t],
                         baseline_r2=float(row.baseline_r2),
                         baseline_rmse=float(row.baseline_rmse),
                         source="unified_split_metrics.csv[random_forest]"))
        for proto, fallback in (("molecule3", 1530), ("temperature3", 1749)):
            b = ex["best"][proto].loc[t]
            ml = ex["ml"][proto]
            mrow = ml[ml["target"] == t].iloc[0]
            rows.append(dict(
                protocol=proto, target=t, model=str(b["model"]),
                r2=float(b["r2"]), rmse=float(b["rmse"]),
                n_test=int(b.get("n", fallback)),
                baseline_variant=TARGET_VARIANT[t],
                baseline_r2=float(mrow["baseline_r2"]),
                baseline_rmse=float(mrow.get("baseline_rmse", float("nan"))),
                source=f"benchmark_summary.csv + ml_vs_baseline_{proto}.csv"))
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def write_rank_csv(path: Path, rand: pd.DataFrame, ex: dict) -> None:
    """四族名次底稿：random8:2 / molecule3 / temperature3 的逐目标 R² 与名次。"""
    frames = []
    r = rand[["target", "model", "r2"]].copy()
    r["protocol"] = "random8:2"
    frames.append(r)
    for proto in ("molecule3", "temperature3"):
        d = ex["per_model"][proto][["target", "model", "r2"]].copy()
        d["protocol"] = proto
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)[["protocol", "target", "model", "r2"]]
    out = out[out["model"].isin(RANDOM_MODELS)]
    out["rank"] = (out.groupby(["protocol", "target"])["r2"]
                   .rank(ascending=False, method="min").astype(int))
    out.to_csv(path, index=False, encoding="utf-8")


# --------------------------------------------------------------------------- #
# 7. Markdown 汇总
# --------------------------------------------------------------------------- #
def md_table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join(["---"] * len(headers)) + "|"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([line, sep] + body)


def write_summary(path: Path, four: dict, fourb: dict, rand: pd.DataFrame, grp: pd.DataFrame,
                  ex: dict, splits: dict, seed: int, fg_diag: dict | None = None) -> dict:
    ns = {
        "random8:2": splits["random"]["test"],
        "group5fold": splits["group"]["test"],
    }
    for proto, fallback in (("molecule3", 1530), ("temperature3", 1749)):
        try:
            ns[proto] = int(ex["best"][proto]["n"].iloc[0])
        except Exception:
            ns[proto] = fallback
    heads = ["目标"] + [f"{PROTO_LABEL[p]} (n={ns[p]})" for p in PROTO_LABEL]
    rows1, rows2 = [], []
    for t in TARGETS:
        rows1.append([TARGET_TEX_LABEL(t)] +
                     [f"{four[p][t][0]:.3f} ({SHORT.get(four[p][t][1], four[p][t][1])})"
                      for p in PROTO_LABEL])
        rows2.append([TARGET_TEX_LABEL(t), TARGET_VARIANT[t]] +
                     [f"{fourb[p][t]:.3f}" for p in PROTO_LABEL])

    # 名次（随机 vs 分子三段，同为四族）
    def rank_frame(theory: pd.DataFrame) -> pd.DataFrame:
        piv = theory.pivot(index="target", columns="model", values="r2").loc[TARGETS, RANDOM_MODELS]
        return piv.rank(axis=1, ascending=False, method="min")

    rnd_r = rank_frame(rand)
    m3_r = rank_frame(ex["per_model"]["molecule3"])
    rows3 = []
    for t in TARGETS:
        for proto, rk in (("random8:2", rnd_r), ("molecule3", m3_r)):
            rows3.append([TARGET_TEX_LABEL(t), PROTO_LABEL[proto]] +
                         [f"{int(rk.loc[t, m])}" for m in RANDOM_MODELS])
    mean1 = rnd_r.mean(axis=0)
    mean2 = m3_r.mean(axis=0)
    rows4 = [[f"{SHORT[m]} ({m})", f"{mean1[m]:.2f}", f"{mean2[m]:.2f}",
              f"{mean2[m] - mean1[m]:+.2f}"]
             for m in RANDOM_MODELS]
    from scipy.stats import spearmanr
    rho = float(spearmanr(rnd_r.to_numpy().ravel(), m3_r.to_numpy().ravel()).statistic)
    top1_flip = int((rnd_r.idxmin(axis=1) != m3_r.idxmin(axis=1)).sum())
    rf_rank = f"{mean1['random_forest']:.2f} → {mean2['random_forest']:.2f}"

    temp3 = ex["per_model"]["temperature3"]
    rows5 = []
    for t in TARGETS:
        sub = temp3[temp3["target"] == t].set_index("model")
        rows5.append([TARGET_TEX_LABEL(t)] + [f"{sub.loc[m, 'r2']:.3f}" for m in RANDOM_MODELS])

    worst = temp3[(temp3["target"] == "H-H(Tr)")].set_index("model")["r2"]
    txt = []
    txt.append("# 统一基线口径下的四口径对照（随机 8:2 / 整分子五折 / 分子三段 / 温区三段）")
    txt.append("")
    txt.append(f"生成脚本：`tools/unified_split_compare.py`（seed={seed}，单次运行，无网格搜索）。")
    txt.append("主表解析基线统一为 `rrho_anchor`，生成量（ΔfH/ΔfG/lgKf）用 `rrho_anchor_elem`。")
    txt.append("")
    txt.append("## 1 测试集 R²（每格为按验证段 RMSE 选出的模型；五折为 RF）")
    txt.append("")
    txt.append(md_table(heads, rows1))
    txt.append("")
    txt.append("## 2 同一划分、同一测试段上的统一 RRHO 基线 R²")
    txt.append("")
    txt.append(md_table(["目标", "基线变体"] + [PROTO_LABEL[p] for p in PROTO_LABEL], rows2))
    txt.append("")
    if fg_diag:
        txt.append(f"注：随机口径下 fG 的基线 R² 为负，是因为 159 个分子中有 {fg_diag['n_mol']} 个的 "
                   f"298 K 行落入测试段，其 fG 曲线只能从元素锚起积；这 {fg_diag['n_mol']} 个分子的"
                   f"元素锚 fG298 均方根误差为 {fg_diag['rmse298']:.1f} kJ/mol"
                   f"（最差 {fg_diag['worst_mol']} 为 {fg_diag['worst_err']:.1f} kJ/mol），"
                   f"而 G(T) 由 G(298)/298 沿 T 积分外推，锚误差按 T/298 放大："
                   + "、".join(f"{int(t)} K {fg_diag['per_t'].loc[t]:.0f} kJ/mol"
                              for t in (100.0, 298.0, 1000.0, 3000.0, 6000.0))
                   + f"，整体 fG 均方根误差 {fg_diag['overall']:.0f} kJ/mol。"
                   "这是 `rrho_anchor_elem` 在“298 K 标签不可见”时的固有行为，不是实现错误"
                   "（本实现已在 molecule3/temperature3 上与 `predict_rrho` 逐位对齐）。")
        txt.append("")
    txt.append("## 3 单目标模型名次（1=最好，四族齐全的两个口径）")
    txt.append("")
    txt.append(md_table(["目标", "口径", "RF", "GBR", "XGB", "NN"], rows3))
    txt.append("")
    txt.append("## 4 平均名次：随机口径 → 分子外推口径")
    txt.append("")
    txt.append(md_table(["模型", "随机 8:2 平均名次", "整分子三段平均名次", "变化"],
                        rows4))
    txt.append("")
    txt.append(f"* 4 个族的 28 个 (目标, 模型) R² 的 Spearman ρ = **{rho:.3f}**；"
               f"单目标冠军发生更换的目标数 = **{top1_flip}/7**；RF 的平均名次 {rf_rank}。")
    txt.append(f"* 五折只跑了 RF，故不参与名次翻转统计；其 Cp 的 R² 与分子三段相差 "
               f"{abs(four['group5fold']['Cp'][0] - four['molecule3']['Cp'][0]):.3f}。")
    txt.append("")
    txt.append("## 5 温区三段的失效格（四族 R²，引自 `metrics_temperature3.csv`，n=1749）")
    txt.append("")
    txt.append(md_table(["目标", "RF", "GBR", "XGB", "NN"], rows5))
    txt.append("")
    txt.append(f"正文引用的“ΔH 随机森林 R² = {worst['random_forest']:.3f}”即本表 ΔH 行 RF 列；"
               f"同格 NN = {worst['neural_network']:.3f}。")
    txt.append("")
    txt.append("## 6 口径统一改了什么（与旧版随机/五折表的差异）")
    txt.append("")
    txt.append("1. 旧版随机 8:2 与整分子五折只把 `cp_harmonic`/`s_harmonic` 单列当参照算 skill，"
               "**没有**给 7 个目标配同一套解析预测；新版在同划分、同测试段上用 `predict_rrho` "
               "的 `rrho_anchor`（生成量 `rrho_anchor_elem`）给出 7 个目标的 R²/RMSE。")
    txt.append("2. `rrho_anchor` 的 298 K 锚只在训练段拟合（`_fit_element_anchor` 用 train 行的 "
               "fH298/fG298），随机口径下若某分子的 298 K 行落入测试段，该分子 fG 的锚退回元素锚，"
               "避免用测试标签当积分起点。")
    txt.append("3. 主表的分子三段/温区三段也走同一函数，因此四列数值现在可直接并列；"
               "旧随机/五折表（`outputs/metrics/metrics_random_split.csv`、`metrics_group_kfold.csv`）"
               "的数字不可与新表逐格比较。")
    txt.append("")
    txt.append("## 7 数值来源")
    txt.append("")
    txt.append(md_table(["数值", "文件", "筛选/列"], [
        ["random8:2、group5fold 全部模型与基线", "`_revision/unified_split_metrics.csv`",
         "`protocol`=random8:2/group5fold；`selected`=True 为选模结果"],
        ["四口径表/图的逐格数值", "`_revision/unified_split_four_way.csv`",
         "`protocol`+`target`，一协议一目标一行"],
        ["molecule3 / temperature3 模型 R²", "`outputs_split3/metrics/benchmark_summary.csv`",
         "`protocol`+`target`，验证段最优行"],
        ["molecule3 / temperature3 基线 R²", "`outputs_split3/metrics/ml_vs_baseline_*.csv`",
         "`target` 行，`baseline_r2`"],
        ["四族名次（随机）", "`_revision/unified_split_metrics.csv`", "`r2` 升序排名"],
        ["四族名次（分子三段）", "`outputs_split3/metrics/metrics_molecule3.csv`", "`r2`"],
        ["温区三段四族 R²", "`outputs_split3/metrics/metrics_temperature3.csv`", "`r2`"],
        ["四口径四族名次与温区三段逐格 R²（含 ΔH −1.843）",
         "`_revision/unified_split_rank_flip.csv`", "`protocol`+`target`+`model`，`rank` 为 1=最优"],
        ["随机测试段 fG 元素锚误差（43 分子）", "`_revision/unified_split_fg_diag.csv`",
         "`molecule`+`err_298K`；`per_temp_rmse` 列"],
    ]))
    txt.append("")
    txt.append("## 8 划分与运行信息")
    txt.append("")
    txt.append(f"* 随机 8:2：128 位行随机划分（`random_holdout(n, 0.20, seed={seed})`），"
               f"训练 {splits['random']['train']} / 验证 {splits['random']['val']} / "
               f"测试 {splits['random']['test']}；验证段由训练段再切 15% 得到。")
    txt.append(f"* 整分子五折：`group_kfold(mol, 5, shuffle=True, seed={seed})`，"
               f"折外预测汇总，n={splits['group']['test']}（每折训练约 "
               f"{int(grp.n_train.iloc[0])} 行，~127 个分子）。")
    txt.append("* 模型：config 默认超参（RF 400 树），无网格搜索；随机口径 7 目标 × 4 族 = 28 次拟合，"
               "五折 7 目标 × 5 折 = 35 次 RF 拟合。")
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")
    return {"rho": rho, "top1_flip": top1_flip, "mean1": mean1, "mean2": mean2,
            "rf_rank": rf_rank, "worst": worst}


def TARGET_TEX_LABEL(t: str) -> str:
    return TARGET_TEX[t]


def para_stats(text: str) -> tuple[int, int, int]:
    """(汉字数, 汉字+中文标点, Word 式字数)。"""
    import re
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    punct = len(re.findall(r"[，。；：（）、！？—]", text))
    rest = re.sub(r"[，。；：（）、！？—]", " ", re.sub(r"[\u4e00-\u9fff]", " ", text))
    words = len([w for w in rest.split() if w])
    return cjk, cjk + punct, cjk + punct + words


# --------------------------------------------------------------------------- #
# 8. 图
# --------------------------------------------------------------------------- #
def make_figure(path_png: Path, four: dict, rnd_r: pd.DataFrame, m3_r: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue, blue_d = "#BBD3E8", "#8FB8D8"
    green, green_d = "#C3DFD0", "#96C6AC"
    peach, peach_d = "#F5D5C0", "#E9B795"
    lilac, lilac_d = "#D9CFE8", "#B6A6D4"
    red_d = "#C46A6A"
    text, sub, line = "#2E3A45", "#5B6B78", "#8794A0"
    proto_color = {"random8:2": blue_d, "group5fold": green_d,
                   "molecule3": peach_d, "temperature3": lilac_d}
    model_color = {"random_forest": blue_d, "gradient_boosting": green_d,
                   "xgboost": red_d, "neural_network": lilac_d}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": "#B9C3CB",
        "axes.linewidth": 0.7,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.82], hspace=0.58,
                          left=0.085, right=0.975, top=0.855, bottom=0.105)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- (a) 四口径 × 七目标 -------------------------------------------------
    protos = list(PROTO_LABEL)
    n_t = len(TARGETS)
    width = 0.19
    x = np.arange(n_t)
    for j, p in enumerate(protos):
        vals = [four[p][t][0] for t in TARGETS]
        pos = x - 1.5 * width + j * width
        bars = ax1.bar(pos, vals, width=width * 0.92, color=proto_color[p],
                       edgecolor="white", linewidth=0.6, zorder=3,
                       label=f"{PROTO_LABEL[p]}")
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                     rotation=90, ha="center", va="bottom", fontsize=8,
                     color=sub if v < 0.995 else text, zorder=4)
    ax1.set_ylim(0.0, 1.20)
    ax1.set_yticks(np.arange(0, 1.01, 0.2))
    ax1.set_ylabel("测试集 $R^2$")
    ax1.set_xticks(x)
    ax1.set_xticklabels([TARGET_TEX[t] for t in TARGETS], fontsize=8.5)
    ax1.grid(axis="y", color="#E8EBEE", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.tick_params(colors=sub, length=3, width=0.7)
    ax1.set_title("(a) 四个划分口径下的测试 $R^2$（每目标内四色对比）",
                  fontsize=9, color=text, loc="left", pad=6)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.53, 0.985), handlelength=1.2,
               columnspacing=1.6, handletextpad=0.5, fontsize=8)

    # ---- (b) 名次斜率图 ------------------------------------------------------
    rank_rand = rnd_r
    rank_m3 = m3_r
    xs = [0.0, 1.0]
    for t in TARGETS:
        for m in RANDOM_MODELS:
            ax2.plot(xs, [rank_rand.loc[t, m], rank_m3.loc[t, m]],
                     color=model_color[m], alpha=0.30, linewidth=0.8, zorder=2)
    for m in RANDOM_MODELS:
        ax2.plot(xs, [rank_rand[m].mean(), rank_m3[m].mean()], color=model_color[m],
                 linewidth=2.4, solid_capstyle="round", zorder=4)
    ax2.set_xlim(-0.62, 1.62)
    ax2.set_ylim(4.35, 0.75)
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(["第 1", "第 2", "第 3", "第 4"])
    ax2.set_ylabel("7 目标平均名次（1=最好）")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["随机 8:2", "整分子留出"], fontsize=8.5)
    for side in ("top", "right", "left"):
        ax2.spines[side].set_visible(False)
    ax2.tick_params(axis="y", colors=sub, length=0)
    ax2.tick_params(axis="x", colors=text, length=3, width=0.7)
    ax2.set_title("(b) 模型名次是否翻转（细线=单目标，粗线=平均）",
                  fontsize=9, color=text, loc="left", pad=8)

    def spread(ys):
        y = np.array(ys, dtype=float)
        order = np.argsort(y, kind="stable")
        s = y[order].copy()
        for i in range(1, len(s)):
            if s[i] - s[i - 1] < 0.34:
                s[i] = s[i - 1] + 0.34
        out = np.empty_like(y)
        out[order] = s
        return out

    ys_l = [rank_rand[m].mean() for m in RANDOM_MODELS]
    ys_r = [rank_m3[m].mean() for m in RANDOM_MODELS]
    for xpos, ha, ys_side in ((-0.05, "right", ys_l), (1.05, "left", ys_r)):
        vals = spread(ys_side)
        for yv, m in zip(vals, RANDOM_MODELS):
            if ha == "right":
                txt = f"{SHORT[m]} {rank_rand[m].mean():.2f}"
            else:
                txt = f"{SHORT[m]} {rank_m3[m].mean():.2f}"
            ax2.text(xpos, yv, txt, ha=ha,
                     va="center", fontsize=8, color=model_color[m],
                     fontweight="bold")

    fig.text(0.085, 0.005,
             "注：随机 8:2 与整分子五折为本脚本重跑；分子三段/温区三段取自 "
             "outputs_split3/metrics。基线统一为 rrho_anchor（生成量 rrho_anchor_elem）。",
             fontsize=7.2, color=line)

    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=300, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white",
                    metadata={"Creator": "unified_split_compare.py", "Producer": "matplotlib",
                              "CreationDate": None, "ModDate": None})
    except Exception:
        fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 9. 段落
# --------------------------------------------------------------------------- #
PARAGRAPH = (
    "统一基线口径后，随机 8:2（n=2026）的 Cp 测试 R² 为 0.998，整分子五折（n=10127）降至 0.876，"
    "整分子三段（n=1530）为 0.933；温区三段（n=1749）Cp 仍为 0.975，ΔH 随机森林的 R² 却为 −1.843。"
    "随机口径只度量分子内插值，跨分子外推的代价约 0.07–0.12，而跨温区外推会让树模型的焓增量整体失效。"
    "基线亦统一为 rrho_anchor：298 K 锚与元素增量只在训练段拟合，避免以测试标签作积分起点，"
    "故 Φ 与 ΔH 也接入同一解析预测；旧随机与五折表仅以 cp_harmonic、s_harmonic 单列作参照，"
    "没有生成量基线，与本文数值不可直接比较。"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    t_start = time.time()

    log("=" * 78)
    log("统一基线口径复评：random 8:2 + group 5-fold（7 目标）")
    log(f"仓库 {REPO}")
    log(f"输出 {out}")
    cjk, cjk_p, ws = para_stats(PARAGRAPH)
    log(f"段落字数：汉字 {cjk} / 汉字+标点 {cjk_p} / Word 式 {ws}（要求 150–220 字）")
    log("=" * 78)

    df = load_frame()
    check_equivalence(df)
    if args.check_only:
        log("[done] --check-only")
        return

    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rand, sp_rand, rand_ctx = run_random(df, args.seed, RANDOM_MODELS)
    grp, sp_grp = run_group(df, args.seed, GROUP_MODEL)
    splits = {"random": sp_rand, "group": sp_grp}

    metrics = pd.concat([rand, grp], ignore_index=True)
    metrics = metrics[METRIC_COLS + ["val_r2", "val_rmse", "selected", "n_train", "n_val",
                                     "baseline_fit"]]
    metrics.to_csv(out / "unified_split_metrics.csv", index=False, encoding="utf-8")
    log(f"[write] {out / 'unified_split_metrics.csv'} ({len(metrics)} 行)")

    ex = read_existing()
    four = four_way_table(rand, grp, ex)
    fourb = four_way_baseline(rand, grp, ex)
    fg_diag = fg_diag_values(df, rand_ctx)
    (pd.DataFrame([
        dict(item="molecules_with_298K_row_in_test", value=fg_diag["n_mol"]),
        dict(item="element_anchor_fG298_rmse_kJ", value=round(fg_diag["rmse298"], 2)),
        dict(item="worst_molecule", value=fg_diag["worst_mol"]),
        dict(item="worst_abs_err_kJ", value=round(fg_diag["worst_err"], 2)),
    ] + [dict(item=f"fG_rmse_at_{int(t)}K_kJ", value=round(float(fg_diag["per_t"].loc[t]), 2))
         for t in (100.0, 298.0, 1000.0, 3000.0, 6000.0)]
      + [dict(item="fG_rmse_overall_kJ", value=round(fg_diag["overall"], 2))])
    ).to_csv(out / "unified_split_fg_diag.csv", index=False, encoding="utf-8")
    log(f"[write] {out / 'unified_split_fg_diag.csv'} "
        f"({fg_diag['n_mol']} 个分子的 298 K 行在测试段)")
    info = write_summary(out / "unified_split_summary.md", four, fourb, rand, grp, ex,
                         splits, args.seed, fg_diag=fg_diag)
    log(f"[write] {out / 'unified_split_summary.md'}")
    write_four_way_csv(out / "unified_split_four_way.csv", rand, grp, ex)
    log(f"[write] {out / 'unified_split_four_way.csv'}")
    write_rank_csv(out / "unified_split_rank_flip.csv", rand, ex)
    log(f"[write] {out / 'unified_split_rank_flip.csv'} (四族名次底稿)")

    para = out / "split_paragraph.md"
    para.write_text(PARAGRAPH + "\n", encoding="utf-8")
    log(f"[write] {para} ({para_stats(PARAGRAPH)[0]} 汉字 / {para_stats(PARAGRAPH)[2]} Word 式字)")

    rnd_r = rand.pivot(index="target", columns="model", values="r2").loc[TARGETS, RANDOM_MODELS]
    m3 = ex["per_model"]["molecule3"].pivot(index="target", columns="model", values="r2")
    m3_r = m3.loc[TARGETS, RANDOM_MODELS]
    fig_png = out / "figures" / "fig_split_three_way.png"
    make_figure(fig_png, four, rnd_r.rank(axis=1, ascending=False, method="min"),
                m3_r.rank(axis=1, ascending=False, method="min"))
    log(f"[write] {fig_png} + .pdf")

    log("-" * 78)
    log(f"Spearman ρ = {info['rho']:.3f}；单目标冠军翻转 {info['top1_flip']}/7；"
        f"RF 平均名次 {info['rf_rank']}")
    log(f"总耗时 {(time.time() - t_start) / 60:.1f} min")
    (out / "unified_split_run.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
