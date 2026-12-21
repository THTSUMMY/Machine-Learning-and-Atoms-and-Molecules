# -*- coding: utf-8 -*-
"""物理基线：RRHO、RRHO + 训练分子首行元素锚、NASA-7 温度外推。

设计原则（与 m03379 的要求一致）：

* 主基线是 RRHO（谐振-刚性转子），逐分子直接算，不用任何标签；
* 生成量 ``fH/fG/logKf`` 用 ``RRHO + 训练分子首行元素锚`` 的公平版：
  - 元素锚按训练索引中每个分子的第一条记录拟合，参考增量使用 298 K；
  - 温度依赖用 RRHO 的焓增量；
  - fG 用 Gibbs–Helmholtz 从 298 锚积分，避免把 S 的绝对误差放大到高温；
* 另给一个 ``rrho_oracle``（测试分子自己的 298 锚）只作上限，不进主表；
* 温度协议加 NASA-7：每分子只用训练温区拟合，外推到 3000–5000/
  5000–6000 K。没有高温训练数据时这是外推，结果单独标注，不能当作
  与 RRHO 同等级的“可靠基线”。

所有函数只读 ``df``，不修改原表；训练/测试 split 由调用方传入或按项目
既有三段划分重新切分。测试标签不参与锚、元素增量、拟合或超参选择。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data_splitter import (molecule_holdout_three_way,
                            temperature_train_val_test)

R_GAS = 8.314462618  # J/mol/K
T_REF = 298.0        # 表内 H-H(Tr)=0 的行是 298 K（不是 298.15）


@dataclass
class BaselineResult:
    protocol: str
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    report: str
    figures: list[Path]


# --------------------------------------------------------------- RRHO terms
def _h_rel_one(sub: pd.DataFrame) -> pd.Series:
    """把 cp_harmonic 从 298 K 积分成 H(T)-H(298)，单位 kJ/mol。"""
    sub = sub.sort_values("T/K")
    t = sub["T/K"].to_numpy(float)
    cp = sub["cp_harmonic"].to_numpy(float)
    out = np.zeros_like(t)
    i0 = int(np.argmin(np.abs(t - T_REF)))
    for j in range(i0 + 1, len(t)):
        out[j] = out[j - 1] + 0.5 * (cp[j] + cp[j - 1]) * (t[j] - t[j - 1])
    for j in range(i0 - 1, -1, -1):
        out[j] = out[j + 1] - 0.5 * (cp[j] + cp[j + 1]) * (t[j + 1] - t[j])
    return pd.Series(out / 1000.0, index=sub.index)


def add_rrho_terms(df: pd.DataFrame) -> pd.DataFrame:
    """返回带 ``H_rrho`` 的副本；输入需已有 cp_harmonic。"""
    out = df.copy()
    if "H_rrho" not in out.columns:
        out["H_rrho"] = (out.groupby("molecule", group_keys=False)
                         .apply(_h_rel_one))
    return out


# --------------------------------------------------------------- element anchors
def element_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """元素计数矩阵；组成必须用 Atom1/2/3，Ele1/2/3 是电负性。"""
    elems = sorted(set(df["Atom1"]) | set(df["Atom2"]) | set(df["Atom3"]))
    z = np.zeros((len(df), len(elems)), dtype=float)
    for k, e in enumerate(elems):
        z[:, k] = ((df["Atom1"] == e).astype(int)
                   + (df["Atom2"] == e).astype(int)
                   + (df["Atom3"] == e).astype(int)).to_numpy()
    return pd.DataFrame(z, index=df.index, columns=elems)


def _ref_value(df: pd.DataFrame, column: str) -> pd.Series:
    """每个分子的 298 K 参考值；S3 的 298 行被清洗掉时用最近行外推。"""
    vals: dict[str, float] = {}
    for mol, g in df.groupby("molecule"):
        row = g.loc[np.isclose(g["T/K"], T_REF)]
        if len(row):
            vals[mol] = float(row[column].iloc[0])
        else:
            r = g.iloc[(g["T/K"] - T_REF).abs().argsort()[:1]]
            vals[mol] = float(r[column].iloc[0])
    return df["molecule"].map(vals)


def _fit_element_anchor(df: pd.DataFrame, train_idx: np.ndarray,
                        z: pd.DataFrame, column: str) -> np.ndarray:
    """Internal benchmark uses the first training row per molecule, independent of T."""
    sub = df.loc[train_idx].drop_duplicates("molecule")
    a = z.loc[sub.index].to_numpy(float)
    y = sub[column].to_numpy(float)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return coef


def _fit_element_increments(df: pd.DataFrame, train_idx: np.ndarray,
                            z: pd.DataFrame):
    """每个训练温度拟合 fH - fH298 - H_rrho = -Z e(T)。

    返回 ``{T: e}``；测试温度不在训练网格时，e 不可得，调用方应退回
    strict（不使用元素增量），不能凭空外推。
    """
    f298 = _ref_value(df, "fH")
    out: dict[float, np.ndarray] = {}
    for tv, g in df.loc[train_idx].groupby("T/K"):
        gm = g.drop_duplicates("molecule")
        b = (gm["fH"].to_numpy(float)
             - f298.loc[gm.index].to_numpy(float)
             - gm["H_rrho"].to_numpy(float))
        a = z.loc[gm.index].to_numpy(float)
        e, *_ = np.linalg.lstsq(a, -b, rcond=None)
        out[float(tv)] = e
    return out


def _gibbs_from_h(t: np.ndarray, h: np.ndarray, g0: float) -> np.ndarray:
    """由 H(T) 和 298 K 的 G0 积分 Gibbs–Helmholtz。

    d(G/T)/dT = -H/T²；H 单位 kJ/mol，G/T 单位 kJ/mol/K。
    """
    t = np.asarray(t, float)
    h = np.asarray(h, float)
    out = np.empty_like(t)
    i0 = int(np.argmin(np.abs(t - T_REF)))
    out[i0] = g0
    for j in range(i0 + 1, len(t)):
        out[j] = t[j] * (out[j - 1] / t[j - 1]
                         - 0.5 * (h[j] / t[j] ** 2 + h[j - 1] / t[j - 1] ** 2)
                         * (t[j] - t[j - 1]))
    for j in range(i0 - 1, -1, -1):
        out[j] = t[j] * (out[j + 1] / t[j + 1]
                         + 0.5 * (h[j] / t[j] ** 2 + h[j + 1] / t[j + 1] ** 2)
                         * (t[j + 1] - t[j]))
    return out


def _split(df: pd.DataFrame, protocol: str):
    mol = df["molecule"].to_numpy()
    if protocol == "molecule3":
        return molecule_holdout_three_way(mol)
    if protocol == "temperature3":
        return temperature_train_val_test(df["T/K"].to_numpy(float))
    raise ValueError(f"未知协议：{protocol}")


def predict_rrho(df: pd.DataFrame, protocol: str,
                 include_oracle: bool = False) -> pd.DataFrame:
    """RRHO + 训练集锚的预测长表。

    variants
    --------
    rrho_anchor
        只用训练首行元素锚 + RRHO 焓增量（最简公平版）。
    rrho_anchor_elem
        训练首行元素锚 + RRHO 焓增量 + 训练集逐温度元素焓增量（仅当测试
        温度都在训练网格内；molecule3 满足，temperature3 高温段不满足，
        此时会退回 rrho_anchor 并标 ``elem_extrapolated=False``）。
    rrho_oracle
        仅上限：测试分子自己的 298 锚；不进主表。
    """
    df = add_rrho_terms(df)
    z = element_matrix(df)
    tr, _va, te = _split(df, protocol)
    train_mols = set(df.loc[tr, "molecule"])
    fh298 = _ref_value(df, "fH")
    fg298 = _ref_value(df, "fG")
    a_h = _fit_element_anchor(df, tr, z, "fH")
    a_g = _fit_element_anchor(df, tr, z, "fG")
    anchor_h = z.to_numpy(float) @ a_h
    anchor_g = z.to_numpy(float) @ a_g
    elem_h = _fit_element_increments(df, tr, z)
    train_t = set(float(x) for x in df.loc[tr, "T/K"].unique())

    rows: list[pd.DataFrame] = []
    variants = ["rrho_anchor", "rrho_anchor_elem"]
    if include_oracle:
        variants.append("rrho_oracle")
    for variant in variants:
        use_elem = variant == "rrho_anchor_elem"
        use_oracle = variant == "rrho_oracle"
        corr = np.zeros(len(df), float)
        elem_ok = True
        if use_elem:
            for tv, e in elem_h.items():
                m = np.isclose(df["T/K"].to_numpy(float), tv)
                corr[m] = z.loc[m].to_numpy(float) @ e
            # 测试温度若不在训练网格，未覆盖的修正为 0；标记出来
            test_t = set(float(x) for x in df.loc[te, "T/K"].unique())
            elem_ok = test_t.issubset(train_t)
            if not elem_ok:
                # 测试温区没有元素增量，严格退回 anchor；否则 fG 的积分路径
                # 仍会带上低温段的元素修正，形成“半外推”的混合基线。
                corr[:] = 0.0

        h_rel = df["H_rrho"].to_numpy(float)
        fh = anchor_h + h_rel - corr
        if use_oracle:
            fh = fh298.to_numpy(float) + h_rel
        s = df["s_harmonic"].to_numpy(float)
        fg = np.full(len(df), np.nan, float)
        logk = np.full(len(df), np.nan, float)
        for mol, idx in df.groupby("molecule").groups.items():
            idx = np.asarray(idx)
            order = idx[np.argsort(df.loc[idx, "T/K"].to_numpy(float))]
            t = df.loc[order, "T/K"].to_numpy(float)
            if use_oracle:
                g0 = float(fg298.loc[order[0]])
            elif mol in train_mols:
                g0 = float(fg298.loc[order[0]])
            else:
                # 测试分子不得使用自己的 fG298；用元素锚
                g0 = float(anchor_g[order[0]])
            g = _gibbs_from_h(t, fh[order], g0)
            fg[order] = g
            logk[order] = -1000.0 * g / (R_GAS * t * np.log(10.0))

        pred = pd.DataFrame({
            "protocol": protocol,
            "variant": variant,
            "row_id": df.index.to_numpy(),
            "molecule": df["molecule"].to_numpy(),
            "T/K": df["T/K"].to_numpy(float),
            "Cp": df["cp_harmonic"].to_numpy(float),
            "S": s,
            "-[G-H(Tr)]/T": s - 1000.0 * h_rel / df["T/K"].to_numpy(float),
            "H-H(Tr)": h_rel,
            "fH": fh,
            "fG": fg,
            "logKf": logk,
            "elem_extrapolated": bool(use_elem and not elem_ok),
            "split": np.where(np.isin(np.arange(len(df)), te), "test",
                              np.where(np.isin(np.arange(len(df)), tr),
                                       "train", "val")),
        })
        rows.append(pred)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------- NASA-7
def _nasa7_one(sub: pd.DataFrame, train_mask: np.ndarray):
    """单分子 NASA-7（4 次 Cp 多项式 + H/S 积分），只用 train 行拟合。"""
    tr = sub.loc[train_mask]
    tr = tr[tr["T/K"] < C.TEMP3_TRAIN_MAX]
    if len(tr) < 8:
        return None
    t = tr["T/K"].to_numpy(float) / 1000.0
    cp = tr["Cp"].to_numpy(float) / R_GAS
    deg = 4
    a, *_ = np.linalg.lstsq(np.vstack([t ** k for k in range(deg + 1)]).T,
                            cp, rcond=None)

    def cp_poly(x):
        return sum(a[k] * x ** k for k in range(deg + 1))

    # H/(RT) = a0 + a1 x/2 + ... + a6/T；用 298 K 的 H=0 定 a6
    def h_poly(x):
        return sum(a[k] * x ** k / (k + 1) for k in range(deg + 1))

    a6 = -T_REF * h_poly(T_REF / 1000.0)
    ref = tr.loc[np.isclose(tr["T/K"], T_REF)]
    if len(ref):
        s298 = float(ref["S"].iloc[0])
        fh298 = float(ref["fH"].iloc[0])
    else:
        r = tr.iloc[(tr["T/K"] - T_REF).abs().argsort()[:1]]
        s298 = float(r["S"].iloc[0])
        fh298 = float(r["fH"].iloc[0])

    def s_of(temp):
        # S(T)=S298+∫Cp/T dT；用 400 点数值积分
        grid = np.linspace(T_REF, float(temp), 400)
        return s298 + np.trapezoid(cp_poly(grid / 1000.0) * R_GAS / grid, grid)

    return cp_poly, h_poly, a6, s_of, fh298


def predict_nasa7(df: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """NASA-7 外推；只对 temperature3 有意义，molecule3 返回空表。"""
    if protocol != "temperature3":
        return pd.DataFrame()
    df = add_rrho_terms(df)
    tr, _va, te = _split(df, protocol)
    tr_set = set(df.loc[tr, "molecule"])
    rows = []
    for mol, g in df.groupby("molecule"):
        if mol not in tr_set:
            continue
        idx = g.index.to_numpy()
        mask = np.isin(idx, tr)
        fit = _nasa7_one(g, mask)
        if fit is None:
            continue
        cp_poly, h_poly, a6, s_of, fh298 = fit
        t = g["T/K"].to_numpy(float)
        x = t / 1000.0
        h = R_GAS * t * (h_poly(x) + a6 / t) / 1000.0
        s = np.array([s_of(v) for v in t])
        fh = fh298 + h
        fg = fh - t * s / 1000.0
        rows.append(pd.DataFrame({
            "protocol": protocol, "variant": "nasa7",
            "row_id": idx, "molecule": g["molecule"].to_numpy(), "T/K": t,
            "Cp": cp_poly(x) * R_GAS,
            "S": s, "-[G-H(Tr)]/T": s - 1000.0 * h / t,
            "H-H(Tr)": h, "fH": fh, "fG": fg,
            "logKf": -1000.0 * fg / (R_GAS * t * np.log(10.0)),
            "elem_extrapolated": True,
            "split": np.where(np.isin(idx, te), "test",
                              np.where(np.isin(idx, tr), "train", "val")),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------- metrics/report
def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 2:
        return dict(n=int(ok.sum()), r2=np.nan, rmse=np.nan, mae=np.nan,
                    bias=np.nan)
    y, p = y[ok], p[ok]
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum((y - p) ** 2) / ss if ss > 0 else np.nan
    return dict(n=int(ok.sum()), r2=float(r2),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))),
                mae=float(np.mean(np.abs(y - p))),
                bias=float(np.mean(p - y)))


def evaluate(pred: pd.DataFrame, df: pd.DataFrame, protocol: str) -> pd.DataFrame:
    test = pred[pred["split"] == "test"]
    rows = []
    sel_path = C.METRIC_DIR_3 / f"best_models_{protocol}.csv"
    best_path = C.METRIC_DIR_3 / f"metrics_{protocol}.csv"
    if sel_path.exists():
        best = pd.read_csv(sel_path, encoding="utf-8-sig")
    elif best_path.exists():
        best = pd.read_csv(best_path, encoding="utf-8-sig")
    else:
        best = pd.DataFrame(columns=["target", "model", "r2", "rmse"])
    # 长表是“列即目标”，逐目标评估；row_id 对齐回原 df
    for variant, g in test.groupby("variant"):
        for target in C.TARGET_ORDER:
            m = _metrics(df.loc[g["row_id"], target].to_numpy(float),
                         g[target].to_numpy(float))
            b = best[best["target"] == target]
            b = b.sort_values("r2", ascending=False).iloc[0] if len(b) else None
            rows.append(dict(protocol=protocol, variant=variant, target=target,
                             **m,
                             best_model=None if b is None else b["model"],
                             best_r2=np.nan if b is None else float(b["r2"]),
                             best_rmse=np.nan if b is None else float(b["rmse"])))
    return pd.DataFrame(rows)


def _make_report(metrics: pd.DataFrame, protocol: str) -> str:
    lines = [f"# 物理基线：{protocol}", "",
             "RRHO 是主基线；`rrho_anchor` 只用训练分子首行元素锚 + RRHO 焓增量，",
             "`rrho_anchor_elem` 再加训练集逐温度元素焓增量。两者都不使用",
             "测试标签；元素锚/增量只由训练段拟合。", ""]
    if protocol == "temperature3":
        lines += ["温度协议的元素增量只用 <3000 K 训练行拟合；测试段 ≥5000 K",
                  "没有同温区元素增量，`rrho_anchor_elem` 在测试段退回 strict，",
                  "因此它与 `rrho_anchor` 相同。这不是“元素增量没用”，而是",
                  "“该温区不可估”。", ""]
    for variant, g in metrics.groupby("variant"):
        if variant == "nasa7":
            continue
        lines += [f"## {variant}", "",
                  "| 目标 | n | R² | RMSE | MAE | bias | 主模型 | 主模型 R² |",
                  "|---|---:|---:|---:|---:|---:|---|---:|"]
        for _, r in g.iterrows():
            lines.append(
                f"| {r['target']} | {int(r['n'])} | {r['r2']:.4f} | "
                f"{r['rmse']:.3f} | {r['mae']:.3f} | {r['bias']:.3f} | "
                f"{r['best_model']} | {r['best_r2']:.4f} |")
        lines.append("")
    nasa = metrics[metrics["variant"] == "nasa7"]
    if len(nasa):
        lines += ["## NASA-7（仅 temperature3，外推负对照）", "",
                  "没有 ≥3000 K 的训练行；NASA-7 只能用 <3000 K 拟合后外推，",
                  "因此这不是可用的强基线，只用来证明“外推不可识别”。", "",
                  "| 目标 | n | R² | RMSE | bias |", "|---|---:|---:|---:|---:|"]
        for _, r in nasa.iterrows():
            lines.append(f"| {r['target']} | {int(r['n'])} | "
                         f"{r['r2']:.4g} | {r['rmse']:.4g} | "
                         f"{r['bias']:.4g} |")
        lines.append("")
    lines += ["## 读法", "",
              "- 这里不训练、不调参；锚和元素增量全部来自训练段，测试标签不参与。",
              "- Cp/S 直接来自 RRHO 的 `cp_harmonic/s_harmonic`；",
              "  `H-H(Tr)` 由 `cp_harmonic` 从 298 K 积分；",
              "  生成量用 298 锚 + RRHO 温度依赖，fG 用 Gibbs–Helmholtz 积分。",
              "- NASA-7 只对 temperature3 有意义；它在本数据上属于外推，",
              "  若 R² 为负，说明“用 <3000 K 拟合的 7 系数外推到 5000–6000 K”",
              "  不可靠，不能把它当作强基线。"]
    return "\n".join(lines) + "\n"


def run_protocol(protocol: str, include_oracle: bool = False) -> BaselineResult:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    from .statistical_thermo import build_physics_features
    df = build_physics_features(df)
    rr = predict_rrho(df, protocol, include_oracle=include_oracle)
    nasa = predict_nasa7(df, protocol)
    pred = pd.concat([rr, nasa], ignore_index=True) if len(nasa) else rr
    met = evaluate(pred, df, protocol)
    out = C.OUT_SPLIT3 / "baselines"
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "metrics" / f"predictions_baselines_{protocol}.csv",
                index=False, encoding="utf-8-sig")
    met.to_csv(out / "metrics" / f"metrics_baselines_{protocol}.csv",
               index=False, encoding="utf-8-sig")
    report = _make_report(met, protocol)
    (out / f"report_baselines_{protocol}.md").write_text(report, encoding="utf-8")
    try:
        from .plotting import plot_baselines
        plot_baselines.make_all(protocol)
    except Exception as exc:  # 图失败不阻断指标与报告
        print(f"[warn] baseline figures failed: {exc}")
    return BaselineResult(protocol, pred, met, report, [])


def run_all() -> list[BaselineResult]:
    out = [run_protocol(p) for p in ("molecule3", "temperature3")]
    try:
        from .uplift import run_all as _uplift_all
        _uplift_all()
    except Exception as exc:
        print(f"[warn] uplift table failed: {exc}")
    return out
