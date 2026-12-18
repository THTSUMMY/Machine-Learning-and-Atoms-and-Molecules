# -*- coding: utf-8 -*-
"""
误差分解：按温度段、分子族、元素、单分子拆开看模型错在哪。

为什么不能只看总 R²
--------------------
总 R² 把低温（方差小）和高温（方差大）混在一起，一个模型可以在低温段
相对误差很大、却因为高温段方差大而拿到很高的总 R²。三段划分已经把
"新分子 / 新温度"分开，这里进一步回答：

* 误差是随温度单调上升，还是在某个温区突然变差？
* 是金属卤化物、氧化物，还是含 H 分子在拖后腿？
* 某个元素（例如 Fe、Mo、W）是不是系统性偏差？
* 哪些单分子最差，是否集中在同一化学族？

产物只读 ``outputs_split3`` 已落盘的测试预测，不重训、不碰训练集。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import evaluator

DIAG_DIR = C.OUT_SPLIT3 / "diagnostics"
T_BIN_EDGES = [100, 300, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 6001]
T_BIN_LABELS = ["100–300", "300–500", "500–1000", "1000–1500",
                "1500–2000", "2000–3000", "3000–4000", "4000–5000",
                "5000–6000", "6000"]
T_BIN_CENTER = [200, 400, 750, 1250, 1750, 2500, 3500, 4500, 5500, 6000]

_METALS = set("""
Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo
Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg Al Ga In Sn Tl Pb Bi La Ce Pr
Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
""".split())
_HALOGENS = {"F", "Cl", "Br", "I", "At"}
_CHALCOGENS = {"O", "S", "Se", "Te", "Po"}
_PNICTOGENS = {"N", "P", "As", "Sb", "Bi"}
_CARBON = {"C", "Si", "Ge"}
_BORON = {"B", "Al", "Ga", "In", "Tl"}


def _elements(row) -> tuple[str, ...]:
    vals = []
    for c in ("Atom1", "Atom2", "Atom3"):
        v = row.get(c)
        if isinstance(v, str):
            v = v.strip()
            if v and v.lower() != "nan":
                vals.append(v)
    return tuple(vals)


def molecule_meta(df: pd.DataFrame) -> pd.DataFrame:
    """每个分子一行：元素集合、各族标记、主族标签。"""
    cols = [c for c in ("molecule", "Atom1", "Atom2", "Atom3") if c in df.columns]
    uniq = df[cols].drop_duplicates("molecule").copy()
    rows = []
    for _, r in uniq.iterrows():
        els = _elements(r)
        es = set(els)
        has_metal = bool(es & _METALS)
        has_hal = bool(es & _HALOGENS)
        has_o = "O" in es
        has_n = bool(es & _PNICTOGENS)
        has_ch = bool(es & _CHALCOGENS)
        has_c = bool(es & _CARBON)
        has_b = bool(es & _BORON)
        has_h = "H" in es
        if has_metal and has_o:
            fam = "metal oxide"
        elif has_metal and has_hal:
            fam = "metal halide"
        elif has_metal:
            fam = "metal other"
        elif has_hal:
            fam = "halide"
        elif has_o:
            fam = "oxide"
        elif has_n:
            fam = "nitride"
        elif has_ch:
            fam = "chalcogenide"
        elif has_c:
            fam = "carbide"
        elif has_h:
            fam = "hydride"
        else:
            fam = "other"
        rows.append(dict(
            molecule=r["molecule"], elements=";".join(sorted(es)),
            n_elements=len(es), family=fam,
            has_metal=has_metal, has_halogen=has_hal, has_O=has_o,
            has_N=has_n, has_chalcogen=has_ch, has_C=has_c,
            has_BSiP=has_b, has_H=has_h,
        ))
    return pd.DataFrame(rows)


def t_bin(temp) -> pd.Series:
    return pd.cut(np.asarray(temp, float), bins=T_BIN_EDGES,
                  labels=T_BIN_LABELS, right=False, include_lowest=True)


def _norm_rmse(y: np.ndarray, pred: np.ndarray, scale: float) -> float:
    ok = np.isfinite(y) & np.isfinite(pred)
    if ok.sum() == 0 or scale <= 0:
        return np.nan
    return float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2)) / scale)


def _with_meta(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    out = preds.merge(meta, on="molecule", how="left", validate="many_to_one")
    out["T_bin"] = t_bin(out["T/K"])
    return out


def _scale_table(df: pd.DataFrame, targets) -> dict:
    """每个目标在测试集上的总体标准差，作为归一化误差的尺度。"""
    return {t: float(np.nanstd(df[t].to_numpy(float))) for t in targets
            if t in df.columns}


def _best_preds(protocol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    best = pd.read_csv(C.METRIC_DIR_3 / f"best_models_{protocol}.csv",
                       encoding="utf-8-sig")
    preds = pd.read_csv(C.PRED_DIR_3 / f"predictions_{protocol}_test.csv",
                        encoding="utf-8-sig")
    preds = preds.merge(best[["target", "model"]], on=["target", "model"],
                        how="inner", validate="many_to_one")
    if preds.empty:
        raise RuntimeError(f"{protocol}: 测试预测与 best_models 没有交集")
    return preds, best


def _group_metrics(df: pd.DataFrame, by: list[str], scales: dict,
                   min_n: int = 20) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(by, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y = sub["y_true"].to_numpy(float)
        p = sub["y_pred"].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(p)
        if ok.sum() < min_n:
            continue
        m = evaluator.regression_metrics(
            y, p, crosses_zero=bool(C.TARGETS[sub["target"].iloc[0]]["crosses_zero"]))
        rec = dict(zip(by, keys))
        rec.update(n=int(ok.sum()), n_mol=int(sub["molecule"].nunique()),
                   rmse=m["rmse"], mae=m["mae"],
                   bias=m["bias"], r2=m["r2"],
                   nrmse=_norm_rmse(y, p, scales.get(sub["target"].iloc[0], np.nan)))
        rows.append(rec)
    return pd.DataFrame(rows)


def decompose_predictions(preds: pd.DataFrame,
                          df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """对一份已选好模型的测试预测做温度 / 族 / 元素 / 单分子分解。"""
    meta = molecule_meta(df)
    data = _with_meta(preds, meta)
    scales = _scale_table(df, C.TARGET_ORDER)

    by_t = _group_metrics(data, ["target", "model", "T_bin"], scales, min_n=20)
    by_f = _group_metrics(data, ["target", "model", "family"], scales, min_n=20)
    by_m = _group_metrics(data, ["target", "model", "molecule"], scales, min_n=5)

    # 元素是"分子可属于多个元素"的多标签：逐元素取子集后汇总。
    el_rows = []
    long = data[["target", "model", "molecule", "y_true", "y_pred",
                 "T_bin", "family", "elements"]].copy()
    for el in sorted({e for s in meta["elements"] for e in s.split(";") if e}):
        sub = long[long["elements"].str.contains(
            rf"(?:^|;){el}(?:;|$)", regex=True)].copy()
        if sub.empty:
            continue
        g = _group_metrics(sub, ["target", "model"], scales, min_n=20)
        if g.empty:
            continue
        g["element"] = el
        g["n_mol"] = int(sub["molecule"].nunique())
        el_rows.append(g)
    by_e = (pd.concat(el_rows, ignore_index=True) if el_rows
            else pd.DataFrame(columns=["target", "model", "rmse", "element"]))
    if not by_e.empty:
        by_e = by_e[["target", "model", "element", "n_mol", "n", "rmse",
                     "mae", "bias", "r2", "nrmse"]]

    return dict(by_temperature=by_t, by_family=by_f,
                by_element=by_e, by_molecule=by_m)


def decompose(protocol: str, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """读取某协议按验证 R² 选出的测试预测，再做四类误差分解。"""
    preds, _ = _best_preds(protocol)
    return decompose_predictions(preds, df)


def _markdown(protocol: str, tables: dict[str, pd.DataFrame]) -> str:
    t = tables["by_temperature"]
    f = tables["by_family"]
    lines = [f"# 误差分解：`{protocol}`", "",
             "所有表只使用 `best_models_<protocol>.csv` 中按验证 R² 选出的",
             "模型，在测试集上计算；测试集不参与任何拟合或选参。",
             "`nrmse = RMSE / std(y_test)`，跨目标可比。", ""]
    if not t.empty:
        top = (t.sort_values("nrmse", ascending=False)
               .groupby("target", as_index=False).head(1))
        lines += ["## 最差温区（每目标）", "",
                  "| target | T bin | n | RMSE | nRMSE | bias |",
                  "|---|---|---:|---:|---:|---:|"]
        for _, r in top.iterrows():
            lines.append(f"| {r['target']} | {r['T_bin']} | {int(r['n'])} | "
                         f"{r['rmse']:.3g} | {r['nrmse']:.3f} | {r['bias']:+.3g} |")
        lines.append("")
    if not f.empty:
        top = (f.sort_values("nrmse", ascending=False)
               .groupby("target", as_index=False).head(1))
        lines += ["## 最差分子族（每目标）", "",
                  "| target | family | n_mol | n | RMSE | nRMSE | bias |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for _, r in top.iterrows():
            lines.append(f"| {r['target']} | {r['family']} | {int(r['n_mol'])} | "
                         f"{int(r['n'])} | {r['rmse']:.3g} | "
                         f"{r['nrmse']:.3f} | {r['bias']:+.3g} |")
        lines.append("")
    e = tables["by_element"]
    if not e.empty:
        top = (e.sort_values("nrmse", ascending=False)
               .groupby("target", as_index=False).head(1))
        lines += ["## 最差元素（每目标）", "",
                  "| target | element | n_mol | n | RMSE | nRMSE |",
                  "|---|---|---:|---:|---:|---:|"]
        for _, r in top.iterrows():
            lines.append(f"| {r['target']} | {r['element']} | {int(r['n_mol'])} | "
                         f"{int(r['n'])} | {r['rmse']:.3g} | {r['nrmse']:.3f} |")
        lines.append("")
    lines += ["## 读法", "",
              "- nRMSE 越小越好；它把不同量纲的目标放在同一把尺子上。",
              "- R² 在小组内可能为负或缺失（组内方差很小），不要单看 R²。"]
    if protocol == "temperature3":
        lines += ["- 温度协议下 <3000 K 是训练段、3000–5000 K 是验证段、",
                  "  ≥5000 K 是测试段；误差随温度的变化必须结合训练温区读，",
                  "  高温端不是随机泛化。"]
    else:
        lines += ["- 整分子协议下训练/验证/测试分子互不重叠；同一分子的全部",
                  "  温度点在同段，因此温度轴上的误差曲线是分子内插值，",
                  "  不是温度外推。"]
    lines.append("")
    return "\n".join(lines)


def run_protocol(protocol: str, df: pd.DataFrame | None = None,
                 force: bool = False) -> dict:
    """计算一套协议的误差分解并落盘 CSV / 图 / 报告。"""
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    out = DIAG_DIR / protocol
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tables = decompose(protocol, df)
    for name, tab in tables.items():
        tab.to_csv(out / "metrics" / f"{name}.csv", index=False,
                   encoding="utf-8-sig")
    (out / "report_diagnostics.md").write_text(
        _markdown(protocol, tables), encoding="utf-8")

    # 图：延迟 import，避免 CLI 在无 matplotlib 环境导入失败
    from .plotting import plot_diagnostics as PD
    from .plotting import plot_style as P
    with P.use_output(out / "figures", protocol):
        P.setup()
        PD.fig_error_by_temperature(tables["by_temperature"])
        PD.fig_family_heatmap(tables["by_family"])
        PD.fig_element_heatmap(tables["by_element"])
        PD.fig_molecule_errors(tables["by_molecule"])
    return {"protocol": protocol, "dir": str(out),
            "n_rows": {k: len(v) for k, v in tables.items()}}


def run_all(force: bool = False) -> list[dict]:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    out = []
    for protocol in ("molecule3", "temperature3"):
        out.append(run_protocol(protocol, df=df, force=force))
    return out


__all__ = ["T_BIN_EDGES", "T_BIN_LABELS", "T_BIN_CENTER", "molecule_meta",
           "decompose", "run_protocol", "run_all", "DIAG_DIR"]
