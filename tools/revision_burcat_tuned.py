#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Burcat-40 外部验证重算（回应审稿意见版）。

以下为 23 维扩展对照，生成量输入含解离能。表 5 使用 review_external.py。
1) 调参版（tuned）：每个目标从 outputs_split3/nested_cv/nested_cv_folds.csv 取
   5×5 嵌套 CV 逐折嵌套选中的模型族（25 折众数）与该族 best_params 的众数，
   在全部 159 个 JANAF 三原子分子上重拟合，在 Burcat-40 上零重拟合推理。
   同时给出 pooled-best 口径（按嵌套 CV 汇总 RMSE 最低族）的对照。
2) g0_par 零泄漏基线：S 用 s_harmonic_parity、Phi 用 phi_rrho_parity（其余
   与 config.RESIDUAL_BASELINE 一致），四类学习器 canonical 超参重跑。
3) L0 RRHO / RRHO+g0_par 解析基线误差。

输出（outputs_split3/external_validation/）：
  burcat40_tuned_summary.csv
  burcat40_tuned_vs_prespecified.csv
  burcat40_g0par_allmodels.csv
  burcat40_g0par_tuned.csv
  burcat40_l0_baselines.csv
  burcat40_predictions_tuned.csv
  burcat40_predictions_g0par.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (  # noqa: E402
    config as C,
    evaluator,
    feature_builder,
    nested_cv,
    residual,
    statistical_thermo,
    trainer as T,
)

OUT = C.OUT_SPLIT3 / "external_validation"
OUT.mkdir(parents=True, exist_ok=True)
EXT_CSV = ROOT / "data" / "processed" / "burcat_external.csv"
NESTED_FOLDS = C.OUT_SPLIT3 / "nested_cv" / "nested_cv_folds.csv"
NESTED_SUMMARY = C.OUT_SPLIT3 / "nested_cv" / "nested_cv_summary.csv"
PRESPEC_CSV = OUT / "burcat40_allmodels_prespecified.csv"

TARGETS = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
SHORT = {"random_forest": "RF", "gradient_boosting": "HGB",
         "xgboost": "XGB", "neural_network": "NN"}
SEED = C.RANDOM_STATE

G0PAR_BASELINE = dict(C.RESIDUAL_BASELINE)
G0PAR_BASELINE.update({"S": "s_harmonic_parity", "-[G-H(Tr)]/T": "phi_rrho_parity"})


def eval_block(pred_df: pd.DataFrame, tgt: str, *, model: str, family: str,
               baseline_col: str | None, params: dict | None, prefix: str = "") -> dict:
    y = pred_df["y_true"].to_numpy(float)
    p = pred_df["y_pred"].to_numpy(float)
    rmse_pt, rmse_lo, rmse_hi = nested_cv.cluster_bootstrap_ci(
        pred_df, "rmse", n_boot=1000, seed=SEED)
    mae_pt, mae_lo, mae_hi = nested_cv.cluster_bootstrap_ci(
        pred_df, "mae", n_boot=1000, seed=SEED + 1)
    r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(
        pred_df, "r2", n_boot=1000, seed=SEED + 2)
    mm = evaluator.regression_metrics(
        y, p, crosses_zero=bool(C.TARGETS[tgt]["crosses_zero"]))
    row = {
        "target": tgt, "model": model, "family": family,
        "baseline_col": baseline_col or "direct",
        "params": json.dumps(params, sort_keys=True) if params is not None else "canonical",
        "n_rows": int(len(pred_df)), "n_molecules": int(pred_df["molecule"].nunique()),
        "rmse": rmse_pt, "rmse_ci_lo": rmse_lo, "rmse_ci_hi": rmse_hi,
        "mae": mae_pt, "mae_ci_lo": mae_lo, "mae_ci_hi": mae_hi,
        "bias": float(mm["bias"]), "r2": r2_pt, "r2_ci_lo": r2_lo, "r2_ci_hi": r2_hi,
    }
    if prefix:
        row["variant"] = prefix
    return row


def fit_predict_group(tr_df: pd.DataFrame, te_df: pd.DataFrame, tgt: str,
                      family: str, params: dict | None, baseline_col: str | None,
                      fill: pd.Series) -> pd.DataFrame:
    X_tr, _ = feature_builder.build_matrix(tr_df, fill=fill)
    X_te, _ = feature_builder.build_matrix(te_df, fill=fill)
    y_tr = tr_df[tgt].to_numpy(float)
    y_te = te_df[tgt].to_numpy(float)
    ok_tr = np.isfinite(y_tr)
    ok_te = np.isfinite(y_te)
    A = residual.attach_baseline(tr_df, X_tr.iloc[ok_tr], np.where(ok_tr)[0], baseline_col)
    B = residual.attach_baseline(te_df, X_te.iloc[ok_te], np.where(ok_te)[0], baseline_col)
    _, pred = T._fit_predict(family, A, y_tr[ok_tr], B, SEED,
                             baseline_col=baseline_col, params=params)
    return pd.DataFrame({
        "molecule": te_df["molecule"].to_numpy()[ok_te],
        "T/K": te_df["T/K"].to_numpy(float)[ok_te],
        "target": tgt,
        "y_true": y_te[ok_te],
        "y_pred": pred,
    })


def build_tuned_config() -> tuple[dict, dict, dict]:
    """返回 (family_mode, params_mode, family_pooled, params_pooled)。"""
    f = pd.read_csv(NESTED_FOLDS)
    sel = f[f["model"] == "nested_selected"]
    fam_mode, fam_pooled, params_mode, params_pooled = {}, {}, {}, {}
    for tgt in TARGETS:
        g = sel[sel["target"] == tgt]
        fam = g["selected_family"].mode().iloc[0]
        fam_mode[tgt] = fam
        gg = g[g["selected_family"] == fam]
        pstr = gg["best_params"].value_counts().index[0]
        params_mode[tgt] = json.loads(pstr)

        s = pd.read_csv(NESTED_SUMMARY)
        s = s[(s["target"] == tgt) & (s["model"] != "nested_selected")]
        pf = s.sort_values("rmse_pooled").iloc[0]["model"]
        fam_pooled[tgt] = pf
        # pooled 口径不要求该族曾在某折被嵌套选中，参数取该族全部 25 折 best_params 众数
        gg2 = f[(f["target"] == tgt) & (f["model"] == pf)]
        params_pooled[tgt] = json.loads(gg2["best_params"].value_counts().index[0])
    return fam_mode, params_mode, fam_pooled, params_pooled


def main() -> None:
    t0 = time.perf_counter()
    train_raw = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    ext_raw = pd.read_csv(EXT_CSV, encoding="utf-8-sig")
    print(f"train {len(train_raw)} rows / {train_raw['molecule'].nunique()} mol; "
          f"external {len(ext_raw)} rows / {ext_raw['molecule'].nunique()} mol")

    tr_df = statistical_thermo.build_physics_features(train_raw)
    te_df = statistical_thermo.build_physics_features(ext_raw)
    fill = feature_builder.train_fill(tr_df, np.arange(len(tr_df)))

    fam_mode, params_mode, fam_pooled, params_pooled = build_tuned_config()
    print("tuned (mode) family:", fam_mode)
    print("tuned (mode) params:", params_mode)
    print("pooled-best family:", fam_pooled)

    nested = pd.read_csv(NESTED_SUMMARY)
    janaf_nested = (nested[nested["model"] == "nested_selected"]
                    .set_index("target")["rmse_pooled"].to_dict())

    # ---------- 1) tuned (mode & pooled) ----------
    tuned_rows, pooled_rows, pred_tuned = [], [], []
    for tgt in TARGETS:
        b_col = C.RESIDUAL_BASELINE.get(tgt)
        for variant, fam, par in (("tuned_mode", fam_mode[tgt], params_mode[tgt]),
                                  ("tuned_pooled", fam_pooled[tgt], params_pooled[tgt])):
            pred = fit_predict_group(tr_df, te_df, tgt, fam, par, b_col, fill)
            row = eval_block(pred, tgt, model=fam, family=fam,
                             baseline_col=b_col, params=par)
            row["variant"] = variant
            row["janaf_nested_rmse"] = float(janaf_nested[tgt])
            row["ratio_burcat_over_janaf"] = row["rmse"] / float(janaf_nested[tgt])
            # L0 RRHO (same baseline col) RMSE on external
            if b_col:
                b_ext = te_df[b_col].to_numpy(float)
                y_ext = te_df[tgt].to_numpy(float)
                ok = np.isfinite(b_ext) & np.isfinite(y_ext)
                row["l0_rrho_rmse"] = float(np.sqrt(np.mean((b_ext[ok] - y_ext[ok]) ** 2)))
            else:
                row["l0_rrho_rmse"] = np.nan
            (tuned_rows if variant == "tuned_mode" else pooled_rows).append(row)
            pred = pred.copy()
            pred["variant"] = variant
            pred["model"] = fam
            pred_tuned.append(pred)
            print(f"[tuned {variant}] {tgt:<14s} {SHORT[fam]:<3s} rmse={row['rmse']:.3f} "
                  f"ratio={row['ratio_burcat_over_janaf']:.2f}x")

    tuned_df = pd.DataFrame(tuned_rows)
    pooled_df = pd.DataFrame(pooled_rows)
    tuned_df.to_csv(OUT / "burcat40_tuned_summary.csv", index=False, encoding="utf-8-sig")
    pooled_df.to_csv(OUT / "burcat40_tuned_pooled_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(pred_tuned, ignore_index=True).to_csv(
        OUT / "burcat40_predictions_tuned.csv", index=False, encoding="utf-8-sig")

    # 与已有 prespecified 表对比（显式区分 pooled 预选族众数超参与 25 折多数胜出族众数超参）
    if PRESPEC_CSV.exists():
        ps = pd.read_csv(PRESPEC_CSV, encoding="utf-8-sig")
        comp = []
        for tgt in TARGETS:
            p = ps[ps["target"] == tgt].iloc[0]
            t_row = tuned_df[tuned_df["target"] == tgt].iloc[0]
            p_row = pooled_df[pooled_df["target"] == tgt].iloc[0]
            comp.append(dict(
                target=tgt,
                prespec_pooled_model=p["prespec_pooled_model"],
                prespec_rmse=float(p["prespec_rmse"]),
                prespec_ci_lo=float(p["prespec_ci_lo"]),
                prespec_ci_hi=float(p["prespec_ci_hi"]),
                tuned_pooled_family=SHORT[p_row["family"]],
                tuned_pooled_rmse=float(p_row["rmse"]),
                tuned_pooled_ci_lo=float(p_row["rmse_ci_lo"]),
                tuned_pooled_ci_hi=float(p_row["rmse_ci_hi"]),
                tuned_pooled_ratio=float(p_row["ratio_burcat_over_janaf"]),
                tuned_mode_family=SHORT[t_row["family"]],
                tuned_mode_rmse=float(t_row["rmse"]),
                tuned_mode_ci_lo=float(t_row["rmse_ci_lo"]),
                tuned_mode_ci_hi=float(t_row["rmse_ci_hi"]),
                delta_tuned_minus_prespec=float(p_row["rmse"]) - float(p["prespec_rmse"]),
                janaf_nested_rmse=float(p["janaf_nested_rmse"]),
                tuned_mode_ratio=float(t_row["ratio_burcat_over_janaf"]),
            ))
        pd.DataFrame(comp).to_csv(
            OUT / "burcat40_tuned_vs_prespecified.csv", index=False, encoding="utf-8-sig")

    # ---------- 2) g0_par baseline, all four models canonical ----------
    g0_rows, pred_g0 = [], []
    for tgt in TARGETS:
        b_col = G0PAR_BASELINE.get(tgt)
        for model in MODELS:
            pred = fit_predict_group(tr_df, te_df, tgt, model, None, b_col, fill)
            row = eval_block(pred, tgt, model=model, family=model,
                             baseline_col=b_col, params=None)
            row["janaf_nested_rmse"] = float(janaf_nested[tgt])
            if b_col:
                b_ext = te_df[b_col].to_numpy(float)
                y_ext = te_df[tgt].to_numpy(float)
                ok = np.isfinite(b_ext) & np.isfinite(y_ext)
                row["l0_rmse"] = float(np.sqrt(np.mean((b_ext[ok] - y_ext[ok]) ** 2)))
            else:
                row["l0_rmse"] = np.nan
            g0_rows.append(row)
            pred = pred.copy()
            pred["model"] = model
            pred_g0.append(pred)
            print(f"[g0par] {tgt:<14s} {model:<18s} rmse={row['rmse']:.3f}")
        # tuned-mode family under g0_par baseline
        fam, par = fam_mode[tgt], params_mode[tgt]
        pred = fit_predict_group(tr_df, te_df, tgt, fam, par, b_col, fill)
        row = eval_block(pred, tgt, model=fam, family=fam, baseline_col=b_col, params=par)
        row["variant"] = "g0par_tuned_mode"
        row["janaf_nested_rmse"] = float(janaf_nested[tgt])
        row["l0_rmse"] = (float(np.sqrt(np.mean(
            (te_df[b_col].to_numpy(float) - te_df[tgt].to_numpy(float)) ** 2)))
            if b_col else np.nan)
        pred_g0.append(pred.assign(model=fam, variant="g0par_tuned_mode"))

    g0_df = pd.DataFrame(g0_rows)
    g0_df.to_csv(OUT / "burcat40_g0par_allmodels.csv", index=False, encoding="utf-8-sig")
    pd.concat(pred_g0, ignore_index=True).to_csv(
        OUT / "burcat40_predictions_g0par.csv", index=False, encoding="utf-8-sig")

    # append tuned-mode g0par row collection (reconstruct from predictions for metrics)
    pred_all = pd.concat(pred_g0, ignore_index=True)
    tuned_g0 = []
    for tgt in TARGETS:
        fam, par = fam_mode[tgt], params_mode[tgt]
        b_col = G0PAR_BASELINE.get(tgt)
        g = pred_all[(pred_all["target"] == tgt) & (pred_all["variant"] == "g0par_tuned_mode")]
        if g.empty:
            continue
        row = eval_block(g, tgt, model=fam, family=fam, baseline_col=b_col, params=par)
        row["variant"] = "g0par_tuned_mode"
        row["janaf_nested_rmse"] = float(janaf_nested[tgt])
        tuned_g0.append(row)
    pd.DataFrame(tuned_g0).to_csv(OUT / "burcat40_g0par_tuned.csv", index=False, encoding="utf-8-sig")

    # ---------- 3) L0 baselines ----------
    l0_rows = []
    for tgt in TARGETS:
        y_ext = te_df[tgt].to_numpy(float)
        row = dict(target=tgt, n_rows=int(np.isfinite(y_ext).sum()))
        for nm, mp in (("rrho", C.RESIDUAL_BASELINE), ("g0_par", G0PAR_BASELINE)):
            b_col = mp.get(tgt)
            if b_col and b_col in te_df.columns:
                b = te_df[b_col].to_numpy(float)
                ok = np.isfinite(y_ext) & np.isfinite(b)
                row[f"l0_{nm}_col"] = b_col
                row[f"l0_{nm}_rmse"] = float(np.sqrt(np.mean((b[ok] - y_ext[ok]) ** 2)))
                row[f"l0_{nm}_mae"] = float(np.mean(np.abs(b[ok] - y_ext[ok])))
                row[f"l0_{nm}_bias"] = float(np.mean(b[ok] - y_ext[ok]))
                row[f"l0_{nm}_r2"] = float(1 - np.sum((y_ext[ok] - b[ok]) ** 2)
                                           / np.sum((y_ext[ok] - y_ext[ok].mean()) ** 2))
            else:
                row[f"l0_{nm}_col"] = ""
                row[f"l0_{nm}_rmse"] = np.nan
        l0_rows.append(row)
    l0_df = pd.DataFrame(l0_rows)
    l0_df.to_csv(OUT / "burcat40_l0_baselines.csv", index=False, encoding="utf-8-sig")

    print("\n=== tuned mode summary ===")
    print(tuned_df[["target", "family", "rmse", "rmse_ci_lo", "rmse_ci_hi",
                    "r2", "l0_rrho_rmse", "ratio_burcat_over_janaf"]].round(3).to_string(index=False))
    print("\n=== g0_par all models ===")
    print(g0_df[["target", "model", "baseline_col", "rmse", "r2", "l0_rmse"]].round(3).to_string(index=False))
    print("\n=== L0 baselines ===")
    print(l0_df.round(3).to_string(index=False))
    print(f"\nDone in {time.perf_counter()-t0:.1f}s → {OUT}")


if __name__ == "__main__":
    main()
