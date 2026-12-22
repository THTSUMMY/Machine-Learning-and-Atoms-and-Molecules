#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""受控物理与周期表壳层破局对照实验（JANAF-159 五折分组 CV + Burcat-40 零重拟合）。

对比 5 档含解离能的扩展配置（固定使用 JANAF 5×5 嵌套 CV 各家族 25 折众数超参，
绝不进行外部调参或事后选模）：
  A_23D_RRHO_g1       : 23 维 + 标准 RRHO (g0 = 1)
  B_23D_RRHO_gpar     : 23 维 + 零泄漏奇偶 RRHO (g0_par)
  C_23D_RRHO_gtrue    : 23 维 + 真实基态电子简并 RRHO (g0_true)
  D_27D_Shell_RRHO_gpar  : 23 维 + 4 项周期表价壳层/d 电子特征 + RRHO (g0_par)
  E_28D_Shell_RRHO_gtrue : 23 维 + 4 项周期表价壳层/d 电子特征 + ln(g0_true) + RRHO (g0_true)

输出（outputs_split3/external_validation/）：
  - breakthrough_control_burcat40.csv
  - breakthrough_control_janaf_5fold.csv
  - breakthrough_control_diagnostics.csv
  - report_breakthrough_control.md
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
sys.path.insert(0, str(ROOT / "tools"))

from triatomic_thermo import (  # noqa: E402
    config as C,
    data_splitter,
    evaluator,
    feature_builder,
    nested_cv,
    residual,
    statistical_thermo,
    trainer as T,
)
from revision_burcat_tuned import (  # noqa: E402
    EXT_CSV,
    MODELS,
    NESTED_FOLDS,
    NESTED_SUMMARY,
    SEED,
    SHORT,
    TARGETS,
    eval_block,
)

OUT = C.OUT_SPLIT3 / "external_validation"
OUT.mkdir(parents=True, exist_ok=True)
JANAF_G0_PROV = ROOT / "data" / "processed" / "janaf159_g0_provenance.csv"
BURCAT_PROV = ROOT / "data" / "processed" / "burcat_external_provenance.csv"

CONFIGS = [
    ("A_23D_RRHO_g1", "g1", False, False),
    ("B_23D_RRHO_gpar", "gpar", False, False),
    ("C_23D_RRHO_gtrue", "gtrue", False, False),
    ("D_27D_Shell_RRHO_gpar", "gpar", True, False),
    ("E_28D_Shell_RRHO_gtrue", "gtrue", True, True),
]


def load_mode_params_and_prespec() -> tuple[dict, dict, dict]:
    """返回 (params_mode[(tgt, model)], prespec_family[tgt], janaf_nested_rmse[tgt])。"""
    f = pd.read_csv(NESTED_FOLDS)
    params_mode = {}
    for tgt in TARGETS:
        for model in MODELS:
            g = f[(f["target"] == tgt) & (f["model"] == model)]
            pstr = g["best_params"].value_counts().index[0]
            params_mode[(tgt, model)] = json.loads(pstr)

    s = pd.read_csv(NESTED_SUMMARY)
    janaf_nested = (
        s[s["model"] == "nested_selected"].set_index("target")["rmse_pooled"].to_dict()
    )
    prespec_family = {}
    for tgt in TARGETS:
        sub = s[(s["target"] == tgt) & (s["model"] != "nested_selected")]
        prespec_family[tgt] = str(sub.sort_values("rmse_pooled").iloc[0]["model"])
    return params_mode, prespec_family, janaf_nested


def attach_g0_baselines(df: pd.DataFrame, g0_map: dict[str, float]) -> pd.DataFrame:
    """在 build_physics_features 之后附加 g0_true 及其解析熵/自由能函数基线。"""
    out = df.copy()
    g0_true = out["molecule"].map(g0_map).to_numpy(float)
    if np.isnan(g0_true).any():
        missing = out.loc[np.isnan(g0_true), "molecule"].unique().tolist()
        raise ValueError(f"Missing g0_true for molecules: {missing}")
    out["g0_true"] = g0_true
    d_s = C.R_GAS * np.log(np.clip(g0_true, 1.0, None))
    out["s_harmonic_g0true"] = out["s_harmonic"].to_numpy(float) + d_s
    out["phi_rrho_g0true"] = out["phi_rrho"].to_numpy(float) + d_s
    return out


def baseline_map_for_mode(g0_mode: str) -> dict[str, str]:
    bmap = dict(C.RESIDUAL_BASELINE)
    if g0_mode == "gpar":
        bmap["S"] = "s_harmonic_parity"
        bmap["-[G-H(Tr)]/T"] = "phi_rrho_parity"
    elif g0_mode == "gtrue":
        bmap["S"] = "s_harmonic_g0true"
        bmap["-[G-H(Tr)]/T"] = "phi_rrho_g0true"
    return bmap


def build_feature_frame(
    df: pd.DataFrame,
    fill_raw: pd.Series,
    *,
    use_shell: bool,
    use_lng0: bool,
) -> pd.DataFrame:
    X, _ = feature_builder.build_matrix(df, fill=fill_raw)
    if use_shell:
        sh = feature_builder.periodic_shell_features(
            df, g0_values=df["g0_true"] if use_lng0 else None
        )
        X = pd.concat([X, sh], axis=1)
    return X


def fit_predict_with_matrices(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    X_tr_base: pd.DataFrame,
    X_te_base: pd.DataFrame,
    tgt: str,
    family: str,
    params: dict,
    baseline_col: str | None,
) -> pd.DataFrame:
    y_tr = tr_df[tgt].to_numpy(float)
    y_te = te_df[tgt].to_numpy(float)
    ok_tr = np.isfinite(y_tr)
    ok_te = np.isfinite(y_te)
    A = residual.attach_baseline(tr_df, X_tr_base.iloc[ok_tr], np.where(ok_tr)[0], baseline_col)
    B = residual.attach_baseline(te_df, X_te_base.iloc[ok_te], np.where(ok_te)[0], baseline_col)
    _, pred = T._fit_predict(
        family, A, y_tr[ok_tr], B, SEED, baseline_col=baseline_col, params=params
    )
    return pd.DataFrame(
        {
            "molecule": te_df["molecule"].to_numpy()[ok_te],
            "T/K": te_df["T/K"].to_numpy(float)[ok_te],
            "target": tgt,
            "y_true": y_te[ok_te],
            "y_pred": pred,
        }
    )


def eval_l0_row(df: pd.DataFrame, tgt: str, b_col: str, cfg_name: str, janaf_ref: float | None = None) -> dict:
    y = df[tgt].to_numpy(float)
    p = df[b_col].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(p)
    pred_df = pd.DataFrame(
        {
            "molecule": df["molecule"].to_numpy()[ok],
            "T/K": df["T/K"].to_numpy(float)[ok],
            "target": tgt,
            "y_true": y[ok],
            "y_pred": p[ok],
        }
    )
    row = eval_block(pred_df, tgt, model="L0_baseline", family="L0_baseline", baseline_col=b_col, params=None)
    row["config"] = cfg_name
    row["n_features"] = 0
    row["is_prespecified"] = False
    if janaf_ref is not None:
        row["janaf_nested_rmse"] = float(janaf_ref)
        row["ratio_burcat_over_janaf"] = row["rmse"] / float(janaf_ref)
    return row


def burcat_diagnostics(pred_df: pd.DataFrame, cfg_name: str, tgt: str, model_short: str) -> dict:
    err = pred_df["y_pred"].to_numpy(float) - pred_df["y_true"].to_numpy(float)
    abs_err = np.abs(err)
    ge_set = {"GeCl2", "GeBr2", "GeS2"}
    ge_mask = pred_df["molecule"].isin(ge_set).to_numpy()
    same_mask = ~ge_mask
    c2o_mask = (pred_df["molecule"] == "C2O").to_numpy()
    p3_mask = (pred_df["molecule"] == "P3").to_numpy()
    exc_cp_set = {"BrOBr", "BrBrO", "SiC2", "P3", "C3"}
    exc_mask = pred_df["molecule"].isin(exc_cp_set).to_numpy()

    same_df = pred_df.loc[same_mask].copy()
    same_df["sq_err"] = (same_df["y_pred"] - same_df["y_true"]) ** 2
    same_mol_med = float(np.sqrt(same_df.groupby("molecule")["sq_err"].mean()).median())

    return dict(
        dataset="Burcat-40",
        config=cfg_name,
        target=tgt,
        model=model_short,
        all_rmse=float(np.sqrt(np.mean(err**2))),
        same37_rmse=float(np.sqrt(np.mean(err[same_mask] ** 2))),
        same37_mol_median_rmse=same_mol_med,
        ge3_rmse=float(np.sqrt(np.mean(err[ge_mask] ** 2))),
        ge3_max_abs_err=float(np.max(abs_err[ge_mask])),
        c2o_rmse=float(np.sqrt(np.mean(err[c2o_mask] ** 2))),
        c2o_bias=float(np.mean(err[c2o_mask])),
        p3_rmse=float(np.sqrt(np.mean(err[p3_mask] ** 2))),
        high_exc5_rmse=float(np.sqrt(np.mean(err[exc_mask] ** 2))),
    )


def janaf_diagnostics(
    pred_df: pd.DataFrame,
    even_hs_mols: set[str],
    odd_mols: set[str],
    cfg_name: str,
    tgt: str,
    model_short: str,
) -> dict:
    err = pred_df["y_pred"].to_numpy(float) - pred_df["y_true"].to_numpy(float)
    mols = pred_df["molecule"]
    hs_mask = mols.isin(even_hs_mols).to_numpy()
    odd_mask = mols.isin(odd_mols).to_numpy()
    return dict(
        dataset="JANAF-159_5fold",
        config=cfg_name,
        target=tgt,
        model=model_short,
        all_rmse=float(np.sqrt(np.mean(err**2))),
        even_highspin19_rmse=float(np.sqrt(np.mean(err[hs_mask] ** 2))) if hs_mask.any() else np.nan,
        odd43_rmse=float(np.sqrt(np.mean(err[odd_mask] ** 2))) if odd_mask.any() else np.nan,
    )


def main() -> int:
    t0 = time.perf_counter()
    tr_raw = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    te_raw = pd.read_csv(EXT_CSV, encoding="utf-8-sig")
    janaf_prov = pd.read_csv(JANAF_G0_PROV, encoding="utf-8-sig")
    bur_prov = pd.read_csv(BURCAT_PROV, encoding="utf-8-sig")

    janaf_g0_map = dict(zip(janaf_prov["molecule"], janaf_prov["g0_true"]))
    bur_g0_map = dict(zip(bur_prov["molecule"], bur_prov["g0_burcat"]))

    even_hs_mols = set(
        janaf_prov.loc[(janaf_prov["g0_parity"] == 1) & (janaf_prov["g0_true"] > 1), "molecule"]
    )
    odd_mols = set(janaf_prov.loc[janaf_prov["g0_parity"] == 2, "molecule"])

    tr_df = attach_g0_baselines(statistical_thermo.build_physics_features(tr_raw), janaf_g0_map)
    te_df = attach_g0_baselines(statistical_thermo.build_physics_features(te_raw), bur_g0_map)

    params_mode, prespec_family, janaf_nested = load_mode_params_and_prespec()

    # ---------- 1) Burcat-40 zero-refit across all 5 configs ----------
    fill_full = feature_builder.train_fill(tr_df, np.arange(len(tr_df)))
    burcat_rows = []
    diag_rows = []
    bur_cache: dict[tuple[bool, bool, str | None, str, str], pd.DataFrame] = {}

    for cfg_name, g0_mode, use_shell, use_lng0 in CONFIGS:
        bmap = baseline_map_for_mode(g0_mode)
        X_tr = build_feature_frame(tr_df, fill_full, use_shell=use_shell, use_lng0=use_lng0)
        X_te = build_feature_frame(te_df, fill_full, use_shell=use_shell, use_lng0=use_lng0)
        n_feat = X_tr.shape[1]

        for tgt in TARGETS:
            b_col = bmap.get(tgt)
            if b_col is not None:
                l0_row = eval_l0_row(te_df, tgt, b_col, cfg_name, janaf_ref=janaf_nested[tgt])
                burcat_rows.append(l0_row)
                l0_pred = pd.DataFrame(
                    {
                        "molecule": te_df["molecule"],
                        "T/K": te_df["T/K"],
                        "target": tgt,
                        "y_true": te_df[tgt].to_numpy(float),
                        "y_pred": te_df[b_col].to_numpy(float),
                    }
                )
                diag_rows.append(burcat_diagnostics(l0_pred, cfg_name, tgt, "L0"))

            for model in MODELS:
                ck = (use_shell, use_lng0, b_col, tgt, model)
                if ck not in bur_cache:
                    bur_cache[ck] = fit_predict_with_matrices(
                        tr_df, te_df, X_tr, X_te, tgt, model, params_mode[(tgt, model)], b_col
                    )
                pred_df = bur_cache[ck]
                row = eval_block(
                    pred_df, tgt, model=model, family=model,
                    baseline_col=b_col, params=params_mode[(tgt, model)],
                )
                row["config"] = cfg_name
                row["n_features"] = n_feat
                row["is_prespecified"] = (model == prespec_family[tgt])
                row["janaf_nested_rmse"] = float(janaf_nested[tgt])
                row["ratio_burcat_over_janaf"] = row["rmse"] / float(janaf_nested[tgt])
                burcat_rows.append(row)
                diag_rows.append(burcat_diagnostics(pred_df, cfg_name, tgt, SHORT[model]))
                print(
                    f"[Burcat-40 {cfg_name}] {tgt:<12s} {SHORT[model]:<3s} "
                    f"RMSE={row['rmse']:.3f} [{row['rmse_ci_lo']:.3f},{row['rmse_ci_hi']:.3f}]",
                    flush=True,
                )

    bur_df = pd.DataFrame(burcat_rows)
    bur_df.to_csv(OUT / "breakthrough_control_burcat40.csv", index=False, encoding="utf-8-sig")

    # ---------- 2) JANAF-159 5-fold GroupKFold CV across all 5 configs ----------
    mol_all = tr_df["molecule"].to_numpy()
    folds = list(data_splitter.group_kfold(mol_all, n_splits=5, shuffle=True, seed=SEED))
    janaf_rows = []
    janaf_cache: dict[tuple[bool, bool, str | None, str, str], pd.DataFrame] = {}

    for cfg_name, g0_mode, use_shell, use_lng0 in CONFIGS:
        bmap = baseline_map_for_mode(g0_mode)
        n_feat = len(C.FEATURE_COLUMNS) + (4 if use_shell else 0) + (1 if (use_shell and use_lng0) else 0)

        for tgt in TARGETS:
            b_col = bmap.get(tgt)
            if b_col is not None:
                l0_row = eval_l0_row(tr_df, tgt, b_col, cfg_name, janaf_ref=None)
                janaf_rows.append(l0_row)
                l0_pred = pd.DataFrame(
                    {
                        "molecule": tr_df["molecule"],
                        "T/K": tr_df["T/K"],
                        "target": tgt,
                        "y_true": tr_df[tgt].to_numpy(float),
                        "y_pred": tr_df[b_col].to_numpy(float),
                    }
                )
                diag_rows.append(janaf_diagnostics(l0_pred, even_hs_mols, odd_mols, cfg_name, tgt, "L0"))

            for model in MODELS:
                ck = (use_shell, use_lng0, b_col, tgt, model)
                if ck not in janaf_cache:
                    oof_parts = []
                    for tr_idx, te_idx in folds:
                        fold_tr = tr_df.iloc[tr_idx].reset_index(drop=True)
                        fold_te = tr_df.iloc[te_idx].reset_index(drop=True)
                        fill_f = feature_builder.train_fill(fold_tr, np.arange(len(fold_tr)))
                        Xf_tr = build_feature_frame(fold_tr, fill_f, use_shell=use_shell, use_lng0=use_lng0)
                        Xf_te = build_feature_frame(fold_te, fill_f, use_shell=use_shell, use_lng0=use_lng0)
                        oof_parts.append(
                            fit_predict_with_matrices(
                                fold_tr, fold_te, Xf_tr, Xf_te, tgt, model,
                                params_mode[(tgt, model)], b_col,
                            )
                        )
                    janaf_cache[ck] = pd.concat(oof_parts, ignore_index=True)

                oof_df = janaf_cache[ck]
                row = eval_block(
                    oof_df, tgt, model=model, family=model,
                    baseline_col=b_col, params=params_mode[(tgt, model)],
                )
                row["config"] = cfg_name
                row["n_features"] = n_feat
                row["is_prespecified"] = (model == prespec_family[tgt])
                janaf_rows.append(row)
                diag_rows.append(
                    janaf_diagnostics(oof_df, even_hs_mols, odd_mols, cfg_name, tgt, SHORT[model])
                )
                print(
                    f"[JANAF 5-fold {cfg_name}] {tgt:<12s} {SHORT[model]:<3s} "
                    f"RMSE={row['rmse']:.3f} [{row['rmse_ci_lo']:.3f},{row['rmse_ci_hi']:.3f}]",
                    flush=True,
                )

    janaf_df = pd.DataFrame(janaf_rows)
    janaf_df.to_csv(OUT / "breakthrough_control_janaf_5fold.csv", index=False, encoding="utf-8-sig")

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT / "breakthrough_control_diagnostics.csv", index=False, encoding="utf-8-sig")

    # ---------- 3) Write concise markdown report ----------
    lines = [
        "# 表 S18 电子基态简并度与周期表壳层扩展实验",
        "",
        "固定采用 JANAF 5×5 嵌套 CV 各家族 25 折众数超参，在 JANAF-159 五折整分子分组 CV 与 Burcat-40 零重拟合外部验证上比较五档输入。A–C 在 23 维上改变简并度，D 在 B 上加四项壳层特征（27 维），E 在 D 上采用查表基线并增加简并度对数（28 维）。各档保留解离能，生成量属于敏感性结果。表 5 的七项目标另用 21 维，来源为 ../controlled_review/external_summary.csv。",
        "",
        "## 1. Burcat-40 跨库关键目标对照（预选模型 † 与 L0 解析基线）",
        "",
        "| 配置 | 特征维数 | $S^\\circ$ L0 | $S^\\circ$ 预选(HGB†) | $S^\\circ$ RF | $\\Phi$ L0 | $\\Phi$ 预选(HGB†) | $C_p$ 预选(RF†) | $\\Delta_f H$ 预选(XGB†) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_name, _, _, _ in CONFIGS:
        sub = bur_df[bur_df["config"] == cfg_name]
        def _val(tgt, m):
            r = sub[(sub["target"] == tgt) & (sub["model"] == m)].iloc[0]
            return f"{r['rmse']:.3f}"
        n_f = int(sub[sub["model"] == "random_forest"]["n_features"].iloc[0])
        lines.append(
            f"| `{cfg_name}` | {n_f} | {_val('S','L0_baseline')} | {_val('S','gradient_boosting')} | "
            f"{_val('S','random_forest')} | {_val('-[G-H(Tr)]/T','L0_baseline')} | "
            f"{_val('-[G-H(Tr)]/T','gradient_boosting')} | {_val('Cp','random_forest')} | {_val('fH','xgboost')} |"
        )

    lines.extend([
        "",
        "## 2. 含 Ge 分子熵误差与 C2O 偶数电子三重态诊断（Burcat-40）",
        "",
        "| 配置 | $S^\\circ$ Ge3 max\\|err\\| (HGB†) | $S^\\circ$ Ge3 max\\|err\\| (RF) | $S^\\circ$ C2O RMSE (HGB†) | $S^\\circ$ 37同元素中位 (RF) | $C_p$ 五物种 RMSE (RF†) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    bdiag = diag_df[diag_df["dataset"] == "Burcat-40"]
    for cfg_name, _, _, _ in CONFIGS:
        sub = bdiag[bdiag["config"] == cfg_name]
        def _d(tgt, m, col):
            return float(sub[(sub["target"] == tgt) & (sub["model"] == m)][col].iloc[0])
        lines.append(
            f"| `{cfg_name}` | {_d('S','HGB','ge3_max_abs_err'):.3f} | {_d('S','RF','ge3_max_abs_err'):.3f} | "
            f"{_d('S','HGB','c2o_rmse'):.3f} | {_d('S','RF','same37_mol_median_rmse'):.3f} | "
            f"{_d('Cp','RF','high_exc5_rmse'):.3f} |"
        )

    (OUT / "report_breakthrough_control.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
