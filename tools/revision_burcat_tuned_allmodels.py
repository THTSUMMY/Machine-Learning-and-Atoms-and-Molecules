#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Burcat-40：全部四类学习器 × 各自 25 折嵌套 best_params 众数的零重拟合验证。

对每个目标、每个模型族，从 outputs_split3/nested_cv/nested_cv_folds.csv 取该族
25 折逐折 best_params 的众数；在 159 个 JANAF 全训分子上重拟合，在 Burcat-40
零重拟合推理。分别计算 RRHO 残差基线（burcat40_tuned_allmodels.csv）与
g0_par 残差基线（burcat40_tuned_allmodels_g0par.csv），均含 1000 次分子聚类
bootstrap 95% CI 与 L0 基线误差。另写合并表/对照 md 供正文表 5 / 支持信息表 S18（23 维曲线主表及全模型对比）使用。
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

from triatomic_thermo import config as C, feature_builder, nested_cv, statistical_thermo  # noqa: E402
from revision_burcat_tuned import (  # noqa: E402 复用已核验的评测/拟合实现
    EXT_CSV, G0PAR_BASELINE, MODELS, NESTED_FOLDS, OUT, SEED, SHORT, TARGETS,
    eval_block, fit_predict_group,
)


def mode_params():
    f = pd.read_csv(NESTED_FOLDS)
    out = {}
    for tgt in TARGETS:
        for model in MODELS:
            g = f[(f["target"] == tgt) & (f["model"] == model)]
            vc = g["best_params"].value_counts()
            pstr = vc.index[0]
            out[(tgt, model)] = (json.loads(pstr), int(vc.iloc[0]), int(vc.sum()))
    return out


def main():
    t0 = time.perf_counter()
    train_raw = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    ext_raw = pd.read_csv(EXT_CSV, encoding="utf-8-sig")
    tr_df = statistical_thermo.build_physics_features(train_raw)
    te_df = statistical_thermo.build_physics_features(ext_raw)
    fill = feature_builder.train_fill(tr_df, np.arange(len(tr_df)))
    params_mode = mode_params()

    nested = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "nested_cv_summary.csv")
    janaf_nested = (nested[nested["model"] == "nested_selected"]
                    .set_index("target")["rmse_pooled"].to_dict())

    all_rows, all_preds = [], []
    for variant, baseline_map in (("rrho", C.RESIDUAL_BASELINE), ("g0par", G0PAR_BASELINE)):
        rows, preds = [], []
        for tgt in TARGETS:
            b_col = baseline_map.get(tgt)
            for model in MODELS:
                par, n_mode, n_folds = params_mode[(tgt, model)]
                pred = fit_predict_group(tr_df, te_df, tgt, model, par, b_col, fill)
                row = eval_block(pred, tgt, model=model, family=model,
                                 baseline_col=b_col, params=par)
                row["variant"] = variant
                row["tuned_params_mode_count"] = n_mode
                row["tuned_params_n_folds"] = n_folds
                row["janaf_nested_rmse"] = float(janaf_nested[tgt])
                row["ratio_burcat_over_janaf"] = row["rmse"] / float(janaf_nested[tgt])
                if b_col:
                    b_ext = te_df[b_col].to_numpy(float)
                    y_ext = te_df[tgt].to_numpy(float)
                    ok = np.isfinite(b_ext) & np.isfinite(y_ext)
                    row["l0_rmse"] = float(np.sqrt(np.mean((b_ext[ok] - y_ext[ok]) ** 2)))
                else:
                    row["l0_rmse"] = np.nan
                rows.append(row)
                pred = pred.copy()
                pred["variant"] = variant
                pred["model"] = model
                preds.append(pred)
                print(f"[{variant}] {tgt:<14s} {model:<18s} rmse={row['rmse']:.3f} "
                      f"ci=[{row['rmse_ci_lo']:.3f},{row['rmse_ci_hi']:.3f}] "
                      f"params_mode={n_mode}/{n_folds}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"burcat40_tuned_allmodels{'' if variant == 'rrho' else '_g0par'}.csv",
                  index=False, encoding="utf-8-sig")
        pd.concat(preds, ignore_index=True).to_csv(
            OUT / f"burcat40_predictions_tuned_allmodels{'' if variant == 'rrho' else '_g0par'}.csv",
            index=False, encoding="utf-8-sig")
        all_rows.extend(rows)
        all_preds.extend(preds)

    both = pd.DataFrame(all_rows)
    both.to_csv(OUT / "burcat40_tuned_allmodels_both.csv", index=False, encoding="utf-8-sig")

    # 与现有 pooled-best / tuned-mode 预选族对照
    comp_files = [OUT / "burcat40_tuned_summary.csv", OUT / "burcat40_tuned_pooled_summary.csv"]
    comp = []
    for tgt in TARGETS:
        r = both[(both.target == tgt) & (both.variant == "rrho")].sort_values("rmse").iloc[0]
        g = both[(both.target == tgt) & (both.variant == "g0par")].sort_values("rmse").iloc[0]
        row = dict(target=tgt,
                   tuned_allmodels_best_rrho_model=SHORT[r["model"]],
                   tuned_allmodels_best_rrho_rmse=float(r["rmse"]),
                   tuned_allmodels_best_g0par_model=SHORT[g["model"]],
                   tuned_allmodels_best_g0par_rmse=float(g["rmse"]))
        for fn, pref in ((comp_files[0], "prefamily_mode"), (comp_files[1], "prefamily_pooled")):
            if fn.exists():
                d = pd.read_csv(fn, encoding="utf-8-sig")
                d = d[d.target == tgt]
                if len(d):
                    x = d.iloc[0]
                    row[f"{pref}_model"] = SHORT.get(x["family"], x["family"])
                    row[f"{pref}_rmse"] = float(x["rmse"])
        comp.append(row)
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(OUT / "burcat40_tuned_allmodels_vs_prefamily.csv", index=False, encoding="utf-8-sig")

    # Markdown 供正文表 5 / 支持信息表 S18 查验（每目标 4 模型 × 两种基线，RMSE [95%CI]）
    lines = ["# 正文表 5 / 支持信息表 S18 候选项：Burcat-40 外部验证四类学习器 × 25 折嵌套最优超参（零重拟合，23D 口径）\n",
             "每模型取该族 25 折（内层 3 折分组 × 30 组不截断）逐折 best_params 众数，在 159 个全训分子上重拟合，Burcat-40 零重拟合推理；",
             "1000 次分子聚类 bootstrap 95% CI。rrho=RRHO 残差基线，g0par=宇称校正 g0_par 残差基线。",
             "注：三项生成量（fH/fG/logKf）无 `{D0, De}` 泄漏的 **21 维主口径** 见 `burcat40_formation_no_d0de.csv`（正文表 5 / 支持信息表 S17，XGB†: fH=217.0, fG=211.2, lgKf=16.28）；按配方分层（★1）见 `burcat40_source_stratified.csv`；完整叙述见 [report_external_burcat40.md](report_external_burcat40.md)。\n",
             "| 目标 | 模型 | RRHO RMSE [95%CI] | g0_par RMSE [95%CI] | L0 rrho | L0 g0par |",
             "|---|---|---|---|---|---|"]
    for tgt in TARGETS:
        for model in MODELS:
            rr = both[(both.target == tgt) & (both.model == model) & (both.variant == "rrho")].iloc[0]
            gg = both[(both.target == tgt) & (both.model == model) & (both.variant == "g0par")].iloc[0]
            lines.append(f"| {tgt} | {SHORT[model]} | {rr.rmse:.3f} [{rr.rmse_ci_lo:.3f}, {rr.rmse_ci_hi:.3f}] | "
                         f"{gg.rmse:.3f} [{gg.rmse_ci_lo:.3f}, {gg.rmse_ci_hi:.3f}] | "
                         f"{rr.l0_rmse:.3f} | {gg.l0_rmse:.3f} |")
    (OUT / "burcat40_table11_tuned_allmodels.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== best per target (RRHO) ===")
    print(both[both.variant == "rrho"].sort_values(["target", "rmse"]).groupby("target").head(1)
          [["target", "model", "rmse", "r2"]].round(3).to_string(index=False))
    print("\n=== best per target (g0par) ===")
    print(both[both.variant == "g0par"].sort_values(["target", "rmse"]).groupby("target").head(1)
          [["target", "model", "rmse", "r2"]].round(3).to_string(index=False))
    print(f"\nDone in {time.perf_counter()-t0:.1f}s → {OUT}")


if __name__ == "__main__":
    main()
