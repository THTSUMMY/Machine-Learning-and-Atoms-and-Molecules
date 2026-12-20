# -*- coding: utf-8 -*-
"""
主流程统一 CLI（23 维统一口径，四条解析曲线统一闭式 RRHO Δ-ML）。

核心正式阶段（均落盘至 ``outputs_split3/``）：
    python run_pipeline.py data               # 数据清洗、闭式 RRHO 基线与逐分子审计
    python run_pipeline.py split3             # 两套三段划分（30 组确定性随机搜索）
    python run_pipeline.py baselines          # 闭式 RRHO / 元素锚 / NASA-7 物理基线
    python run_pipeline.py diagnostics        # 温度 / 化学族 / 元素 / 逐分子误差诊断
    python run_pipeline.py uq                 # 同模型分裂保形校准、分布外评分与风险—覆盖
    python run_pipeline.py nested_cv          # 5×5 重复分组嵌套交叉验证、四协议、LOFO/LOEO 与 CV+
    python run_pipeline.py public_benchmarks  # 18 组方法对标、特征关联消融、五模式注入消融与敏感性分解
    python run_pipeline.py causal_invariance  # 跨段条件斜率稳定性（161 单元可判/不可判地图）
    python run_pipeline.py causal_counterfactual  # 结构扰动与通道分解
    python run_pipeline.py causal_robustness  # 稳健性审计
    python run_pipeline.py mtl                # 3 种子多任务前馈网络原型
    python run_pipeline.py benchmark          # 三段划分基准摘要
    python run_pipeline.py integrate          # 汇总生成 report_integrated.md 与目录索引

所有阶段幂等：中间产物已存在时默认跳过，传入 ``--force`` 可强制重算。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (ablation, config as C, data_authenticity,  # noqa: E402
                              data_loader, descriptor_contrib,
                              downstream_eval, evaluator, feature_builder,
                              interpreter, model_zoo, pruning, residual,
                              statistical_thermo, strata, trainer,
                              weighted)
from triatomic_thermo import plotting as P                          # noqa: E402
from triatomic_thermo.data_splitter import (describe_split,          # noqa: E402
                                            describe_three_way,
                                            fold_molecules, group_kfold,
                                            molecule_holdout_three_way,
                                            molecule_split_table,
                                            random_holdout,
                                            temperature_train_val_test)

LOG_PATH = C.OUT_SPLIT3 / "pipeline_log.txt"


# ------------------------------------------------------------------ 工具
class Tee:
    """同时写终端与日志文件。"""

    def __init__(self, path: Path):
        self.fh = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str = "") -> None:
        print(msg)
        self.fh.write(str(msg).replace(str(ROOT), ".") + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()


def _done(path: Path, force: bool) -> bool:
    """产物存在且不强制重算 → 跳过。"""
    return path.exists() and not force


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    from triatomic_thermo.statistical_thermo import build_physics_features
    return build_physics_features(df)


# ------------------------------------------------------------------ 阶段 1
def stage_data(force: bool = False) -> pd.DataFrame:
    """读取 + 体检 + 清洗 + 解析特征。"""
    log("=" * 78)
    log("[1/7] 数据读取与清洗")
    log("=" * 78)

    if _done(C.CLEAN_CSV, force):
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
        log(f"  复用缓存 {C.CLEAN_CSV.name}：{len(df)} 行 / "
            f"{df['molecule'].nunique()} 分子")
    else:
        raw = data_loader.load_raw()
        audit = data_loader.audit(raw)
        cleaned, clog = data_loader.clean(raw)
        df = _clean_frame(cleaned)
        df.to_csv(C.CLEAN_CSV, index=False, encoding="utf-8-sig")
        audit.to_csv(C.METRIC_DIR / "data_audit.csv", index=False,
                     encoding="utf-8-sig")
        clog.to_csv(C.METRIC_DIR / "data_clean_log.csv", index=False,
                    encoding="utf-8-sig")
        log(audit.to_string(index=False))
        log("")
        log(clog.to_string(index=False))
        log(f"\n  清洗后：{len(df)} 行 / {df['molecule'].nunique()} 分子 / "
            f"{df['T/K'].nunique()} 个温度点")

    # 目标概括、分子清单、解析参考与逐分子整理溯源审计表（M2/M3）
    data_loader.target_summary(df).to_csv(
        C.METRIC_DIR / "target_summary.csv", index=False, encoding="utf-8-sig")
    data_loader.molecule_table(df).to_csv(
        C.METRIC_DIR / "molecule_table.csv", index=False, encoding="utf-8-sig")
    data_loader.curation_audit_table(df).to_csv(
        C.METRIC_DIR / "curation_audit_table.csv", index=False, encoding="utf-8-sig")
    statistical_thermo.diagnostic_table(df).to_csv(
        C.METRIC_DIR / "analytic_reference.csv", index=False,
        encoding="utf-8-sig")

    X, cols = feature_builder.build_matrix(df)
    feature_builder.feature_meta(cols).to_csv(
        C.METRIC_DIR / "feature_list.csv", index=False, encoding="utf-8-sig")
    feature_builder.missing_report(df).to_csv(
        C.METRIC_DIR / "feature_missing.csv", index=False, encoding="utf-8-sig")
    log(f"  特征矩阵：{X.shape[0]} × {X.shape[1]}"
        f"（仅原始光谱常数 {len(C.RAW_SPECTRAL_COLUMNS)} 列；"
        f"解析派生量 {len(C.PHYSICS_FEATURES)} 列只作残差基线，不进特征）")

    diag = statistical_thermo.diagnostic_table(df)
    log("  解析近似（谐振子–刚性转子）对实测的还原能力：")
    for _, r in diag.iterrows():
        log(f"    {r['target']:>4s}  R²={r['r2']:+.4f}  MAE={r['mae']:.3f}  "
            f"偏差={r['bias']:+.3f} {r['unit']}")

    # ---- 数据真实性核查（11 张 CSV 到 outputs/metrics/authenticity_*.csv）
    # 不做缓存：全部检查都是逐行算术，耗时 < 1 s，永远与当前清洗表同步。
    log("")
    log("  数据真实性核查（详见 docs/data_audit.md）：")
    auth = data_authenticity.run(df)
    for _, r in auth["authenticity_summary"].iterrows():
        log(f"    [{r['verdict']:>2s}] {r['check']}：{r['detail']}")
    return df


# ------------------------------------------------------------------ 阶段 2
def stage_train(force: bool = False) -> tuple:
    """随机划分（插值口径）训练。"""
    log("")
    log("=" * 78)
    log("[2/7] 随机 8:2 划分训练（分子内插值）")
    log("=" * 78)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)

    tr, te = random_holdout(len(df))
    info = describe_split(df, tr, te)
    log(f"  训练 {info['n_train']} 行 / 测试 {info['n_test']} 行；"
        f"测试集含 {info['n_mol_test']} 个分子、{info['test_T_unique']} 个温度档")
    log(f"  分子重叠 {info['n_mol_overlap']} / {df['molecule'].nunique()} "
        f"→ 同一分子的温度点两侧都有，这是插值口径")
    log("")

    metrics_path = C.METRIC_DIR / "metrics_random_split.csv"
    if _done(metrics_path, force):
        log(f"  复用 {metrics_path.name}")
        metrics = pd.read_csv(metrics_path)
        preds = pd.read_csv(C.PRED_DIR / "predictions_test_random_split.csv")
    else:
        metrics, preds, fitted = trainer.run_benchmark(
            df, X, cols, protocol="random", verbose=True, logger=log)
        metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
        trainer.save_predictions(preds)
        best = trainer.save_best_models(metrics, fitted)
        best.to_csv(C.METRIC_DIR / "best_models.csv", index=False,
                    encoding="utf-8-sig")
        full = trainer.predict_full_table(df, X, metrics, fitted)
        log(f"\n  已保存 {len(best)} 个最优模型到 models/；"
            f"全表预测 {len(full)} 行 → predictions_full_table.csv")
        _save_curve_predictions(df, X, fitted, te)

    # ---- 重复随机划分：回答「两个模型差 0.03 算不算真差」
    # 只跑三个树模型。GPR 是 O(n³)、MLP 要训练多轮，重复 10 次的边际信息
    # 很少而代价很高，且两者在单次划分里的表现已在主结果中体现。
    rep_path = C.METRIC_DIR / "repeat_random_split.csv"
    if _done(rep_path, force):
        log(f"  复用 {rep_path.name}")
    else:
        rep_models = ["random_forest", "gradient_boosting", "xgboost"]
        log(f"\n  重复随机划分 {C.N_REPEATS} 次 × {len(rep_models)} 个模型"
            f" × {len(C.TARGET_ORDER)} 个目标 …")
        rep = trainer.repeat_random(df, X, rep_models, C.TARGET_ORDER,
                                    C.N_REPEATS, verbose=True, logger=log)
        rep.to_csv(rep_path, index=False, encoding="utf-8-sig")
        log(f"  已保存 {rep_path.name}（{len(rep)} 行）")

    log("")
    piv = metrics.pivot_table(index="target", columns="model", values="r2")
    piv = piv.reindex([t for t in C.TARGET_ORDER if t in piv.index])
    log("  测试集 R²：")
    log(piv.round(3).to_string())
    return metrics, preds


def _save_curve_predictions(df: pd.DataFrame, X: pd.DataFrame,
                            fitted: dict, test_idx: np.ndarray) -> None:
    """对全部温度点做预测，供温度曲线图使用。

    训练段的预测偏乐观，因此额外记 ``in_test`` 标记，作图时用空心标记
    单独点出"没见过的温度"。
    """
    in_test = np.zeros(len(df), bool)
    in_test[test_idx] = True
    # 温度曲线是"描述性"产物（含训练行，不参与评分），填补用全表中位数即可；
    # 评估口径的填补一律在 trainer 里按训练行算。
    Xf = X.fillna(feature_builder.train_fill(df, np.arange(len(df))))
    rows = []
    all_idx = np.arange(len(df))
    for key, est in fitted.items():
        # 随机口径的键是 (模型, 目标)；分组口径是 (模型, 目标, 折号)。
        # 这里两者都取前两位 —— 分组口径不会走到这个函数，但万一误用也不报错。
        model, target = key[0], key[1]
        # 残差目标要喂载体列 b（估计器内部会 drop，模型看不到）
        Xc = residual.attach_baseline(df, Xf, all_idx,
                                      C.RESIDUAL_BASELINE.get(target))
        p = np.asarray(est.predict(Xc), float)
        rows.append(pd.DataFrame({
            "target": target, "model": model,
            "molecule": df["molecule"].to_numpy(),
            "T/K": df["T/K"].to_numpy(float),
            "y_true": df[target].to_numpy(float),
            "y_pred": p, "in_test": in_test,
        }))
    curve = pd.concat(rows, ignore_index=True)
    curve.to_csv(C.PRED_DIR / "predictions_curve_all.csv", index=False,
                 encoding="utf-8-sig")


# ------------------------------------------------------------------ 阶段 3
def stage_group(force: bool = False, with_importance: bool = True,
                with_figures: bool = True,
                with_report: bool = True) -> pd.DataFrame:
    """分子分组口径（整分子留出）的**完整并行产物**，全部落在 outputs_group/。

    与随机口径的关系
    ----------------
    只共享 ``data/`` 与同一份特征矩阵；指标、预测、模型、图、报告各自一套。
    随机口径的 ``outputs/`` 不会被这里覆盖 —— 唯一的例外是
    ``outputs/metrics/metrics_group_kfold.csv``（对照副本，供插值报告第 5 章读）。

    三个开关用于分步执行：``stage_control`` 只要指标，``group`` 要全套。
    """
    log("")
    log("=" * 78)
    log("[3/7] 分子分组 5 折（整分子留出）→ outputs_group/")
    log("=" * 78)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)

    mpath = C.METRIC_DIR_G / "metrics_group_kfold.csv"
    ppath = C.PRED_DIR_G / "predictions_group_oof.csv"
    ipath = C.METRIC_DIR_G / "feature_importance_all.csv"
    pooled_path = C.METRIC_DIR_G / "metrics_group_pooled.csv"
    curve_path = C.PRED_DIR_G / "predictions_curve_group.csv"

    metrics = preds = pooled = fitted = fold_tab = None
    cached = _done(mpath, force) and _done(ppath, force)
    need_imp = with_importance and not _done(ipath, force)
    # 需要重训的两种情况：主结果没缓存，或者要算重要性但手上没有各折模型
    need_train = (not cached) or need_imp

    if cached:
        # 缓存可能包含已被剔除的 (目标, 模型)，统一在入口滤掉，
        # 保证「复用缓存」与「重训」两条路径得到同一份口径。
        metrics = pruning.drop(pd.read_csv(mpath))
        preds = pruning.drop(pd.read_csv(ppath))
        pooled = (pruning.drop(pd.read_csv(pooled_path)) if pooled_path.exists()
                  else evaluator.pooled_by_target_model(preds))
        log(f"  复用 {mpath.name} / {ppath.name}")

    if need_train:
        t0 = time.perf_counter()
        metrics, preds, fitted = trainer.run_benchmark(
            df, X, cols, protocol="group", keep_folds=True, logger=log)
        pooled = evaluator.pooled_by_target_model(preds)

        metrics.to_csv(mpath, index=False, encoding="utf-8-sig")
        # 对照副本 —— 插值报告第 5 章要读它，两套报告因此都能独立打开
        metrics.to_csv(C.METRIC_DIR / "metrics_group_kfold.csv", index=False,
                       encoding="utf-8-sig")
        pooled.to_csv(pooled_path, index=False, encoding="utf-8-sig")
        trainer.save_predictions(preds, ppath)

        # 分组口径没有"训练段预测"：每行只被它所属折的模型预测一次，
        # 因此整份 OOF 预测可以直接当温度曲线的数据源（全部是未见样本）。
        curve = preds.assign(in_test=True)[
            ["target", "model", "molecule", "T/K", "y_true", "y_pred", "in_test"]]
        curve.to_csv(curve_path, index=False, encoding="utf-8-sig")

        fold_tab = fold_molecules(df["molecule"].to_numpy())
        fold_tab.to_csv(C.METRIC_DIR_G / "group_folds.csv", index=False,
                        encoding="utf-8-sig")
        best = trainer.save_best_models(metrics, fitted, protocol="group",
                                        model_dir=C.MODEL_DIR_G)
        best.to_csv(C.METRIC_DIR_G / "best_models.csv", index=False,
                    encoding="utf-8-sig")
        log(f"\n  训练完成 {time.perf_counter() - t0:.1f} s；"
            f"每目标代表模型 {len(best)} 个；拼接指标已另存")

    if need_imp:
        t0 = time.perf_counter()
        splits = list(group_kfold(df["molecule"].to_numpy()))
        y_by_target = {t: df[t].to_numpy(float) for t in C.TARGET_ORDER}
        imp = interpreter.permutation_importance_folds(
            fitted, X, y_by_target, splits,
            molecules=df["molecule"].to_numpy(),   # 按目标有效行重建同一套折
            df=df, columns=cols)                   # 载体列只为残差基线服务
        imp.to_csv(ipath, index=False, encoding="utf-8-sig")
        log(f"  按折置换重要性完成：{len(imp)} 行，"
            f"{time.perf_counter() - t0:.1f} s")

    # 每个目标单独存一份，文件名与随机口径一致（便于按目标取用）
    if ipath.exists():
        imp_all = pd.read_csv(ipath, encoding="utf-8-sig")
        for target in C.TARGET_ORDER:
            sub = imp_all[imp_all["target"] == target]
            sub.to_csv(C.METRIC_DIR_G / f"feature_importance_"
                       f"{C.TARGETS[target]['short']}.csv",
                       index=False, encoding="utf-8-sig")

    # ---- 图：与随机口径同一套函数，只切换输出根与文案
    made: list[str] = []
    if with_figures:
        if not ipath.exists():
            log("  [警告] 缺分组重要性表，重要性图将跳过；"
                "先跑 python run_pipeline.py group")
        imp = (pruning.drop(pd.read_csv(ipath)) if ipath.exists()
               else pd.DataFrame(columns=["target", "model", "feature",
                                          "importance"]))
        curve = (pruning.drop(pd.read_csv(curve_path)) if curve_path.exists()
                 else preds.assign(in_test=True))
        rand_path = C.METRIC_DIR / "metrics_random_split.csv"
        rand = (pruning.drop(pd.read_csv(rand_path))
                if rand_path.exists() else None)

        def _analytic(target: str):
            """分组口径下全部行都是留出样本，解析量在同一批行上比。"""
            if target not in ("S", "Cp"):
                return None
            col = "s_harmonic" if target == "S" else "cp_harmonic"
            return pd.DataFrame({"y_true": df[target].to_numpy(float),
                                 "y_pred": df[col].to_numpy(float)})

        with P.use_output(C.FIG_DIR_G, "group"):
            made += P.plot_dataset.fig_dataset_overview(df)
            made += P.plot_distribution.fig_all_target_distributions(df)
            made += P.plot_dataset.fig_split_protocol_group(df, fold_tab)
            made += P.plot_dataset.fig_spectral_target_corr(df)
            made += P.plot_model_comparison.fig_model_target_heatmap(pooled)
            if rand is not None:
                made += P.plot_model_comparison.fig_protocol_comparison(
                    rand, metrics)
            made += P.plot_feature_importance.fig_feature_contribution_overview(imp)
            made += P.plot_model_comparison.fig_fold_stability(preds)
            made += _draw_target_figures(df, preds, pooled, curve, imp,
                                         analytic_for=_analytic)
        log(f"\n  共输出 {len(made)} 个文件（PNG + PDF）到 "
            f"{C.FIG_DIR_G.name}/")

    if with_report:
        from triatomic_thermo import report_group
        report_group.build()
        log(f"  → {C.REPORT_MD_G}")

    return metrics


def stage_control(force: bool = False) -> pd.DataFrame:
    """分组口径速览：只算指标，供插值报告第 5 章做对照。

    完整产物（模型 / 按折重要性 / 92 张图 / report_group.md）请单独跑
    ``python run_pipeline.py group``。两者共享同一份缓存，不会重复训练。
    """
    g = stage_group(force=force, with_importance=False,
                    with_figures=False, with_report=False)
    best = (g.sort_values("r2", ascending=False)
            .drop_duplicates("target")[["target", "model", "r2", "rmse"]])
    log("\n  分组口径下各目标最优模型（折均）：")
    log(best.round(3).to_string(index=False))
    return g


# ------------------------------------------------------------------ 阶段 4
def stage_importance(force: bool = False) -> pd.DataFrame:
    """置换重要性：5 模型 × 7 目标。"""
    log("")
    log("=" * 78)
    log("[4/7] 描述符贡献（置换重要性，测试集）")
    log("=" * 78)

    out_path = C.METRIC_DIR / "feature_importance_all.csv"
    if _done(out_path, force):
        log(f"  复用 {out_path.name}")
        return pd.read_csv(out_path)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)
    tr, te = random_holdout(len(df))
    fill = feature_builder.train_fill(df, tr)
    Xtr, Xte = X.iloc[tr].fillna(fill), X.iloc[te].fillna(fill)

    rows = []
    for target in C.TARGET_ORDER:
        y = df[target].to_numpy(float)
        # 与主训练同一套逐目标残差配置，否则重要性图对应的是另一个模型
        b_col = C.RESIDUAL_BASELINE.get(target)
        # 载体列只为让 ResidualRegressor 能取到 b；置换只作用于真实特征列，
        # 否则"打乱 cp_harmonic"会伪装成巨型重要性，而模型根本没看这一列。
        A = residual.attach_baseline(df, Xtr, tr, b_col)
        B = residual.attach_baseline(df, Xte, te, b_col)
        for name in pruning.active_models(target, model_zoo.available()):
            est = model_zoo.make(name, residual.model_n_features(A, b_col))
            if b_col:
                est = residual.ResidualRegressor(est, b_col)
            est.fit(A, y[tr])
            tab = interpreter.permutation_importance(
                est, B, y[te], n_repeats=4, max_rows=260, columns=cols)
            tab["target"] = target
            tab["model"] = name
            rows.append(tab)
            top = tab.head(3)
            log(f"    {target:>13s} | {name:<18s} top3: "
                + ", ".join(f"{r['feature']}({r['importance']:+.3f})"
                            for _, r in top.iterrows()))

    imp = pd.concat(rows, ignore_index=True)
    imp.to_csv(out_path, index=False, encoding="utf-8-sig")

    # 每个目标单独存一份，便于按文件夹取用
    for target in C.TARGET_ORDER:
        short = C.TARGETS[target]["short"]
        sub = imp[imp["target"] == target]
        sub.to_csv(C.METRIC_DIR / f"feature_importance_{short}.csv",
                   index=False, encoding="utf-8-sig")
    return imp


# ------------------------------------------------------------------ 阶段 5
def _draw_target_figures(df: pd.DataFrame, preds: pd.DataFrame,
                         metrics: pd.DataFrame, curve: pd.DataFrame,
                         imp: pd.DataFrame, analytic_for=None,
                         label: str = "") -> list:
    """每个目标一个文件夹的 8 类图（12 个文件）。

    随机口径与分组口径共用这一份实现 —— 两套图的版式、编号、文件名因此
    天然一致，差异只来自传入的预测/指标与 ``plot_style`` 的当前口径文案。

    ``analytic_for(target)`` 返回解析近似的 (y_true, y_pred) 表或 None；
    传 None 表示该口径不画解析对照（第六格退回残差诊断）。
    """
    made: list[str] = []
    for target in C.TARGET_ORDER:
        info = C.TARGETS[target]
        sub = preds[preds["target"] == target]
        mt = metrics[metrics["target"] == target].set_index("model")
        if mt.index.has_duplicates:                 # 防御：一份指标表只能一行一模型
            mt = mt[~mt.index.duplicated()]

        an_ref = analytic_for(target) if analytic_for else None
        made += P.plot_parity.fig_parity_grid(sub, target, metrics,
                                              analytic=an_ref)
        for model in dict.fromkeys(sub["model"]):
            if model not in mt.index:
                continue
            made += P.plot_parity.fig_parity_single(
                sub, target, model, mt.loc[model].to_dict())
        made += P.plot_parity.fig_residual_hist(sub, target)
        made += P.plot_model_comparison.fig_target_model_comparison(
            metrics, target)
        made += P.plot_temperature_curve.fig_temperature_curves(curve, target)
        made += P.plot_temperature_curve.fig_error_vs_temperature(sub, target)
        made += P.plot_distribution.fig_target_distribution(df, target)
        made += P.plot_feature_importance.fig_feature_contribution(imp, target)
        log(f"    {info['folder']:<24s} 完成{label}")
    return made


def stage_figures() -> None:
    """重画随机口径的全部图（只读已落盘的结果，不训练）。

    本阶段天生"总是重算"：它的产物就是图，没有可复用的中间结果。
    因此不接 ``force`` 参数，否则会出现"传了 force 却和没传一样"的误导。
    """
    log("")
    log("=" * 78)
    log("[5/7] 绘图（随机口径）")
    log("=" * 78)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    # 逐目标剔弱：指标/预测/重要性都过一遍，否则缓存里被剔的模型会重新混入
    metrics = pruning.drop(pd.read_csv(C.METRIC_DIR / "metrics_random_split.csv"))
    preds = pruning.drop(
        pd.read_csv(C.PRED_DIR / "predictions_test_random_split.csv"))
    group = pruning.drop(pd.read_csv(C.METRIC_DIR / "metrics_group_kfold.csv"))
    imp = pruning.drop(pd.read_csv(C.METRIC_DIR / "feature_importance_all.csv"))
    curve = pruning.drop(pd.read_csv(C.PRED_DIR / "predictions_curve_all.csv"))

    P.setup()

    # S 与 Cp 有零训练的解析近似，填进第六格作对照（只在测试行上比，n 与其他格一致）
    _tr, _te = random_holdout(len(df))

    def _analytic(target: str):
        if target not in ("S", "Cp"):
            return None
        col = "s_harmonic" if target == "S" else "cp_harmonic"
        return pd.DataFrame({"y_true": df[target].to_numpy(float)[_te],
                             "y_pred": df[col].to_numpy(float)[_te]})

    with P.use_output(C.FIG_DIR, "random"):
        made: list[str] = []
        # ---- 00 总览
        made += P.plot_dataset.fig_dataset_overview(df)
        made += P.plot_distribution.fig_all_target_distributions(df)
        made += P.plot_dataset.fig_split_protocol(df)
        made += P.plot_dataset.fig_spectral_target_corr(df)
        made += P.plot_model_comparison.fig_model_target_heatmap(metrics)
        made += P.plot_model_comparison.fig_protocol_comparison(metrics, group)
        made += P.plot_feature_importance.fig_feature_contribution_overview(imp)

        rep_path = C.METRIC_DIR / "repeat_random_split.csv"
        if rep_path.exists():
            made += P.plot_model_comparison.fig_repeat_stability(
                pd.read_csv(rep_path))

        made += _draw_target_figures(df, preds, metrics, curve, imp,
                                     analytic_for=_analytic)

    log(f"\n  共输出 {len(made)} 个文件（PNG + PDF 各一份）到 "
        f"{P.current_root().name}/")


# ------------------------------------------------------------------ 残差诊断
def stage_residual() -> None:
    """逐目标 L0 对照、SS 与负结果清单（只读已落盘的 metrics，不重训）。"""
    log("")
    log("=" * 78)
    log("[残差] 逐目标 L0 对照与负结果清单")
    log("=" * 78)

    sources = {"随机8:2": C.METRIC_DIR / "metrics_random_split.csv"}
    group_path = C.METRIC_DIR / "metrics_group_kfold.csv"
    if group_path.exists():
        g = pd.read_csv(group_path, encoding="utf-8-sig")
        if {"baseline_col", "skill_score"}.issubset(g.columns):
            sources["分组5折"] = group_path          # 正式产物优先
        else:
            probe = C.METRIC_DIR / "residual_group_probe.csv"
            if probe.exists():
                sources["分组5折·CpS探针"] = probe  # 精简对照，标注口径
            else:
                log("  [提示] 分组口径仍是已有产物；跑 control --force 或 "
                    "tools/probe_group_residual.py 生成分组对照")
    tables = {label: pd.read_csv(p, encoding="utf-8-sig")
              for label, p in sources.items() if p.exists()}
    if not tables:
        log("  [跳过] 没有可用的 metrics，先跑 train --force")
        return

    md = trainer.save_residual_report(tables, C.METRIC_DIR)
    if md is None:
        log("  [跳过] metrics 里没有残差列（已有产物），"
            "先跑 train --force / group --force 重训")
        return

    rep = pd.read_csv(C.METRIC_DIR / C.RESIDUAL_REPORT, encoding="utf-8-sig")
    log(rep.to_string(index=False))
    log("")
    log(md.read_text(encoding="utf-8"))
    log(f"  → {C.METRIC_DIR / C.RESIDUAL_REPORT}")
    log(f"  → {md}")


# ------------------------------------------------------------------ 下游一等评估
def stage_downstream() -> None:
    """把「整条 Cp(T) 曲线」而非逐点 R² 当作一等评估（只读，不重训）。

    数据源优先取分组口径的 OOF 预测（每行都是未见分子、全温度曲线都在），
    退回随机口径的全温度曲线（含训练行，会在报告里标注）。只用
    ``downstream_eval.CURVE_TARGETS`` 四个有恒等式联系的目标。
    """
    log("")
    log("=" * 78)
    log("[下游] 曲线重建 / 热力学一致性 / 拐点 / 物理机制分层")
    log("=" * 78)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    candidates = [
        (C.PRED_DIR_G / "predictions_group_oof.csv", "分组 5 折 OOF（整分子留出）"),
        (C.PRED_DIR / "predictions_curve_all.csv", "随机口径全温度曲线（含训练行）"),
    ]
    src = next(((p, lab) for p, lab in candidates if p.exists()), None)
    if src is None:
        log("  [跳过] 没有可用的逐点预测，先跑 group 或 train")
        return
    path, label = src
    pred = pruning.drop(pd.read_csv(path, encoding="utf-8-sig"))
    pred = pred[pred["target"].isin(downstream_eval.CURVE_TARGETS)]
    need = {"target", "model", "molecule", "T/K", "y_true", "y_pred"}
    if not need.issubset(pred.columns):
        log(f"  [跳过] {path.name} 缺列 {sorted(need - set(pred.columns))}")
        return
    log(f"  数据源：{path.name}（{label}），{len(pred)} 行")

    summary, per = downstream_eval.evaluate_downstream(
        pred, group_cols=["model"])
    st = strata.stratified_summary(per, df)

    for name, tab in (("downstream_summary.csv", summary),
                      ("downstream_per_molecule.csv", per),
                      ("downstream_strata.csv", st)):
        tab.to_csv(C.METRIC_DIR / name, index=False, encoding="utf-8-sig")
        log(f"  → {name}（{len(tab)} 行）")

    cols = [c for c in ("model", "curve_rmse_mean", "low_rmse_mean",
                        "high_rmse_mean", "mono_excess_rate_mean",
                        "inflect_dT_mean", "cp_dHdT_excess_mean",
                        "consistency_ok") if c in summary.columns]
    log("\n  下游汇总（曲线 RMSE / 分段 RMSE 均为原始量纲）：")
    log(summary[cols].round(3).to_string(index=False))
    log("\n  说明：一致性用「超出数值下限」判定；真值自身因非均匀温网微分"
        "与表值舍入已有约 0.6 J·mol⁻¹·K⁻¹ 的 Cp−dH/dT 残差。")


# ------------------------------------------------------------------ 描述符权重
def stage_weights() -> None:
    """描述符权重占比：两口径 × 7 目标 × 最优模型，落一张表 + 一张柱状图。"""
    log("")
    log("=" * 78)
    log("[权重] 描述符权重占比：随机 8:2 × 分组 5 折 × 7 目标")
    log("=" * 78)
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)
    log(f"  特征 {X.shape[1]} 列（{len(C.RAW_SPECTRAL_COLUMNS)} 光谱常数 + 温度）；"
        "最优模型取自各口径已落盘指标")
    log("  口径：留出集置换重要性（R² 下降）→ 负值截断 → 归一化成占比")
    log("")

    out = descriptor_contrib.run_weights(df, X, cols=cols, logger=log)
    for _, v in descriptor_contrib.save_weights(out,
                                                out_dir=C.METRIC_DIR).items():
        log(f"  → {v}")

    tab = out["weight"]
    figs = []
    for proto, root in (("random", C.FIG_DIR), ("group", C.FIG_DIR_G)):
        with P.use_output(root, proto):
            figs += P.plot_descriptor_weight.fig_descriptor_weight(tab, proto)
    for p in figs:
        log(f"  → {p}")

    piv = tab.pivot_table(index="feature", columns=["protocol", "target"],
                          values="weight")
    top = (piv.mean(axis=1).sort_values(ascending=False).head(8))
    log("\n  七目标平均权重（前 8，两口径合并）：")
    for k, v in top.items():
        log(f"    {k:<16s} {v:.3f}")


# ------------------------------------------------------------------ 四模型对照
def stage_ablation() -> None:
    """L0 当仿真器的四模型对照 + 安全区加权 + 适用域（会重训）。"""
    log("")
    log("=" * 78)
    log("[消融] 四模型对照 / 安全区加权 / 按元素适用域")
    log("=" * 78)
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    log("  L0 仿真器 = cp_harmonic / s_harmonic（只由光谱常数与 T 算出，无标签）")
    log(f"  统一估计器 {C.ABLATION_ESTIMATOR} / GroupKFold {C.ABLATION_FOLDS} 折\n")

    result = ablation.run_ablation(df, logger=log)
    log("")
    log("  --- 安全区加权对照 ---")
    weighting = ablation.run_weighting_comparison(df, logger=log)
    log("")
    log("  --- 按元素适用域 ---")
    applicability = ablation.run_applicability_domain(df, logger=log)
    log("")
    ablation.save_ablation(result, weighting, applicability,
                           out_dir=C.METRIC_DIR, logger=log)


# ------------------------------------------------------------------ 三段划分
def stage_split3(force: bool = False) -> None:
    """两套三段划分：整分子 70/15/15 与整温区 <3000/3000–5000/≥5000 K。

    每个 (目标, 模型) 先在训练集上拟合候选超参、在验证集上选最小 RMSE，
    再用选中超参在 train+val 上重拟合，最后只在测试集评估一次。测试集
    从不参与候选评分、缺失填补统计量或最终拟合。

    产物全部落在 ``outputs_split3/``，与 random/group 及可选温度复核口径互不覆盖。
    """
    log("")
    log("=" * 78)
    log("[三段划分] 整分子 70/15/15 + 整温区 3000/5000 K")
    log("=" * 78)
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)

    runs = [
        ("molecule3", "整分子 70/15/15"),
        ("temperature3", "整温区 <3000 / 3000–5000 / ≥5000 K"),
    ]
    report: list[str] = ["# 三段划分结果", "",
                         "验证集只用于选超参；测试集只在最后评估一次。", ""]

    for protocol, title in runs:
        log("")
        log("-" * 78)
        log(f"协议 {protocol}：{title}")
        log("-" * 78)
        if protocol == "molecule3":
            tr, va, te = molecule_holdout_three_way(mol)
            split_tab = molecule_split_table(mol, tr, va, te)
        else:
            tr, va, te = temperature_train_val_test(temp)
            assign = np.full(len(df), "train", dtype=object)
            assign[va] = "val"
            assign[te] = "test"
            split_tab = (pd.DataFrame({"T/K": temp, "split": assign})
                         .drop_duplicates().sort_values("T/K"))
        desc = describe_three_way(df, tr, va, te)
        split_tab.to_csv(C.METRIC_DIR_3 / f"split_{protocol}.csv",
                         index=False, encoding="utf-8-sig")
        pd.DataFrame([dict(protocol=protocol, **desc)]).to_csv(
            C.METRIC_DIR_3 / f"split_summary_{protocol}.csv",
            index=False, encoding="utf-8-sig")
        log(f"  行数 train/val/test = {desc['n_train']}/"
            f"{desc['n_val']}/{desc['n_test']}；"
            f"分子 {desc['n_mol_train']}/{desc['n_mol_val']}/"
            f"{desc['n_mol_test']}")
        if protocol == "molecule3":
            log(f"  分子重叠 train-val/train-test/val-test = "
                f"{desc['n_mol_overlap_train_val']}/"
                f"{desc['n_mol_overlap_train_test']}/"
                f"{desc['n_mol_overlap_val_test']}（必须全 0）")
        else:
            # 温度协议按温区切行，同一分子的低温/高温行必然跨段；这不是
            # 分子泄漏，测试温度段仍然完全不进训练。行集合在下面断言。
            log(f"  分子重叠 train-val/train-test/val-test = "
                f"{desc['n_mol_overlap_train_val']}/"
                f"{desc['n_mol_overlap_train_test']}/"
                f"{desc['n_mol_overlap_val_test']}"
                "（温度协议：同一分子跨温区，预期非 0；行不重叠）")
        log(f"  温度范围 train [{desc['train_T_min']:.0f}, "
            f"{desc['train_T_max']:.0f}]  val [{desc['val_T_min']:.0f}, "
            f"{desc['val_T_max']:.0f}]  test [{desc['test_T_min']:.0f}, "
            f"{desc['test_T_max']:.0f}]")

        mpath = C.METRIC_DIR_3 / f"metrics_{protocol}.csv"
        tpath = C.PRED_DIR_3 / f"predictions_{protocol}_test.csv"
        tnrpath = C.PRED_DIR_3 / f"predictions_{protocol}_test_norefit.csv"
        vpath = C.PRED_DIR_3 / f"predictions_{protocol}_val.csv"
        cached = (_done(mpath, force) and _done(tpath, force)
                  and _done(vpath, force) and _done(tnrpath, force))
        if cached:
            log(f"  复用 {mpath.name} / {tpath.name} / {vpath.name}")
            metrics = pd.read_csv(mpath, encoding="utf-8-sig")
            test_preds = pd.read_csv(tpath, encoding="utf-8-sig")
            val_preds = pd.read_csv(vpath, encoding="utf-8-sig")
        else:
            t0 = time.perf_counter()
            metrics, test_preds, val_preds, fitted, test_nr_preds = (
                trainer.run_benchmark_three_way(
                    df, X, cols, protocol=protocol, verbose=True, logger=log,
                    return_norefit_preds=True))
            metrics.to_csv(mpath, index=False, encoding="utf-8-sig")
            test_preds.to_csv(tpath, index=False, encoding="utf-8-sig")
            test_nr_preds.to_csv(tnrpath, index=False, encoding="utf-8-sig")
            val_preds.to_csv(vpath, index=False, encoding="utf-8-sig")
            model_dir = C.MODEL_DIR_3 / protocol
            model_dir.mkdir(parents=True, exist_ok=True)
            best = trainer.save_best_models(
                metrics, fitted, protocol=protocol, model_dir=model_dir,
                score_col="val_rmse")
            best.to_csv(C.METRIC_DIR_3 / f"best_models_{protocol}.csv",
                        index=False, encoding="utf-8-sig")
            log(f"  训练完成 {time.perf_counter() - t0:.1f} s；"
                f"每目标按验证 RMSE 选参后落盘 {len(best)} 个模型（同时保存无重拟合预测）")

        # 测试集指标表（每目标一行，模型按测试 R² 排序；选参列是 val_r2）
        piv = metrics.pivot_table(index="target", columns="model", values="r2")
        piv = piv.reindex([t for t in C.TARGET_ORDER if t in piv.index])
        log("  测试集 R²：")
        log(piv.round(3).to_string())
        val_piv = metrics.pivot_table(index="target", columns="model",
                                      values="val_r2")
        val_piv = val_piv.reindex([t for t in C.TARGET_ORDER
                                   if t in val_piv.index])

        report += [f"## {title} (`{protocol}`)", "",
                   f"- 行数：train {desc['n_train']} / val {desc['n_val']} / "
                   f"test {desc['n_test']}",
                   f"- 分子：train {desc['n_mol_train']} / "
                   f"val {desc['n_mol_val']} / test {desc['n_mol_test']}",
                   f"- 测试温度范围：{desc['test_T_min']:.0f}–"
                   f"{desc['test_T_max']:.0f} K"]
        if protocol == "molecule3":
            report += ["- 切分约束：同一分子的全部温度点同段；"
                       "测试分子在训练集零出现。"]
        else:
            report += ["- 切分约束：同一分子的低温/高温行分属不同段"
                       "（按温度切，不是分子泄漏）；三段行集合不重叠，"
                       "测试温度段不参与训练。"]
        report += ["", "### 测试集 R²", "",
                   "```", piv.round(4).to_string(), "```", "",
                   "### 验证集 R²（选参用）", "",
                   "```", val_piv.round(4).to_string(), "```", ""]

        # ---- 图：每套协议一个独立目录，文案由 use_output 切换
        empty_imp = pd.DataFrame(columns=["target", "model", "feature",
                                          "importance", "sd"])
        curve = test_preds.assign(in_test=True)

        def _analytic(target: str):
            if target not in ("S", "Cp"):
                return None
            col = "s_harmonic" if target == "S" else "cp_harmonic"
            return pd.DataFrame({
                "y_true": df[target].to_numpy(float)[te],
                "y_pred": df[col].to_numpy(float)[te]})

        with P.use_output(C.FIG_DIR_3 / protocol, protocol):
            P.setup()
            P.plot_dataset.fig_dataset_overview(df)
            P.plot_dataset.fig_split_protocol(df)
            P.plot_model_comparison.fig_model_target_heatmap(metrics)
            P.plot_model_comparison.fig_val_test_gap(metrics)
            _draw_target_figures(df, test_preds, metrics, curve, empty_imp,
                                 analytic_for=_analytic,
                                 label=f"（{protocol}）")

    C.REPORT_MD_3.write_text("\n".join(report), encoding="utf-8")
    log(f"\n  → {C.REPORT_MD_3}")

    # 物理基线不训练、很快；随 split3 一起产出，保证主流程有对照
    log("")
    log("[基线] 随 split3 生成 RRHO / RRHO+锚 / NASA-7")
    from triatomic_thermo import baselines
    for r in baselines.run_all():
        log(f"  {r.protocol}: {len(r.metrics)} 行指标 → "
            f"{C.OUT_SPLIT3 / 'baselines'}")


# ------------------------------------------------------- 物理基线 / 特征消融
def stage_baselines(force: bool = False) -> None:
    """RRHO、RRHO+训练集锚、NASA-7 的物理基线（不训练）。"""
    log("")
    log("=" * 78)
    log("[基线] RRHO / RRHO+训练集锚 / NASA-7")
    log("=" * 78)
    from triatomic_thermo import baselines
    for r in baselines.run_all():
        log(f"  {r.protocol}: {len(r.metrics)} 行指标")
        log(f"    → {C.OUT_SPLIT3 / 'baselines'}")


def stage_ablation_features(force: bool = False) -> None:
    """逐特征/特征组的 drop-column 消融（会重训，不进 all）。"""
    log("")
    log("=" * 78)
    log("[特征消融] drop-column + 多 seed")
    log("=" * 78)
    from triatomic_thermo import ablation_features
    for r in ablation_features.run_all():
        log(f"  {r.summary['protocol'].iloc[0]}: {len(r.summary)} 行汇总")
        log(f"    → {C.OUT_SPLIT3 / 'ablation_features'}")


# ------------------------------------------------------------------ SHAP
def stage_shap(force: bool = False, protocol: str | None = None) -> None:
    """对三段划分选出的最优模型做 SHAP 解释（只读模型，不重训）。

    依赖 ``shap==0.52.0``；没装时给出明确安装命令。SHAP 产物单独落在
    ``outputs_split3/shap/``，不覆盖正式 metrics/figures。两套协议各
    7 个目标，树模型精确解释；MLP/管道模型用置换解释器。本阶段不进 ``all``。
    """
    log("")
    log("=" * 78)
    log("[SHAP] 三段划分最优模型的可解释性")
    log("=" * 78)
    try:
        from triatomic_thermo import shap_explain
        if protocol:
            shap_explain.run_protocol(protocol, force=force, logger=log)
        else:
            shap_explain.run_all(force=force, logger=log)
    except ImportError as exc:
        log(f"  [错误] {exc}")
        log("  安装：python -m pip install \"shap[plots]==0.52.0\"")
        raise


# ------------------------------------------------------- 诊断 / UQ / 重复划分
def stage_diagnostics(force: bool = False) -> None:
    """误差随温度 / 分子族 / 元素 / 单分子的分解（只读落盘预测）。"""
    log("")
    log("=" * 78)
    log("[诊断] 误差分解")
    log("=" * 78)
    from triatomic_thermo import diagnostics
    for r in diagnostics.run_all(force=force):
        log(f"  {r['protocol']}: {r['n_rows']}")
        log(f"    → {r['dir']}")


def stage_uq(force: bool = False) -> None:
    """Split conformal + OOD + 拒答曲线（校准只用验证集）。"""
    log("")
    log("=" * 78)
    log("[UQ] conformal + OOD + 拒答")
    log("=" * 78)
    from triatomic_thermo import uq
    for r in uq.run_all(force=force):
        log(f"  {r['protocol']}: conformal {r['n_conf']} 行，OOD {r['n_ood']} 行")
        log(f"    → {r['dir']}")


def stage_mtl(force: bool = False) -> None:
    """物理约束多任务原型（需要在 molecule3 上重训，不进 all）。"""
    log("")
    log("=" * 78)
    log("[MTL] 物理约束多任务原型")
    log("=" * 78)
    from triatomic_thermo import mtl
    r = mtl.run_protocol("molecule3")
    log(f"  → {r['dir']}")


def stage_benchmark(force: bool = False) -> None:
    """四条划分口径的基准表（只读已落盘 metrics，不重训）。"""
    log("")
    log("=" * 78)
    log("[基准] random / group / molecule3 / temperature3")
    log("=" * 78)
    from triatomic_thermo import benchmark
    r = benchmark.build()
    log(f"  → {r['csv']}")
    log(f"  → {r['md']}")


def stage_integrated(force: bool = False) -> None:
    """把三段划分与拓展模块的报告合成一份总报告（只读落盘产物）。"""
    log("")
    log("=" * 78)
    log("[集成] 三段划分 + 基准/诊断/SHAP/UQ/5-seed/MTL")
    log("=" * 78)
    from triatomic_thermo import integrated
    r = integrated.build()
    log(f"  → {r['report']}")
    log(f"  → {r['index']}")
    if r["missing"]:
        log(f"  [提示] 未生成的子报告：{', '.join(r['missing'])}")


def stage_repeat(force: bool = False) -> None:
    """5-seed 重复三段划分（固定 seed=42 选出的模型/超参）。"""
    log("")
    log("=" * 78)
    log("[重复] 5-seed 划分稳定性")
    log("=" * 78)
    from triatomic_thermo import repeat3
    for r in repeat3.run_all():
        log(f"  {r['protocol']}: seeds={r['n_seeds']}")
        log(f"    → {r['dir']}")


# ------------------------------------------------------------------ 温度口径
def stage_temperature(force: bool = False) -> None:
    """温度留出（区间插值）与低温→高温外推两条正交评估。

    这两条协议不参与模型落盘，也不进 ``all``（两套各 25 次拟合，代价与
    主训练同级）。随机口径回答「同一分子其它温度点」，分组口径回答
    「没见过的分子」，这里回答第三个问题：「训练温度范围之外/之间的
    温度点，模型还能不能外推」。
    """
    log("")
    log("=" * 78)
    log("[温度口径] 温区留出 + 低温→高温外推")
    log("=" * 78)
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = feature_builder.build_matrix(df)

    runs = [
        ("temperature", "metrics_temperature_holdout.csv",
         "predictions_temperature_holdout.csv",
         dict(temp_holdout=C.TEMP_HOLDOUT)),
        ("temperature_extrapolation", "metrics_temperature_extrapolation.csv",
         "predictions_temperature_extrapolation.csv",
         dict(temp_train_max=C.TEMP_TRAIN_MAX)),
    ]
    for protocol, metric_name, pred_name, kwargs in runs:
        path = C.METRIC_DIR / metric_name
        if _done(path, force):
            log(f"  复用 {metric_name}")
            metrics = pd.read_csv(path)
        else:
            log(f"\n  协议 {protocol}：{kwargs}")
            metrics, preds, _ = trainer.run_benchmark(
                df, X, cols, protocol=protocol, verbose=True, logger=log,
                **kwargs)
            metrics.to_csv(path, index=False, encoding="utf-8-sig")
            preds.to_csv(C.PRED_DIR / pred_name, index=False,
                         encoding="utf-8-sig")
        piv = metrics.pivot_table(index="target", columns="model", values="r2")
        piv = piv.reindex([t for t in C.TARGET_ORDER if t in piv.index])
        log(f"\n  {protocol} 的 R²：")
        log(piv.round(3).to_string())
        log("")


# ------------------------------------------------------------------ 阶段 6
def stage_report(force: bool = False) -> None:
    log("")
    log("=" * 78)
    log("[6/7] 生成报告")
    log("=" * 78)
    # 报告里缺图会静默跳过整段，缺结果会让某章只剩标题，先明确提醒
    need = [("重复划分结果", C.METRIC_DIR / "repeat_random_split.csv"),
            ("分组对照结果", C.METRIC_DIR / "metrics_group_kfold.csv"),
            ("置换重要性", C.METRIC_DIR / "feature_importance_all.csv")]
    for label, path in need:
        if not path.exists():
            log(f"  [警告] 缺 {label}（{path.name}），报告对应章节将为空；"
                f"先跑 python run_pipeline.py train control importance")
    from triatomic_thermo import report as R
    R.build()
    from triatomic_thermo import report_final as RF
    RF.build()
    log(f"  → {C.REPORT_MD}")
    log(f"  → {RF.REPORT}")


# ------------------------------------------- 因果：不变性证据 / 结构反事实
def _causal_cached(paths) -> bool:
    """缓存判据：非 ``--force`` 时产物齐全就跳过（与其它 stage 同一纪律）。"""
    return all(Path(p).exists() for p in paths)


def stage_causal_invariance(force: bool = False,
                            protocol: str | None = None) -> None:
    """任务 A：训练段 vs 测试段的单变量条件斜率漂移（不变性证据）。

    只读已落盘的划分索引与清洗表，不重训任何模型。输出
    ``causal/{protocol}/invariance_summary.csv``、``invariance_delta_beta_matrix.csv``、
    热图与 ``report_invariance.md``，并汇总 ``causal/invariance_summary_all.csv``。
    措辞纪律：产物只陈述"不变性 / 非不变性证据"，不称"已识别的因果效应"。
    """
    log("")
    log("=" * 78)
    log("[因果-A] 不变特征选择：Δβ 跨段漂移 + 分子聚类 bootstrap")
    log("=" * 78)
    from triatomic_thermo import causal_invariance as CI

    protos = (protocol,) if protocol else ("molecule3", "temperature3")
    need = [C.CAUSAL_DIR / p / "invariance_summary.csv" for p in protos]
    if not force and _causal_cached(need):
        log("  已有产物，跳过重算（--force 才重算）：")
        for p in need:
            log(f"    · {p}")
        return
    t0 = time.perf_counter()
    r = CI.run_all(force=force, logger=log, protocols=protos)
    for p, info in r["protocols"].items():
        log(f"  {p}: {info['n_rows']} 行，role={info['roles']}")
        log(f"    → {info['dir']}")
        if info.get("errors"):
            log(f"    ! 逐格失败已记录：{info['errors']}")
    log(f"  合并表 {r['n_rows']} 行 → {r['merged']}")
    log(f"  阶段用时 {time.perf_counter() - t0:.1f} s")


def stage_causal_counterfactual(force: bool = False,
                                protocol: str | None = None) -> None:
    """任务 B：结构反事实（RRHO 基线 + 学习残差）与 SHAP 归因并列对照。

    只读 ``best_models_{protocol}.csv`` 与 ``shap_values_Cp.csv``，用
    ``joblib.load`` 读模型、不重训；输出 ``counterfactual_vs_shap.csv`` 等。
    """
    log("")
    log("=" * 78)
    log("[因果-B] 结构反事实：do(ν₁→ν₁(1+δ)) 的 Cp 效应 vs SHAP 归因")
    log("=" * 78)
    from triatomic_thermo import causal_counterfactual as CC

    protos = (protocol,) if protocol else ("molecule3", "temperature3")
    need = [C.CAUSAL_DIR / p / "counterfactual_vs_shap.csv" for p in protos]
    if not force and _causal_cached(need):
        log("  已有产物，跳过重算（--force 才重算）：")
        for p in need:
            log(f"    · {p}")
        return
    t0 = time.perf_counter()
    for p in protos:
        r = CC.run_counterfactual(p, logger=log)
        chk = r["checks"]
        log(f"  {p}: 主表 {r['n_rows']} 行 / 网格 {r['n_grid']} 行，"
            f"加性校验 {chk['n_checked']} 次，max 偏差 {chk['max_err']:.3g}"
            f"（{'通过' if chk['passed'] else '未通过'}）")
        log(f"    → {r['dir']}")
    log(f"  阶段用时 {time.perf_counter() - t0:.1f} s")


def stage_causal_robustness(force: bool = False,
                            protocol: str | None = None) -> None:
    """稳健性审计：干预分型、梯度归因、δ 扫描、阈值校准、功效与模型敏感性。

    九个 CSV + 三张图写进 ``outputs_split3/causal/robustness/{protocol}/``；
    只读已有模型与因果产物，不重训任何已落盘模型（模型集合写在 robustness 子目录）。
    """
    log("")
    log("=" * 78)
    log("[因果-C] 稳健性审计：干预合法性 / 梯度覆盖 / δ 线性度 / 阈值校准 / 功效")
    log("=" * 78)
    from triatomic_thermo import causal_robustness as CR

    protos = (protocol,) if protocol else ("molecule3", "temperature3")
    need = [C.CAUSAL_ROBUST_DIR / p / "report_robustness.md" for p in protos]
    if not force and _causal_cached(need):
        log("  已有产物，跳过重算（--force 才重算）：")
        for p in need:
            log(f"    · {p}")
        return
    t0 = time.perf_counter()
    for p in protos:
        r = CR.run_robustness(p, force=force, logger=log)
        if "cached" in r:
            log(f"  {p}: {r['cached']}")
            continue
        n_err = len(r.get("errors", ()))
        log(f"  {p}: 干预分型 {len(r.get('taxonomy', ()))} 行，"
            f"梯度 {len(r.get('grad', ()))} 行，δ 扫描 {len(r.get('scan_long', ()))} 行，"
            f"错误 {n_err}" + ("（见 errors.csv）" if n_err else "（全部通过）"))
        log(f"    → {r.get('dir')}")
    log(f"  阶段用时 {time.perf_counter() - t0:.1f} s")


def stage_nested_cv(force: bool = False) -> None:
    """重复分组嵌套交叉验证 + 温区双口径 + 统一四协议 + LOFO/LOEO + 学习曲线。"""
    from triatomic_thermo import nested_cv
    t0 = time.perf_counter()
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    res_n = nested_cv.run_nested_cv(df=df, inner_trials=30, verbose=True)
    res_t = nested_cv.run_temperature_strict_vs_refit(df=df, verbose=True)
    nested_cv.run_unified_four_protocols(
        df=df, nested_summary=res_n["summary"], temp_summary=res_t["summary"],
        verbose=True)
    nested_cv.run_lofo_loeo(df=df, verbose=True)
    nested_cv.run_learning_curve(df=df, verbose=True)
    log(f"  nested_cv 全阶段用时 {time.perf_counter() - t0:.1f} s")


def stage_public_benchmarks(force: bool = False) -> None:
    """公开/经典方法同口径对比 + M3 泄漏消融 + M2 分层 + M11 注入消融 + M10 敏感性对照。"""
    from triatomic_thermo import public_benchmarks
    t0 = time.perf_counter()
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    public_benchmarks.run_public_methods_benchmark(df=df, verbose=True)
    public_benchmarks.run_leakage_and_curation_ablations(df=df, verbose=True)
    public_benchmarks.run_injection_ablation_multi(df=df, verbose=True)
    public_benchmarks.run_sensitivity_comparison(df=df, verbose=True)
    log(f"  public_benchmarks 全阶段用时 {time.perf_counter() - t0:.1f} s")


# ------------------------------------------------------------------ 入口
log = print

_LEGACY_STAGES = {"all", "data", "train", "control", "group", "importance",
                  "figures", "report", "residual", "downstream", "ablation",
                  "weights", "temperature"}


def _ensure_legacy_dirs() -> None:
    """random/group 口径的产物目录，只在明确跑这些阶段时创建。"""
    for p in (C.METRIC_DIR, C.PRED_DIR, C.MODEL_DIR, C.FIG_DIR,
              C.METRIC_DIR_G, C.PRED_DIR_G, C.MODEL_DIR_G, C.FIG_DIR_G):
        p.mkdir(parents=True, exist_ok=True)


def main(argv=None) -> int:
    global log
    ap = argparse.ArgumentParser(
        description="三原子分子：光谱常数 → 热力学性质（随机划分/插值口径）")
    ap.add_argument("stage", nargs="?", default="all",
                    choices=["all", "data", "train", "control", "group",
                             "importance", "figures", "report", "residual",
                             "downstream", "ablation", "weights",
                             "temperature", "split3", "shap",
                             "baselines", "ablation_features",
                             "diagnostics", "uq", "repeat3", "benchmark", "mtl",
                             "integrate", "causal_invariance",
                             "causal_counterfactual", "causal_robustness",
                             "nested_cv", "public_benchmarks"],
                    help="要执行的阶段")
    ap.add_argument("--force", action="store_true", help="忽略缓存，强制重算")
    a = ap.parse_args(argv)

    tee = Tee(LOG_PATH)
    log = tee
    if a.stage in _LEGACY_STAGES:
        _ensure_legacy_dirs()
    t0 = time.perf_counter()
    log(f"\n{'=' * 78}\n运行 {time.strftime('%Y-%m-%d %H:%M:%S')}  阶段={a.stage}\n{'=' * 78}")

    try:
        if a.stage in ("all", "data"):
            stage_data(force=a.force)
        if a.stage in ("all", "train"):
            stage_train(force=a.force)
        if a.stage in ("all", "control"):
            stage_control(force=a.force)
        if a.stage == "group":
            stage_group(force=a.force)
        if a.stage in ("all", "importance"):
            stage_importance(force=a.force)

        # 逐目标诊断只读已落盘的 metrics，不重训；已有产物缺残差列时会提示
        if a.stage in ("all", "train", "residual"):
            stage_residual()

        # 重复划分在 stage_train 里已经算过（含缓存判断），这里不再重复实现
        if a.stage in ("all", "figures"):
            stage_figures()
        # 下游一等评估只读已落盘预测，放进 all（几秒）；四模型对照会重训，
        # 只在显式跑 `ablation` 时执行，不拖慢日常全套。
        if a.stage in ("all", "downstream"):
            stage_downstream()
        if a.stage == "ablation":
            stage_ablation()
        # 描述符权重会重训，只在显式命令时执行，不进 all
        if a.stage == "weights":
            stage_weights()
        if a.stage == "temperature":
            stage_temperature(force=a.force)
        # 三段划分（两套协议 × 每模型 30 组候选）会重训，不进 all
        if a.stage == "split3":
            stage_split3(force=a.force)
        if a.stage == "baselines":
            stage_baselines(force=a.force)
        if a.stage == "ablation_features":
            stage_ablation_features(force=a.force)
        # SHAP 只读已落盘最优模型，不重训；两套协议 × 7 目标，不进 all
        if a.stage == "shap":
            stage_shap(force=a.force)
        # 诊断/UQ/重复划分只读已有预测或重拟合，均不进 all
        if a.stage == "diagnostics":
            stage_diagnostics(force=a.force)
        if a.stage == "uq":
            stage_uq(force=a.force)
        if a.stage == "repeat3":
            stage_repeat(force=a.force)
        if a.stage == "benchmark":
            stage_benchmark(force=a.force)
        if a.stage == "mtl":
            stage_mtl(force=a.force)
        if a.stage == "integrate":
            stage_integrated(force=a.force)
        if a.stage == "causal_invariance":
            stage_causal_invariance(force=a.force)
        if a.stage == "causal_counterfactual":
            stage_causal_counterfactual(force=a.force)
        if a.stage == "causal_robustness":
            stage_causal_robustness(force=a.force)
        if a.stage == "nested_cv":
            stage_nested_cv(force=a.force)
        if a.stage == "public_benchmarks":
            stage_public_benchmarks(force=a.force)
        if a.stage in ("all", "report"):
            stage_report()

        log(f"\n完成，用时 {time.perf_counter() - t0:.1f} s")
        return 0
    except Exception:
        import traceback
        log("\n!!! 失败 !!!")
        log(traceback.format_exc())
        return 1
    finally:
        tee.close()


if __name__ == "__main__":
    raise SystemExit(main())
