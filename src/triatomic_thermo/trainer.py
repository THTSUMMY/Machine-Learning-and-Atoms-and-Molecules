# -*- coding: utf-8 -*-
"""
训练与评估主循环。

流程（针对每个 (模型, 目标) 组合）：
    1. 按同一份随机划分取训练/测试行
    2. 拟合模型（特征标准化只在训练集上 fit，防泄漏）
    3. 在测试集上预测，算五项指标
    4. 把逐点预测存下来 —— 后面所有 parity 图、温度曲线都从这份长表重画，
       保证「图」与「指标」来自同一次预测，不会出现两处数字不一致

模型落盘只保存测试集 R² 最优的那一个（每个目标一个 .joblib），
避免 35 个模型文件里混着不准的版本。
"""
from __future__ import annotations

if __name__ == "__main__":  # 直接运行本文件：在相对导入报错前给出正确入口
    import sys

    sys.exit(
        "trainer 是库模块，没有可执行入口（from . import evaluator 需要包上下文）。\n"
        "请在项目根目录用总控脚本：\n"
        "    python run_pipeline.py train --force    # 随机口径训练\n"
        "    python run_pipeline.py group --force    # 分组口径全套\n"
        "    python run_pipeline.py all --force      # 全套"
    )

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import (evaluator, feature_builder, model_zoo, pruning, residual,
               tuning)
from .config import (METRIC_DIR, MODEL_DIR, MODEL_ORDER, PRED_DIR,
                     RANDOM_STATE, RESIDUAL_BASELINE, RESIDUAL_REPORT,
                     TARGETS, TARGET_ORDER, TEMP3_TRAIN_MAX, TEMP3_VAL_MAX,
                     TUNE_SCORE)
from .data_splitter import (group_kfold, molecule_holdout_three_way,
                            random_holdout, temperature_extrapolation,
                            temperature_holdout, temperature_train_val_test)


def _fit_predict(name: str, X_tr, y_tr, X_te, seed: int,
                 baseline_col: str | None = None,
                 params: dict | None = None) -> tuple:
    """拟合并预测，返回 (已拟合模型, 测试集预测)。

    ``baseline_col`` 非空时套一层 :class:`residual.ResidualRegressor`：
    内部训练 ``y - b(X)``、预测时加回 ``b(X)``，返回的仍是原始尺度估计器，
    落盘模型与所有下游 predict 调用都不需要改。
    """
    # 载体列要扣掉：模型实际看到的列数不含基线列
    est = model_zoo.make(name, residual.model_n_features(X_tr, baseline_col),
                         seed=seed, params=params)
    if baseline_col:
        est = residual.ResidualRegressor(est, baseline_col)
    est.fit(X_tr, y_tr)
    return est, np.asarray(est.predict(X_te), float)


def _prepare_fold(df: pd.DataFrame, X: pd.DataFrame, tr_a: np.ndarray,
                  te_a: np.ndarray, baseline_col: str | None = None) -> tuple:
    """按训练行的统计量填补缺失，返回 (X_train, X_test)。

    ``tr_a`` / ``te_a`` 是**原表行号**。填补值只从训练行算 —— 这是本工程
    唯一允许出现的"跨样本统计量"，绝不能改用全量中位数。

    ``baseline_col`` 给了就把该解析列作为**载体列**附加（直接从 ``df`` 取
    原值，不参与填补）；内部估计器会把它 drop 掉，模型看不到它。
    """
    fill = feature_builder.train_fill(df, tr_a)
    Xtr = X.iloc[tr_a].fillna(fill)
    Xte = X.iloc[te_a].fillna(fill)
    if baseline_col:
        Xtr = residual.attach_baseline(df, Xtr, tr_a, baseline_col)
        Xte = residual.attach_baseline(df, Xte, te_a, baseline_col)
    return Xtr, Xte


def run_benchmark(df: pd.DataFrame, X: pd.DataFrame, columns: list[str],
                  models: list[str] | None = None,
                  targets: list[str] | None = None,
                  protocol: str = "random",
                  seed: int = RANDOM_STATE,
                  keep_folds: bool = False,
                  verbose: bool = True,
                  logger=None,
                  temp_holdout: tuple[float, float] | None = None,
                  temp_train_max: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """跑完 5 模型 × 7 目标的矩阵（逐目标剔弱后为 25 个组合）。

    ``protocol="random"`` 为行级随机划分（插值，本工程主口径）；
    ``protocol="group"`` 为分子分组 K 折（外推对照，此时指标是各折平均）；
    ``protocol="temperature"`` 为温区留出（区间内为测试、两侧为训练，
    是宽间隔插值）；``protocol="temperature_extrapolation"`` 为低温训练、
    高温测试（真正的温度外推，树模型在这里只能分段常数外推）。
    后面两种协议都是**单折**，不参与模型落盘。

    实际参与的组合由 ``config.PRUNED_MODELS`` 决定：被剔除的 (目标, 模型)
    不训练、不评估、不出图，因此这里返回的指标表可以安全地当作最终口径。

    ``keep_folds=True`` 时额外保留**每一折**的估计器，键为
    ``(模型, 目标, 折号)`` —— 分组口径下做按折置换重要性需要它，
    否则要重新训练 175 次。

    ``logger`` 用于把逐行进度同时写进 pipeline_log.txt（默认 ``print``，
    只打到终端，日志里就会缺这一段，事后无法核对训练是否跑完）。

    返回 (指标长表, 逐点预测长表, 已拟合模型字典)。
    """
    say = logger or print
    models = models or model_zoo.available()
    # 特征名与矩阵列数必须一一对应：置换重要性按列号打乱、按名字汇报，
    # 两者错位时结果看着正常、含义却完全错了，因此在入口直接拦下。
    if len(columns) != X.shape[1]:
        raise ValueError(f"特征名数量 {len(columns)} ≠ 矩阵列数 {X.shape[1]}；"
                         "X 与 columns 不是同一份特征矩阵")
    targets = targets or TARGET_ORDER

    if protocol not in ("random", "group", "temperature",
                        "temperature_extrapolation"):
        raise ValueError(f"未知划分协议：{protocol}")
    single_split = protocol in ("random", "temperature",
                                "temperature_extrapolation")

    rows: list[dict] = []
    preds: list[pd.DataFrame] = []
    fitted: dict[tuple, object] = {}
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)

    for tgt in targets:
        # 逐目标决定是否减解析基线：只有 config.RESIDUAL_BASELINE 登记的
        # 4 条热力学曲线（Cp / S / Φ / H-H(Tr)）走残差学习，
        # 其余 3 个生成量没有对应解析列，保持直接回归。
        # 不打包迁移 —— p2 在 162 个碳正离子上已出现 S/Cp 反而变差的负结果。
        b_col = RESIDUAL_BASELINE.get(tgt)
        # 该目标的有效行：fH/fG/logKf 在 GeF2/OCSe/SCSe/HCP 的部分温度点上
        # 缺测（共 229 行）。划分只在有标签的行上做 —— 否则 sklearn 遇到 NaN
        # 会直接报错；也避免"测试集里有一半没有真值"的无效评估。
        idx = np.flatnonzero(np.isfinite(df[tgt].to_numpy(float)))
        sub = df.iloc[idx]
        if protocol == "random":
            tr_s, te_s = random_holdout(len(sub), seed=seed)
            splits = [(0, tr_s, te_s)]
        elif protocol == "temperature":
            lo, hi = temp_holdout or (2000.0, 3000.0)
            tr_s, te_s = temperature_holdout(temp[idx], lo, hi)
            if len(tr_s) == 0 or len(te_s) == 0:
                raise ValueError(f"温区留出 ({lo}, {hi}) 没有足够的训练/测试行")
            splits = [(0, tr_s, te_s)]
        elif protocol == "temperature_extrapolation":
            tmax = 2000.0 if temp_train_max is None else float(temp_train_max)
            tr_s, te_s = temperature_extrapolation(temp[idx], tmax)
            if len(tr_s) == 0 or len(te_s) == 0:
                raise ValueError(f"温度外推切点 {tmax} K 没有足够的训练/测试行")
            splits = [(0, tr_s, te_s)]
        else:
            splits = [(k, tr, te) for k, (tr, te) in enumerate(
                group_kfold(sub["molecule"].to_numpy()))]
        y = df[tgt].to_numpy(float)[idx]
        crosses = TARGETS[tgt]["crosses_zero"]

        # 逐目标剔弱：同一模型在不同目标上的强弱可以反过来（NN 在插值口径
        # 最好、在外推口径最差），所以剔除表是按 (目标, 模型) 而不是按模型。
        for name in pruning.active_models(tgt, models):
            t0 = time.perf_counter()
            fold_metrics, fold_preds, fold_ests = [], [], []
            last_est = None

            for fold_id, tr, te in splits:
                # tr/te 是"有效行子集"内的位置索引，先映射回原表行号
                tr_a, te_a = idx[tr], idx[te]
                Xtr, Xte = _prepare_fold(df, X, tr_a, te_a, b_col)
                last_est, p = _fit_predict(name, Xtr, y[tr], Xte, seed,
                                           baseline_col=b_col)
                fold_ests.append(last_est)
                if keep_folds:
                    fitted[(name, tgt, fold_id)] = last_est
                m = evaluator.regression_metrics(y[te], p, crosses_zero=crosses)
                if b_col:
                    # b 取自 Xte 的解析列，只依赖光谱常数与 T，不含 y[te]
                    m.update(residual.fold_baseline_metrics(
                        y[te], p, np.asarray(Xte[b_col], float),
                        crosses_zero=crosses))
                else:
                    m.update(rmse_l0=np.nan, skill_score=np.nan)
                m.update(fold=fold_id)
                fold_metrics.append(m)
                fold_preds.append(pd.DataFrame({
                    "target": tgt, "model": name, "fold": fold_id,
                    "molecule": mol[idx[te]], "T/K": temp[idx[te]],
                    "y_true": y[te], "y_pred": p,
                    "residual": p - y[te],
                }))

            elapsed = time.perf_counter() - t0

            if single_split:
                # 单次划分：直接取唯一一折，复用刚拟合好的模型，不重复训练
                m = dict(fold_metrics[0])
                m.pop("fold", None)
                fitted[(name, tgt)] = last_est
            else:
                agg = pd.DataFrame(fold_metrics)
                num_keys = ("r2", "rmse", "mae", "bias", "max_abs", "mape",
                            "rmse_l0", "skill_score")
                m = {k: float(agg[k].mean()) for k in num_keys if k in agg}
                if "mse_ml" in agg and "mse_l0" in agg:
                    # 跨折用池化 MSE 重算 SS，比"各折 SS 取平均"更严谨
                    m["skill_score"] = residual.skill_score(
                        float(agg["mse_ml"].mean()), float(agg["mse_l0"].mean()))
                    m["rmse_l0"] = float(np.sqrt(agg["mse_l0"].mean()))
                m["r2_sd"] = float(agg["r2"].std(ddof=0))
                # r2_sd 是**折间离散**，不是均值标准误；别拿它当置信区间用
                m["n"] = int(agg["n"].sum())
                # 代表模型：折 R² 最接近折均值的那一折（不是"最后一折"）。
                # 分组口径下没有"唯一的模型"，这里只是给 save_best_models 一个
                # 可复现的单折样例，不代表生产可用；要复现某折请重跑对应划分。
                near = int(np.argmin(np.abs(agg["r2"].to_numpy(float) - m["r2"])))
                fitted[(name, tgt)] = fold_ests[near]

            m.update(model=name, target=tgt, protocol=protocol,
                     baseline_col=b_col or "",
                     verdict=residual.verdict(m.get("skill_score", np.nan),
                                              bool(b_col)),
                     elapsed_s=round(elapsed, 2))
            rows.append(m)
            preds.extend(fold_preds)

            if verbose:
                sd = f" ±{m['r2_sd']:.3f}" if "r2_sd" in m else ""
                ss = f"  SS={m['skill_score']:+.3f}" if b_col else ""
                say(f"    {tgt:>13s} | {name:<18s} "
                    f"R²={m['r2']:+.4f}{sd}  RMSE={m['rmse']:8.3f}  "
                    f"MAE={m['mae']:7.3f}{ss}  {elapsed:5.1f}s")

    metrics = pd.DataFrame(rows)
    cols = ["target", "model", "protocol", "baseline_col", "verdict", "n",
            "r2", "rmse", "rmse_l0", "skill_score", "mae", "bias",
            "max_abs", "mape", "elapsed_s"]
    if "r2_sd" in metrics:
        cols.insert(cols.index("r2") + 1, "r2_sd")
    metrics = metrics[[c for c in cols if c in metrics]]

    # 边界：请求的模型可能在该目标上全被剔掉（例如只点 gaussian_process
    # 跑 Cp）。此时指标表理应为空，但 pd.concat([]) 会直接抛
    # "No objects to concatenate"，所以显式给一份空表而不是让它崩。
    predictions = (pd.concat(preds, ignore_index=True) if preds
                   else pd.DataFrame(columns=["target", "model", "fold",
                                              "molecule", "T/K", "y_true",
                                              "y_pred", "residual"]))
    return metrics, predictions, fitted


# ------------------------------------------------------------------ 三段划分
def _params_json(params: dict) -> str:
    """把超参落成一行，方便写进 metrics.csv；tuple 转 list 不丢信息。"""
    return json.dumps(params, ensure_ascii=False, sort_keys=True,
                      default=list)


def run_benchmark_three_way(
        df: pd.DataFrame, X: pd.DataFrame, columns: list[str],
        protocol: str,
        models: list[str] | None = None,
        targets: list[str] | None = None,
        seed: int = RANDOM_STATE,
        verbose: bool = True,
        logger=None,
        temp_train_max: float = TEMP3_TRAIN_MAX,
        temp_val_max: float = TEMP3_VAL_MAX,
        molecule_val_size: float | None = None,
        molecule_test_size: float | None = None,
        refit_train_val: bool = True,
        max_trials: int | None = None,
        return_norefit_preds: bool = False,
        ) -> tuple:
    """train / val / test 三段训练：验证集调参，测试集只做最终评估（对齐 M5）。

    ``protocol="molecule3"``：整分子 70/15/15（同一分子的全部温度点同段）。
    ``protocol="temperature3"``：T<3000 K 训练，3000–4999 K 验证，
    ≥5000 K 测试（默认值来自 config，可显式覆盖）。

    每个 (目标, 模型) 的流程：
        1. 用训练集拟合每个候选超参，在验证集上算 RMSE，选最小者 ``best_est_tr``；
        2. 先用**同一训练段模型** ``best_est_tr`` 在测试集上评估，记录 ``norefit_*``
           指标与无重拟合测试预测（用于严格同模型 val–test 落差、严格 <3000 K
           温区外推及严格 split conformal 校准）；
        3. 若 ``refit_train_val=True``（默认），再用选中超参在 **train+val** 上重拟合
           并在测试集评估一次写入 ``r2/rmse/...``；若 ``refit_train_val=False``，
           则最终模型直接采用 ``best_est_tr``，完全不使用验证段标签参与拟合。

    返回 ``(metrics, test_preds, val_preds, fitted)``；当
    ``return_norefit_preds=True`` 时额外返回 ``test_preds_norefit``（5 元组）。
    """
    say = logger or print
    if protocol not in ("molecule3", "temperature3"):
        raise ValueError(f"未知三段划分协议：{protocol}")
    models = models or model_zoo.available()
    if len(columns) != X.shape[1]:
        raise ValueError(f"特征名数量 {len(columns)} ≠ 矩阵列数 {X.shape[1]}；"
                         "X 与 columns 不是同一份特征矩阵")
    targets = targets or TARGET_ORDER

    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    if protocol == "molecule3":
        kw = {}
        if molecule_val_size is not None:
            kw["val_size"] = float(molecule_val_size)
        if molecule_test_size is not None:
            kw["test_size"] = float(molecule_test_size)
        gtr, gva, gte = molecule_holdout_three_way(mol, seed=seed, **kw)
    else:
        gtr, gva, gte = temperature_train_val_test(
            temp, train_max=float(temp_train_max), val_max=float(temp_val_max))

    # 防御：三段必须两两不重叠，且覆盖全表。测试集泄漏是这套协议最不能
    # 出的错，因此在训练前直接拦下，而不是等报告里发现分数异常。
    if (len(np.intersect1d(gtr, gva)) or len(np.intersect1d(gtr, gte))
            or len(np.intersect1d(gva, gte))):
        raise RuntimeError("三段划分出现行重叠；拒绝训练")
    if len(gtr) + len(gva) + len(gte) != len(df):
        raise RuntimeError("三段划分未覆盖全表；拒绝训练")

    rows: list[dict] = []
    test_parts: list[pd.DataFrame] = []
    test_norefit_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    fitted: dict[tuple, object] = {}

    for tgt in targets:
        b_col = RESIDUAL_BASELINE.get(tgt)
        idx = np.flatnonzero(np.isfinite(df[tgt].to_numpy(float)))
        tr_a = np.intersect1d(gtr, idx)
        va_a = np.intersect1d(gva, idx)
        te_a = np.intersect1d(gte, idx)
        if min(len(tr_a), len(va_a), len(te_a)) == 0:
            raise ValueError(f"{tgt} 的三段中至少一段没有有效标签："
                             f"{len(tr_a)}/{len(va_a)}/{len(te_a)}")
        y = df[tgt].to_numpy(float)
        crosses = TARGETS[tgt]["crosses_zero"]

        # 验证集只用于选参：缺失填补只能用训练集统计量，避免验证信息
        # 以任何形式进入训练侧。最终重拟合才允许用 train+val 的统计量。
        fill_tr = feature_builder.train_fill(df, tr_a)
        Xtr = X.iloc[tr_a].fillna(fill_tr)
        Xva = X.iloc[va_a].fillna(fill_tr)
        Xte_tr = X.iloc[te_a].fillna(fill_tr)
        if b_col:
            Xtr = residual.attach_baseline(df, Xtr, tr_a, b_col)
            Xva = residual.attach_baseline(df, Xva, va_a, b_col)
            Xte_tr = residual.attach_baseline(df, Xte_tr, te_a, b_col)

        for name in pruning.active_models(tgt, models):
            t0 = time.perf_counter()
            cands = tuning.candidate_params(name, max_trials=max_trials)

            def _eval_trial(params):
                p_run = dict(params)
                if name in ("random_forest", "xgboost"):
                    p_run["n_jobs"] = 1
                est_tr, p_va = _fit_predict(
                    name, Xtr, y[tr_a], Xva, seed,
                    baseline_col=b_col, params=p_run)
                m_va = evaluator.regression_metrics(
                    y[va_a], p_va, crosses_zero=crosses)
                if b_col:
                    m_va.update(residual.fold_baseline_metrics(
                        y[va_a], p_va, np.asarray(Xva[b_col], float),
                        crosses_zero=crosses))
                return (params, m_va, p_va, est_tr)

            if len(cands) > 2:
                trials = joblib.Parallel(n_jobs=8)(
                    joblib.delayed(_eval_trial)(p) for p in cands)
            else:
                trials = [_eval_trial(p) for p in cands]

            # 选参只看验证集，测试集此时不可见。NaN 的候选排到最后。
            def _key(t):
                v = t[1].get(TUNE_SCORE, np.inf)
                return float(v) if np.isfinite(v) else np.inf
            best_params, best_va, best_pva, best_est_tr = min(trials, key=_key)
            if not np.isfinite(_key((best_params, best_va, best_pva, best_est_tr))):
                raise RuntimeError(f"{tgt}/{name} 的所有候选在验证集上都是 NaN")

            # 同模型（仅训练集拟合）在测试集上的预测：用于严格同模型 val–test 落差、
            # 严格 <3000 K 温区外推及严格 split conformal 校准（回应 M5）。
            p_te_norefit = np.asarray(best_est_tr.predict(Xte_tr), float)
            m_te_nr = evaluator.regression_metrics(
                y[te_a], p_te_norefit, crosses_zero=crosses)
            if b_col:
                m_te_nr.update(residual.fold_baseline_metrics(
                    y[te_a], p_te_norefit, np.asarray(Xte_tr[b_col], float),
                    crosses_zero=crosses))
            else:
                m_te_nr.update(rmse_l0=np.nan, skill_score=np.nan)

            if refit_train_val:
                # 最终模型用 train+val 重拟合（正文与元数据显式披露）；测试集完全不参与。
                trva_a = np.sort(np.concatenate([tr_a, va_a]))
                fill_trva = feature_builder.train_fill(df, trva_a)
                Xtrva = X.iloc[trva_a].fillna(fill_trva)
                Xte = X.iloc[te_a].fillna(fill_trva)
                if b_col:
                    Xtrva = residual.attach_baseline(df, Xtrva, trva_a, b_col)
                    Xte = residual.attach_baseline(df, Xte, te_a, b_col)
                est, p_te = _fit_predict(
                    name, Xtrva, y[trva_a], Xte, seed,
                    baseline_col=b_col, params=best_params)
                m_te = evaluator.regression_metrics(
                    y[te_a], p_te, crosses_zero=crosses)
                if b_col:
                    m_te.update(residual.fold_baseline_metrics(
                        y[te_a], p_te, np.asarray(Xte[b_col], float),
                        crosses_zero=crosses))
                else:
                    m_te.update(rmse_l0=np.nan, skill_score=np.nan)
            else:
                est = best_est_tr
                p_te = p_te_norefit
                m_te = dict(m_te_nr)

            elapsed = time.perf_counter() - t0
            m = dict(m_te)
            m.update(
                target=tgt, model=name, protocol=protocol,
                baseline_col=b_col or "",
                verdict=residual.verdict(m.get("skill_score", np.nan),
                                         bool(b_col)),
                refit_train_val=bool(refit_train_val),
                n_train=int(len(tr_a)), n_val=int(len(va_a)),
                n_test=int(len(te_a)), n_trials=len(trials),
                best_params=_params_json(best_params),
                selection="val_" + TUNE_SCORE,
                val_r2=float(best_va.get("r2", np.nan)),
                val_rmse=float(best_va.get("rmse", np.nan)),
                val_mae=float(best_va.get("mae", np.nan)),
                val_rmse_l0=float(best_va.get("rmse_l0", np.nan)),
                val_skill_score=float(best_va.get("skill_score", np.nan)),
                norefit_r2=float(m_te_nr.get("r2", np.nan)),
                norefit_rmse=float(m_te_nr.get("rmse", np.nan)),
                norefit_mae=float(m_te_nr.get("mae", np.nan)),
                norefit_bias=float(m_te_nr.get("bias", np.nan)),
                norefit_skill_score=float(m_te_nr.get("skill_score", np.nan)),
                elapsed_s=round(elapsed, 2))
            rows.append(m)
            fitted[(name, tgt)] = est

            test_parts.append(pd.DataFrame({
                "target": tgt, "model": name, "fold": 0, "split": "test",
                "refit_train_val": bool(refit_train_val),
                "molecule": mol[te_a], "T/K": temp[te_a],
                "y_true": y[te_a], "y_pred": p_te,
                "residual": p_te - y[te_a],
            }))
            test_norefit_parts.append(pd.DataFrame({
                "target": tgt, "model": name, "fold": 0, "split": "test_norefit",
                "refit_train_val": False,
                "molecule": mol[te_a], "T/K": temp[te_a],
                "y_true": y[te_a], "y_pred": p_te_norefit,
                "residual": p_te_norefit - y[te_a],
            }))
            val_parts.append(pd.DataFrame({
                "target": tgt, "model": name, "fold": 0, "split": "val",
                "refit_train_val": False,
                "molecule": mol[va_a], "T/K": temp[va_a],
                "y_true": y[va_a], "y_pred": best_pva,
                "residual": best_pva - y[va_a],
            }))
            if verbose:
                say(f"    {tgt:>13s} | {name:<18s} "
                    f"val RMSE={best_va['rmse']:8.3f} | "
                    f"norefit RMSE={m_te_nr['rmse']:8.3f} | "
                    f"test RMSE={m['rmse']:8.3f} (R²={m['r2']:+.4f}) "
                    f"{elapsed:5.1f}s")

    metrics = pd.DataFrame(rows)
    cols = ["target", "model", "protocol", "baseline_col", "verdict",
            "refit_train_val",
            "n", "r2", "rmse", "rmse_l0", "skill_score", "mae", "bias",
            "max_abs", "mape",
            "norefit_r2", "norefit_rmse", "norefit_mae", "norefit_bias",
            "norefit_skill_score",
            "val_r2", "val_rmse", "val_mae",
            "val_rmse_l0", "val_skill_score", "n_train", "n_val", "n_test",
            "n_trials", "best_params", "selection", "elapsed_s"]
    metrics = metrics[[c for c in cols if c in metrics]]
    empty_pred = pd.DataFrame(columns=["target", "model", "fold",
                                       "split", "refit_train_val",
                                       "molecule", "T/K",
                                       "y_true", "y_pred", "residual"])
    test_preds = (pd.concat(test_parts, ignore_index=True) if test_parts
                  else empty_pred.copy())
    test_norefit_preds = (pd.concat(test_norefit_parts, ignore_index=True)
                          if test_norefit_parts else empty_pred.copy())
    val_preds = (pd.concat(val_parts, ignore_index=True) if val_parts
                 else empty_pred.copy())
    if return_norefit_preds:
        return metrics, test_preds, val_preds, fitted, test_norefit_preds
    return metrics, test_preds, val_preds, fitted


# ------------------------------------------------------------------ 稳定性
def repeat_random(df: pd.DataFrame, X: pd.DataFrame,
                  models: list[str], targets: list[str],
                  n_repeats: int, verbose: bool = True,
                  logger=None) -> pd.DataFrame:
    """重复随机划分 N 次，给出 R² 的均值 ± SD。

    只对调用方指定的模型做（通常选 RF / XGB），因为 GPR 与 NN 重复 10 次
    的边际信息很少，代价却高。
    """
    say = logger or print
    rows = []
    for tgt in targets:
        # 与 run_benchmark 同口径：只在有标签的行上划分，并沿用同一份
        # 逐目标残差配置，否则稳定性分析会和主结果不是同一个模型。
        b_col = RESIDUAL_BASELINE.get(tgt)
        idx = np.flatnonzero(np.isfinite(df[tgt].to_numpy(float)))
        y = df[tgt].to_numpy(float)[idx]
        for name in pruning.active_models(tgt, models):
            vals = []
            for k in range(n_repeats):
                tr, te = random_holdout(len(idx), seed=RANDOM_STATE + k)
                Xtr, Xte = _prepare_fold(df, X, idx[tr], idx[te], b_col)
                _, p = _fit_predict(name, Xtr, y[tr], Xte,
                                    RANDOM_STATE + k, baseline_col=b_col)
                vals.append(evaluator.regression_metrics(
                    y[te], p, TARGETS[tgt]["crosses_zero"])["r2"])
            arr = np.array(vals)
            rows.append(dict(target=tgt, model=name, n_repeats=n_repeats,
                             r2_mean=float(arr.mean()), r2_sd=float(arr.std()),
                             r2_min=float(arr.min()), r2_max=float(arr.max())))
            if verbose:
                say(f"    {tgt:>13s} | {name:<18s} "
                    f"R² = {arr.mean():.4f} ± {arr.std():.4f} "
                    f"[{arr.min():.4f}, {arr.max():.4f}]")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 落盘
def save_best_models(metrics: pd.DataFrame, fitted: dict,
                     protocol: str = "random",
                     model_dir=None,
                     score_col: str = "r2") -> pd.DataFrame:
    """每个目标保存最优模型，并写一份清单。

    ``score_col`` 默认用测试 R²，只适用于回顾性对照；三段划分必须传
    ``val_r2``：模型选择只能看验证集，测试集只用于最终报告，不能反过来挑模型。

    ``model_dir`` 为空时落到主口径（``outputs/models``）；分组口径传入
    ``config.MODEL_DIR_G``，两套模型互不覆盖。

    注意：分组口径下 fitted 里每个 (模型, 目标) 有 5 个折模型，这里存的是
    **折 R² 最接近折均值的那一折**的估计器（由 run_benchmark 挑好放进
    ``fitted[(model, target)]``）。折均 R² 最优不代表某一折的模型最好，因此
    这份 joblib 只作"可复现的单折样例"，不要拿它当生产模型；要复现某个折的
    结果，请重跑对应划分。
    """
    model_dir = model_dir or MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tgt in TARGET_ORDER:
        sub = metrics[(metrics["target"] == tgt)
                      & (metrics["protocol"] == protocol)]
        if sub.empty:
            continue
        if score_col not in sub.columns:
            raise KeyError(f"metrics 里没有选择列 {score_col!r}")
        minimize = ("rmse" in score_col.lower()) or ("mae" in score_col.lower())
        best = sub.loc[sub[score_col].idxmin() if minimize else sub[score_col].idxmax()]
        key = (best["model"], tgt)
        if key not in fitted:
            continue
        short = TARGETS[tgt]["short"]
        path = model_dir / f"model_{short}_{best['model']}.joblib"
        joblib.dump(fitted[key], path, compress=3)
        rows.append(dict(target=tgt, model=best["model"],
                         protocol=protocol,
                         selection=score_col,
                         val_r2=float(best.get("val_r2", np.nan)),
                         r2=float(best["r2"]), rmse=float(best["rmse"]),
                         path=str(path.relative_to(model_dir.parent))))
        # 同一目标只留当前最优这一个 joblib。否则换一次最优模型就会多一份
        # 残留文件，models/ 里会出现 7 个目标却躺着 8–9 个模型的情况，
        # 下游按文件名取模型时无法判断哪份是当前的。
        stale = [q for q in model_dir.glob(f"model_{short}_*.joblib") if q != path]
        for q in stale:
            q.unlink()
    return pd.DataFrame(rows)


def save_predictions(predictions: pd.DataFrame, path=None):
    """逐点预测存一份长表，作图的唯一数据源。"""
    path = path or (PRED_DIR / "predictions_test_random_split.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_model(path) -> object:
    """读回 ``save_best_models`` 落盘的 joblib。

    ``path`` 可以是绝对路径、相对项目根的路径（如
    ``outputs/models/model_Cp_xgboost.joblib``），或 ``best_models.csv`` 里
    那一列的相对路径（``models/model_Cp_xgboost.joblib``）。

    模型管道里含 ``model_zoo.SubsampleRegressor``，反序列化时 Python 必须能
    导入 ``triatomic_thermo`` 包本身。在项目外调用要先加路径::

        import sys; sys.path.insert(0, "<项目根>/src")
        from triatomic_thermo.trainer import load_model
        model = load_model("outputs/models/model_Cp_xgboost.joblib")
    """
    from pathlib import Path

    p = Path(path)
    if p.is_absolute() and p.exists():
        return joblib.load(p)
    for base in (MODEL_DIR.parent.parent, MODEL_DIR, MODEL_DIR.parent, Path.cwd()):
        cand = Path(base) / p
        if cand.exists():
            return joblib.load(cand)
    raise FileNotFoundError(f"找不到模型文件：{path}")


def predict_full_table(df: pd.DataFrame, X: pd.DataFrame, metrics: pd.DataFrame,
                       fitted: dict, protocol: str = "random",
                       seed: int = RANDOM_STATE) -> pd.DataFrame:
    """用每个目标的**最优模型**对全表逐行预测，落一份可直接用的结果表。

    与 ``predictions_test_random_split.csv`` 的区别：那个只有测试集（用于
    评估），这个覆盖全部 10256 行（用于查表/给下游用），并标出
    ``split`` = train / test，避免把训练段的拟合值当成泛化精度。

    缺失填补仍只用训练行统计量（复现同一套随机划分）。
    """
    rows = []
    for tgt in TARGET_ORDER:
        sub = metrics[(metrics["target"] == tgt)
                      & (metrics["protocol"] == protocol)]
        if sub.empty:
            continue
        best = sub.loc[sub["r2"].idxmax()]
        key = (best["model"], tgt)
        if key not in fitted:
            continue
        idx = np.flatnonzero(np.isfinite(df[tgt].to_numpy(float)))
        if protocol == "random":
            tr, _ = random_holdout(len(idx), seed=seed)
        else:
            tr = np.arange(len(idx))            # 分组口径：全表都是留出样本
        fill = feature_builder.train_fill(df, idx[tr])
        Xf = X.iloc[idx].fillna(fill)
        # 残差目标的最优模型内部需要 b(X)：附加载体列，估计器会自己 drop
        Xf = residual.attach_baseline(df, Xf, idx, RESIDUAL_BASELINE.get(tgt))
        p = np.asarray(fitted[key].predict(Xf), float)
        is_test = np.ones(len(idx), bool)
        is_test[tr] = False if protocol == "random" else True
        rows.append(pd.DataFrame({
            "target": tgt, "model": best["model"],
            "molecule": df["molecule"].to_numpy()[idx],
            "T/K": df["T/K"].to_numpy(float)[idx],
            "y_true": df[tgt].to_numpy(float)[idx],
            "y_pred": p, "residual": p - df[tgt].to_numpy(float)[idx],
            "split": np.where(is_test, "test", "train"),
        }))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out.to_csv(PRED_DIR / "predictions_full_table.csv", index=False,
                   encoding="utf-8-sig")
    return out


def save_residual_report(tables: dict[str, pd.DataFrame], out_dir=None):
    """逐目标诊断表（CSV + Markdown），把负结果显式列出来。

    ``tables`` 是 ``{口径名: metrics}``，通常传主口径与分组口径两份。
    只有登记了 ``RESIDUAL_BASELINE`` 的目标才参与 SS 比较；其余目标在
    报告里单列一节，说明为什么没迁。
    """
    out_dir = Path(out_dir or METRIC_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = {"target", "model", "baseline_col", "rmse_l0", "rmse",
              "skill_score", "verdict"}
    parts = []
    for source, m in tables.items():
        if m is None or m.empty or not needed.issubset(m.columns):
            continue
        sub = m[["target", "model", "baseline_col", "rmse_l0", "rmse",
                 "skill_score", "verdict"]].copy()
        sub.insert(0, "source", source)
        parts.append(sub)
    if not parts:
        return None

    rep = pd.concat(parts, ignore_index=True)
    rep.to_csv(out_dir / RESIDUAL_REPORT, index=False, encoding="utf-8-sig")

    lines = [
        "# 残差学习逐目标诊断",
        "",
        "基线 `b(X)` 取 `cp_harmonic` / `s_harmonic`，只由光谱常数与 T 算出，"
        "不含目标值，测试行可算，不构成标签泄漏。",
        "模型拟合 `y − b(X)`，预测时加回 `b(X)`；"
        "`SS = 1 − MSE_ML / MSE_L0`，L0 为解析基线直接当预测。",
        "SS > 0 才算模型学到了解析式给不了的东西。",
        "",
    ]
    for t in TARGET_ORDER:
        if t not in RESIDUAL_BASELINE:
            continue
        sub = rep[rep["target"] == t]
        if sub.empty:
            continue
        lines += [f"## {t}（基线 `{RESIDUAL_BASELINE[t]}`）", "",
                  "| 口径 | 模型 | RMSE_L0 | RMSE_ML | SS | 判定 |",
                  "|---|---|---:|---:|---:|---|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['source']} | {r['model']} | {r['rmse_l0']:.3f} | "
                f"{r['rmse']:.3f} | {r['skill_score']:+.4f} | {r['verdict']} |")
        lines.append("")

    others = [t for t in TARGET_ORDER if t not in RESIDUAL_BASELINE]
    lines += ["## 未启用残差的目标（保持直接回归）", "",
              "这些目标没有对应的解析基线列，逐个判定后不迁移：", ""]
    lines += [f"- `{t}`" for t in others] + [""]

    neg = rep[rep["verdict"] == "负结果"]
    lines += ["## 负结果（SS ≤ 0）", ""]
    if neg.empty:
        lines += ["本次无负结果。", ""]
    else:
        lines += ["| 目标 | 口径 | 模型 | SS |", "|---|---|---|---:|"]
        for _, r in neg.iterrows():
            lines.append(f"| {r['target']} | {r['source']} | {r['model']} "
                         f"| {r['skill_score']:+.4f} |")
        lines.append("")

    md = out_dir / "residual_baseline_report.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return md


__all__ = ["run_benchmark", "run_benchmark_three_way", "repeat_random",
           "save_best_models", "save_predictions", "predict_full_table",
           "save_residual_report"]
