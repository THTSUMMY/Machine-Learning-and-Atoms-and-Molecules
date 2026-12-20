# -*- coding: utf-8 -*-
"""
不确定性 + 适用域（AD）：split conformal、OOD 分数、拒答曲线。

约定
----
* conformal 的校准集只用 **验证集**；测试集只在最后算覆盖率/宽度。
* OOD 的均值/协方差/kNN 只由 **训练集** 拟合；验证/测试只打分。
* 温度协议下验证段 3000–5000 K、测试段 ≥5000 K，二者不可交换；
  split conformal 的边际覆盖保证在这里**不成立**，报告必须如实写，
  不能把 0.90 的名义覆盖率当成已实现保证。
* 拒答用 OOD 分数排序（低分保留）；它不是因果机制，只是风险控制。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from . import config as C
from . import data_splitter, feature_builder

UQ_DIR = C.OUT_SPLIT3 / "uq"
ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def _split_indices(df: pd.DataFrame, protocol: str, seed: int = C.RANDOM_STATE):
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    if protocol == "molecule3":
        return data_splitter.molecule_holdout_three_way(mol, seed=seed)
    if protocol == "temperature3":
        return data_splitter.temperature_train_val_test(temp)
    raise ValueError(f"未知协议：{protocol}")


def _features(df: pd.DataFrame, tr: np.ndarray):
    X, cols = feature_builder.build_matrix(df)
    fill = feature_builder.train_fill(df, tr)
    X = X.fillna(fill)
    return X.to_numpy(float), cols, fill


def _conformal_quantile(resid: np.ndarray, alpha: float) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    r = np.abs(np.asarray(resid, float))
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return float("nan")
    # split conformal 的有限样本分位：ceil((n+1)(1-alpha))/n
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(r)[k - 1])


def _best(protocol: str) -> pd.DataFrame:
    return pd.read_csv(C.METRIC_DIR_3 / f"best_models_{protocol}.csv",
                       encoding="utf-8-sig")


def _preds(protocol: str, split: str) -> pd.DataFrame:
    return pd.read_csv(C.PRED_DIR_3 / f"predictions_{protocol}_{split}.csv",
                       encoding="utf-8-sig")


def _test_preds_for_conformal(protocol: str) -> tuple[pd.DataFrame, str]:
    """使用无重拟合（仅训练集拟合）测试预测，保证与验证段校准同属同一模型（回应 M5）。"""
    nr = C.PRED_DIR_3 / f"predictions_{protocol}_test_norefit.csv"
    if nr.exists():
        return pd.read_csv(nr, encoding="utf-8-sig"), "same_train_only_model"
    raise FileNotFoundError(f"缺少同模型校准所需的 {nr.name}，请先执行 python run_pipeline.py split3 --force")


def _ood_table(df: pd.DataFrame, protocol: str, seed: int = C.RANDOM_STATE):
    tr, va, te = _split_indices(df, protocol, seed)
    X, cols, _ = _features(df, tr)
    scaler = StandardScaler().fit(X[tr])
    Z = scaler.transform(X)

    # 协方差用收缩，避免 23 维小样本/共线导致奇异
    cov = np.cov(Z[tr], rowvar=False)
    eps = 1e-4
    cov = (1 - eps) * cov + eps * np.eye(cov.shape[0])
    mu = Z[tr].mean(axis=0)
    inv = np.linalg.pinv(cov)
    diff = Z - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv, diff)
    maha = np.sqrt(np.maximum(maha, 0.0))

    k = min(5, max(1, len(tr) - 1))
    nn = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(Z[tr])
    dist, _ = nn.kneighbors(Z)
    knn = dist.mean(axis=1)

    out = pd.DataFrame({
        "molecule": df["molecule"].to_numpy(),
        "T/K": df["T/K"].to_numpy(float),
        "ood_maha": maha, "ood_knn": knn,
        "split": "train",
    })
    out.loc[va, "split"] = "val"
    out.loc[te, "split"] = "test"
    out["ood_maha_log"] = np.log1p(out["ood_maha"])
    out["ood_knn_log"] = np.log1p(out["ood_knn"])
    return out, dict(cols=cols, n_train=len(tr), n_val=len(va), n_test=len(te))


def _risk_coverage(ood: np.ndarray, err: np.ndarray, n_grid: int = 21):
    """按 OOD 从低到高保留；返回 coverage, rmse 曲线。"""
    ok = np.isfinite(ood) & np.isfinite(err)
    o, e = ood[ok], np.abs(err[ok])
    if len(o) == 0:
        return pd.DataFrame(columns=["coverage", "n_retained", "rmse", "mae"])
    order = np.argsort(o)
    e = e[order]
    rows = []
    for frac in np.linspace(1.0, 0.5, n_grid):
        n = max(1, int(round(frac * len(e))))
        rows.append(dict(coverage=frac, n_retained=n,
                         rmse=float(np.sqrt(np.mean(e[:n] ** 2))),
                         mae=float(np.mean(e[:n]))))
    return pd.DataFrame(rows)


def run_protocol(protocol: str, df: pd.DataFrame | None = None,
                 force: bool = False) -> dict:
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    out = UQ_DIR / protocol
    out.mkdir(parents=True, exist_ok=True)

    best = _best(protocol)
    val = _preds(protocol, "val")
    test, conformal_mode = _test_preds_for_conformal(protocol)
    val = val.merge(best[["target", "model"]], on=["target", "model"], how="inner")
    test = test.merge(best[["target", "model"]], on=["target", "model"], how="inner")
    ood, meta = _ood_table(df, protocol)
    meta["conformal_model_match"] = conformal_mode

    # 逐目标 conformal（含完整 α 校准曲线与逐分子覆盖率，回应 M5 与 F-M）
    conf_rows = []
    mol_cov_rows = []
    rejection_rows = []
    ood_rows = []
    for tgt in C.TARGET_ORDER:
        b = best[best["target"] == tgt]
        if b.empty:
            continue
        model = b.iloc[0]["model"]
        v = val[(val["target"] == tgt) & (val["model"] == model)]
        t = test[(test["target"] == tgt) & (test["model"] == model)]
        if v.empty or t.empty:
            continue
        tm = t.merge(ood[["molecule", "T/K", "ood_maha", "ood_knn",
                          "ood_maha_log", "ood_knn_log", "split"]],
                     on=["molecule", "T/K"], how="left", validate="many_to_one")
        for alpha in ALPHAS:
            q = _conformal_quantile(v["residual"].to_numpy(float), alpha)
            abs_r = np.abs(t["residual"].to_numpy(float))
            cover = float(np.mean(abs_r <= q))
            width = 2.0 * q
            sd = float(np.nanstd(df[tgt].to_numpy(float)))
            conf_rows.append(dict(
                target=tgt, model=model, alpha=alpha, nominal=1.0 - alpha,
                conformal_mode=conformal_mode,
                n_cal=len(v), n_test=len(t),
                q=q, coverage=cover, width=width,
                width_norm=width / sd if sd > 0 else np.nan,
                mean_abs_resid=float(np.mean(abs_r)),
                mae=float(np.mean(abs_r)),
                rmse=float(np.sqrt(np.mean(t["residual"] ** 2))),
            ))
            if np.isclose(alpha, 0.10):
                for m_name, gm in t.groupby("molecule"):
                    mr = np.abs(gm["residual"].to_numpy(float))
                    mol_cov_rows.append(dict(
                        target=tgt, model=model, molecule=m_name,
                        n_rows=len(gm), q90=q,
                        coverage_90=float(np.mean(mr <= q)),
                        rmse=float(np.sqrt(np.mean(mr ** 2))),
                    ))
        # OOD 诊断：Spearman + 高误差 AUROC
        abs_err = np.abs(t["residual"].to_numpy(float))
        for score_col in ("ood_maha_log", "ood_knn_log"):
            s = tm[score_col].to_numpy(float)
            ok = np.isfinite(s) & np.isfinite(abs_err)
            if ok.sum() < 5:
                continue
            rho = float(spearmanr(s[ok], abs_err[ok]).statistic)
            thr = float(np.quantile(abs_err[ok], 0.90))
            y = (abs_err[ok] > thr).astype(int)
            auc = float(roc_auc_score(y, s[ok])) if y.min() != y.max() else np.nan
            ood_rows.append(dict(target=tgt, model=model, score=score_col,
                                 n=int(ok.sum()), spearman=rho,
                                 auroc_top10=auc, err_threshold=thr))
            rc = _risk_coverage(s, tm["residual"].to_numpy(float))
            rc["target"] = tgt
            rc["model"] = model
            rc["score"] = score_col
            rejection_rows.append(rc)

    conf = pd.DataFrame(conf_rows)
    mol_cov = pd.DataFrame(mol_cov_rows)
    ood_tab = pd.DataFrame(ood_rows)
    rej = (pd.concat(rejection_rows, ignore_index=True)
           if rejection_rows else pd.DataFrame())
    conf.to_csv(out / "conformal_summary.csv", index=False, encoding="utf-8-sig")
    mol_cov.to_csv(out / "per_molecule_coverage.csv", index=False, encoding="utf-8-sig")
    ood_tab.to_csv(out / "ood_summary.csv", index=False, encoding="utf-8-sig")
    rej.to_csv(out / "rejection_curves.csv", index=False, encoding="utf-8-sig")
    ood.to_csv(out / "ood_scores.csv", index=False, encoding="utf-8-sig")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    # 图
    from .plotting import plot_uq as PU
    from .plotting import plot_style as P
    with P.use_output(out / "figures", protocol):
        P.setup()
        PU.fig_conformal_coverage(conf)
        PU.fig_conformal_width(conf)
        PU.fig_risk_coverage(rej)
        PU.fig_ood_error(ood, test, best)
        PU.fig_ood_distribution(ood)
    (out / "report_uq.md").write_text(
        _report(protocol, conf, ood_tab, rej, meta), encoding="utf-8")
    return dict(protocol=protocol, n_conf=len(conf), n_ood=len(ood_tab),
                dir=str(out))


def _report(protocol, conf, ood, rej, meta) -> str:
    lines = [f"# 不确定性 + 适用域：`{protocol}`", "",
             f"- 训练 / 验证 / 测试行：{meta['n_train']} / {meta['n_val']} / "
             f"{meta['n_test']}",
             "- 验证集兼用于选模和校准，同一分子的温度行也存在相关性。覆盖率仅作经验诊断。OOD 统计量仅用训练集拟合。",
             ""]
    if not conf.empty:
        c = conf[conf["alpha"] == 0.10]
        lines += ["## Split conformal（名义 90%）", "",
                  "| target | model | q | 覆盖率 | 宽度 | 归一化宽度 |",
                  "|---|---|---:|---:|---:|---:|"]
        for _, r in c.iterrows():
            lines.append(f"| {r['target']} | {r['model']} | {r['q']:.3g} | "
                         f"{r['coverage']:.3f} | {r['width']:.3g} | "
                         f"{r['width_norm']:.3f} |")
        if protocol == "temperature3":
            lines += ["", "> 温度协议的验证段（3000–5000 K）与测试段（≥5000 K）"
                      "不可交换，边际覆盖保证不成立；表中覆盖率是实测值，不是保证。", ""]
        else:
            lines += ["", "> 整分子协议的训练/验证/测试分子互不重叠；"
                      "覆盖率仍是实测值，不是分布无关保证。", ""]
    if not ood.empty:
        a = ood.pivot_table(index="target", columns="score",
                            values="auroc_top10")
        s = ood.pivot_table(index="target", columns="score",
                            values="spearman")
        lines += ["## OOD 是否真的挑出高误差", "",
                  "| target | Mahalanobis AUROC | kNN AUROC | "
                  "Mahalanobis ρ | kNN ρ |",
                  "|---|---:|---:|---:|---:|"]
        for tgt in a.index:
            lines.append(
                f"| {tgt} | {a.loc[tgt].get('ood_maha_log', np.nan):.3f} | "
                f"{a.loc[tgt].get('ood_knn_log', np.nan):.3f} | "
                f"{s.loc[tgt].get('ood_maha_log', np.nan):+.3f} | "
                f"{s.loc[tgt].get('ood_knn_log', np.nan):+.3f} |")
        lines += ["", "AUROC 以“绝对误差 > 测试集 90 分位”为正类；"
                  "0.5 表示 OOD 分数与误差无关。两个分数都没有在所有目标上",
                  "稳定超过 0.5，因此本报告不把 OOD 当作已验证的可靠性门控。", ""]
    if not rej.empty:
        lines += ["## 拒答曲线", "",
                  "按 OOD 从低到高保留测试行；覆盖率 1.0 即不拒答。"
                  "曲线在 `rejection_curves.csv`，每目标 21 个点。", ""]
    lines += ["## 限制", "",
              "- 这是 split conformal，不是全分布无分布保证；分布漂移下会失效。",
              "- OOD 分数是特征空间距离，不区分“化学上不可能”和“只是训练集没覆盖”。",
              "- 拒答阈值必须在部署前固定；本报告没有用测试集调阈值。", ""]
    return "\n".join(lines)


def run_all(force: bool = False) -> list[dict]:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    return [run_protocol(p, df=df, force=force)
            for p in ("molecule3", "temperature3")]


__all__ = ["ALPHAS", "UQ_DIR", "run_protocol", "run_all"]
