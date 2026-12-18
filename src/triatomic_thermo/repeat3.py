"""5-seed 重复三段划分：固定 seed=42 选出的模型/超参，只重切分。

设计取舍
--------
这里**不**在每个 seed 上重新调参，而是固定 seed=42 在验证集上选出的
模型族与超参数，再在 5 个划分上重拟合。原因：

1. 目标是量化“划分/初始化”带来的方差，而不是再叠加一层调参方差；
2. 5 个 seed × 7 目标 × 30 组候选 × 2 协议会非常慢；
3. 固定超参不使用任何测试集信息，仍是泄漏受控的。

局限会在报告里写清楚：这是“固定模型选择下的划分稳定性”，不是完整的
嵌套 CV。temperature3 的切分本身与 seed 无关，5 个 seed 只反映模型初始化
和训练集顺序的随机性。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data_splitter, diagnostics, evaluator, feature_builder, residual
from . import trainer as T

SEEDS = (42, 43, 44, 45, 46)
REPEAT_DIR = C.OUT_SPLIT3 / "repeat"
PROTOCOLS = ("molecule3", "temperature3")


def _best(protocol: str) -> pd.DataFrame:
    return pd.read_csv(C.METRIC_DIR_3 / f"best_models_{protocol}.csv",
                       encoding="utf-8-sig")


def _fixed_params(protocol: str, target: str, model: str) -> dict:
    m = pd.read_csv(C.METRIC_DIR_3 / f"metrics_{protocol}.csv",
                    encoding="utf-8-sig")
    hit = m[(m["target"] == target) & (m["model"] == model)]
    if hit.empty:
        return {}
    raw = hit.iloc[0].get("best_params", "{}")
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return {}


def _split(df: pd.DataFrame, protocol: str, seed: int):
    if protocol == "molecule3":
        return data_splitter.molecule_holdout_three_way(df["molecule"], seed=seed)
    if protocol == "temperature3":
        return data_splitter.temperature_train_val_test(df["T/K"])
    raise ValueError(protocol)


def run_protocol(protocol: str, df: pd.DataFrame | None = None,
                 seeds: tuple[int, ...] = SEEDS,
                 verbose: bool = True) -> dict:
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    best = _best(protocol)
    out = REPEAT_DIR / protocol
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    rows, preds = [], []
    for seed in seeds:
        tr, va, te = _split(df, protocol, seed)
        X, cols = feature_builder.build_matrix(df)
        for _, b in best.iterrows():
            target, model = b["target"], b["model"]
            bcol = C.RESIDUAL_BASELINE.get(target)
            params = _fixed_params(protocol, target, model)

            y = df[target].to_numpy(float)
            # 与 split3 的最终模型一致：train+val 重拟合，test 只评估一次。
            fit = np.sort(np.concatenate([tr, va]))
            yfit = y[fit]
            ok = np.isfinite(yfit)
            Xfit, Xte = T._prepare_fold(df, X, fit, te, bcol)
            t0 = time.time()
            est, pred = T._fit_predict(
                model, Xfit[ok], yfit[ok], Xte, seed,
                baseline_col=bcol, params=params)
            pred = np.asarray(pred, float)
            m = evaluator.regression_metrics(
                y[te], pred,
                crosses_zero=bool(C.TARGETS[target]["crosses_zero"]))
            nrmse = (m["rmse"] / np.nanstd(y[te])
                     if np.nanstd(y[te]) > 0 else np.nan)
            rows.append({
                "protocol": protocol, "seed": seed, "target": target,
                "model": model, "n_train": int(ok.sum()),
                "n_test": int(len(te)), "r2": m["r2"], "rmse": m["rmse"],
                "mae": m["mae"], "bias": m["bias"], "max_abs": m["max_abs"],
                "mape": m["mape"], "nrmse": nrmse,
                "elapsed_s": time.time() - t0,
            })
            preds.append(pd.DataFrame({
                "protocol": protocol, "seed": seed, "target": target,
                "model": model, "split": "test",
                "molecule": df["molecule"].to_numpy()[te],
                "T/K": df["T/K"].to_numpy()[te],
                "y_true": y[te], "y_pred": pred,
                "residual": y[te] - pred,
            }))
        if verbose:
            print(f"  seed={seed}: {len(best)} 个目标完成", flush=True)

    met = pd.DataFrame(rows)
    prd = pd.concat(preds, ignore_index=True)
    met.to_csv(out / "metrics" / "repeat_metrics.csv", index=False,
               encoding="utf-8-sig")
    prd.to_csv(out / "predictions" / "repeat_test_predictions.csv",
               index=False, encoding="utf-8-sig")

    # 5 seed 的均值/标准差
    agg = met.groupby(["protocol", "target", "model"], as_index=False).agg(
        n_seed=("seed", "nunique"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"), nrmse_mean=("nrmse", "mean"),
        nrmse_sd=("nrmse", "std"), bias_mean=("bias", "mean"),
    )
    agg.to_csv(out / "metrics" / "repeat_summary.csv", index=False,
               encoding="utf-8-sig")

    # 误差分解：每个 seed 单独分解，再汇总 mean/sd
    tabs = []
    for seed in seeds:
        p = prd[prd["seed"] == seed]
        tab = diagnostics.decompose_predictions(p, df)
        for name in ("by_temperature", "by_family", "by_element"):
            t = tab[name].copy()
            t.insert(0, "seed", seed)
            tabs.append((name, t))
    diag_all = {}
    for name in ("by_temperature", "by_family", "by_element"):
        t = pd.concat([x for n, x in tabs if n == name], ignore_index=True)
        diag_all[name] = t
        t.to_csv(out / "metrics" / f"diagnostics_{name}.csv", index=False,
                 encoding="utf-8-sig")
    _write_report(out, protocol, met, agg, diag_all)
    return {"protocol": protocol, "dir": str(out), "n_seeds": len(seeds)}


def _write_report(out: Path, protocol: str, met: pd.DataFrame,
                  agg: pd.DataFrame, diag: dict[str, pd.DataFrame]) -> None:
    lines = [f"# 5-seed 重复划分：`{protocol}`", "",
             f"- seeds: {', '.join(str(s) for s in SEEDS)}",
             "- 固定 seed=42 在验证集上选出的模型族/超参数；每个 seed 只重切分",
             "  （temperature3 的切分与 seed 无关，seed 只改变模型初始化/训练顺序）。",
             "- 每个 seed 的测试集只评估一次，不参与拟合、填补或选参。", "",
             "## 测试集指标（均值 ± 标准差）", "",
             "| target | model | R² | RMSE | nRMSE |",
             "|---|---|---:|---:|---:|"]
    for _, r in agg.sort_values(["target"]).iterrows():
        lines.append(f"| {r['target']} | {r['model']} | "
                     f"{r['r2_mean']:.3f} ± {r['r2_sd']:.3f} | "
                     f"{r['rmse_mean']:.3g} ± {r['rmse_sd']:.3g} | "
                     f"{r['nrmse_mean']:.3f} ± {r['nrmse_sd']:.3f} |")
    lines += ["", "## 误差分解的稳定性", "",
              "每个 seed 的四类分解表在 `metrics/diagnostics_*.csv`；",
              "下面给出每个目标最差温度段的 nRMSE 跨 seed 波动。", ""]
    for target in met["target"].unique():
        t = diag["by_temperature"]
        t = t[t["target"] == target]
        if t.empty:
            continue
        g = t.groupby("T_bin", as_index=False)["nrmse"].mean()
        bad = g.sort_values("nrmse", ascending=False).iloc[0]
        sub = t[t["T_bin"] == bad["T_bin"]]["nrmse"]
        lines.append(f"- `{target}`: 最差段 {bad['T_bin']}，"
                     f"nRMSE {sub.mean():.3f} ± {sub.std(ddof=1):.3f}")
    lines += ["", "## 限制", "",
              "- 固定模型选择下的划分稳定性，不是完整嵌套 CV。",
              "- temperature3 的 5 个 seed 不是 5 个独立划分；它只量化模型随机性。",
              "- 测试集没有用于调任何东西；但验证集仍参与了模型选择。", ""]
    (out / "report_repeat.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(df: pd.DataFrame | None = None,
            seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    return [run_protocol(p, df=df, seeds=seeds) for p in PROTOCOLS]


if __name__ == "__main__":
    print(run_all())
