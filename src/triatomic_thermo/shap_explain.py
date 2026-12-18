# -*- coding: utf-8 -*-
"""SHAP 可解释性：对三段划分选出的最优模型做全局与局部归因。

设计边界
--------
* 只解释**已经落盘、已经在测试集上评估过**的最优模型；不重训、不调参。
* 背景样本只从训练段抽（``molecule3`` 是训练分子，``temperature3`` 是
  <3000 K 的行）；测试行只做被解释样本，绝不进入背景。
* 连续目标解释模型 ``predict`` 的原尺度输出，单位见 ``TARGETS[target]``。
* 四条热力学曲线（Cp / S / Φ / H−H(Tr)）的模型是
  :class:`residual.ResidualRegressor`：内部估计器学的是 ``g = y - b``
  （b 分别为 cp_harmonic / s_harmonic / phi_rrho / H_rrho）。SHAP 值解释 g，
  但落盘时把 b 加回 base（``base_full = base_g + b``），因此
  ``base_full + ΣSHAP = y``；特征贡献仍是“残差 g 的贡献”，不是这些目标
  原始值的完整归因。三个生成量直接回归，SHAP 为全尺度。这样瀑布图的基线
  才是物理可读的全尺度值。
* 树模型（RF / GBR / HGB / XGB / ExtraTrees / DecisionTree）用
  ``TreeExplainer``；MLP / Pipeline / GPR 用 ``PermutationExplainer``。
  HGB 在 SHAP 0.52 的 TreeExplainer 里可用，但模型族变化时不要假定，
  统一按显式类型分派。

所有解释结果都做加性校验：``base + values.sum(axis=1)`` 必须等于被解释
模型的预测。校验不通过直接报错，不静默写图。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import config as C
from . import feature_builder, residual, trainer
from .data_splitter import (molecule_holdout_three_way,
                            temperature_train_val_test)
from .config import FEATURE_CN, TARGETS, TARGET_ORDER

try:  # 可选依赖：没装 SHAP 时，其他 stage 仍应能 import 本模块
    import shap
except Exception as _exc:  # pragma: no cover - 环境相关
    shap = None
    _SHAP_IMPORT_ERROR = _exc
else:
    _SHAP_IMPORT_ERROR = None


# ------------------------------------------------------------------ 数据结构
@dataclass
class ExplanationBundle:
    """一个 (protocol, target) 的 SHAP 结果。"""

    protocol: str
    target: str
    model: str
    feature_names: list[str]
    values: np.ndarray                 # (n, n_features)
    base_values: np.ndarray            # (n,)
    X: pd.DataFrame                    # 被解释的测试行（已填补）
    rows: pd.DataFrame                 # row_id/molecule/T/K/y_true/...
    y_true: np.ndarray
    y_pred: np.ndarray
    baseline: np.ndarray | None
    explainer: str
    background_n: int
    additivity_max_abs: float
    additivity_max_rel: float
    output_space: str
    best: dict

    def explanation(self):
        """转成 shap.Explanation，供 beeswarm / waterfall 使用。"""
        _require_shap()
        names = [FEATURE_CN.get(c, c) for c in self.feature_names]
        exp = shap.Explanation(
            values=np.asarray(self.values, float),
            base_values=np.asarray(self.base_values, float),
            data=np.asarray(self.X, float),
            feature_names=names,
        )
        exp.output_names = [self.target]
        return exp

    def importance(self) -> pd.DataFrame:
        v = np.asarray(self.values, float)
        mean_abs = np.nanmean(np.abs(v), axis=0)
        total = float(np.nansum(mean_abs))
        tab = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs": mean_abs,
            "mean": np.nanmean(v, axis=0),
            "std": np.nanstd(v, axis=0),
            "min": np.nanmin(v, axis=0),
            "max": np.nanmax(v, axis=0),
        })
        tab["share"] = tab["mean_abs"] / total if total > 0 else np.nan
        tab = tab.sort_values("mean_abs", ascending=False).reset_index(drop=True)
        tab.insert(0, "rank", np.arange(1, len(tab) + 1))
        tab.insert(0, "model", self.model)
        tab.insert(0, "target", self.target)
        tab.insert(0, "protocol", self.protocol)
        return tab

    def long_values(self) -> pd.DataFrame:
        """逐行逐特征的长表；可复现局部解释，不依赖 pickle。"""
        n, f = self.values.shape
        meta = self.rows.reset_index(drop=True)
        feat = np.tile(np.asarray(self.feature_names, object), n)
        frame = pd.DataFrame({
            "protocol": self.protocol,
            "target": self.target,
            "model": self.model,
            "row_id": np.repeat(meta["row_id"].to_numpy(), f),
            "molecule": np.repeat(meta["molecule"].to_numpy(), f),
            "T/K": np.repeat(meta["T/K"].to_numpy(float), f),
            "y_true": np.repeat(self.y_true, f),
            "y_pred": np.repeat(self.y_pred, f),
            "residual": np.repeat(self.y_pred - self.y_true, f),
            "baseline": (np.repeat(self.baseline, f)
                         if self.baseline is not None else np.nan),
            "base_value": np.repeat(self.base_values, f),
            "feature": feat,
            "feature_value": np.asarray(self.X, float).reshape(-1),
            "shap_value": np.asarray(self.values, float).reshape(-1),
        })
        return frame


# ------------------------------------------------------------------ 环境
def _require_shap():
    if shap is None:
        raise ImportError(
            "SHAP 未安装。请先运行：python -m pip install "
            '"shap[plots]==0.52.0"（或参见 requirements-shap.txt）'
        ) from _SHAP_IMPORT_ERROR


def _versions() -> dict:
    import sklearn
    import xgboost
    return {
        "python": platform.python_version(),
        "shap": getattr(shap, "__version__", None),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


# ------------------------------------------------------------------ 模型分派
def _inner_model(model):
    """ResidualRegressor 的内部估计器；其他模型原样返回。"""
    if isinstance(model, residual.ResidualRegressor):
        return model.estimator_
    return model


def _needs_permutation(model) -> bool:
    """True 表示 TreeExplainer 不适用，需要模型无关的置换解释器。"""
    from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.tree import DecisionTreeRegressor
    try:
        from xgboost import XGBRegressor
    except Exception:  # pragma: no cover
        XGBRegressor = ()  # type: ignore
    inner = _inner_model(model)
    return not isinstance(inner, (RandomForestRegressor, ExtraTreesRegressor,
                                  GradientBoostingRegressor,
                                  HistGradientBoostingRegressor,
                                  DecisionTreeRegressor, XGBRegressor))


def _pick_rows(y: np.ndarray, pred: np.ndarray, max_rows: int,
               seed: int) -> np.ndarray:
    """从有效测试行里选解释样本：极端误差行 + 典型行 + 随机补足。"""
    ok = np.flatnonzero(np.isfinite(y) & np.isfinite(pred))
    if len(ok) <= max_rows:
        return ok
    resid = np.abs(pred[ok] - y[ok])
    worst = int(ok[np.argmax(resid)])
    med = float(np.median(resid))
    typical = int(ok[np.argmin(np.abs(resid - med))])
    rng = np.random.default_rng(seed)
    rest = [i for i in ok if i not in (worst, typical)]
    take = rng.choice(rest, size=max_rows - 2, replace=False)
    return np.sort(np.unique(np.array([worst, typical, *take], dtype=int)))


def _explain_matrix(inner, Xs: pd.DataFrame, X_bg: pd.DataFrame,
                    feature_names: list[str], *, seed: int,
                    max_evals: int) -> dict:
    """对已拟合估计器做 SHAP，返回 values / base / 诊断信息。

    仅负责模型输入→输出的归因；不涉及 df、分子或残差基线。
    """
    _require_shap()
    Xs = Xs.reset_index(drop=True)
    X_bg = X_bg.reset_index(drop=True)
    if Xs.isna().any().any():
        raise ValueError("被解释矩阵仍有 NaN；请先用训练段中位数填补")
    explainer_name = ("TreeExplainer" if not _needs_permutation(inner)
                      else "PermutationExplainer")
    if explainer_name == "TreeExplainer":
        explainer = shap.TreeExplainer(inner)
        exp = explainer(Xs)
    else:
        bg = X_bg.sample(n=min(C.SHAP_BG_ROWS, len(X_bg)),
                         random_state=seed).reset_index(drop=True)
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        explainer = shap.Explainer(inner.predict, masker,
                                   algorithm="permutation", seed=seed)
        exp = explainer(Xs, max_evals=max_evals)

    values = np.asarray(exp.values, float)
    if values.ndim == 3:                 # 多输出时显式取第 0 个输出
        values = values[..., 0]
    base = np.asarray(exp.base_values, float)
    if base.ndim == 0:
        base = np.full(len(Xs), float(base))
    elif base.ndim > 1:
        base = base.reshape(len(Xs), -1)[:, 0]

    pred = np.asarray(inner.predict(Xs), float)
    if values.shape != (len(Xs), len(feature_names)):
        raise ValueError(
            f"SHAP 形状不匹配：values={values.shape}，期望 "
            f"{(len(Xs), len(feature_names))}；feature_names 长度="
            f"{len(feature_names)}")
    if base.shape != (len(Xs),):
        raise ValueError(f"base_values 形状不匹配：{base.shape}")

    recon = base + values.sum(axis=1)
    err = np.abs(recon - pred)
    scale = np.maximum(1.0, np.abs(pred))
    max_abs = float(np.nanmax(err)) if len(err) else 0.0
    max_rel = float(np.nanmax(err / scale)) if len(err) else 0.0
    # XGBoost TreeExplainer 在个别目标上会有 1e-4 量级的浮点残差；
    # 1e-3 相对容差约为 kJ/mol 目标的 0.1%，结构错误仍会被抓住。
    if not np.isfinite(max_abs) or max_rel > 1e-3:
        raise RuntimeError(
            "SHAP 加性校验失败：base + ΣSHAP 与模型预测不一致；"
            f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}。"
            "先检查特征顺序、dtype、模型输出空间与背景样本。")

    return dict(values=values, base=base, pred=pred,
                explainer=explainer_name,
                background_n=(0 if explainer_name == "TreeExplainer"
                              else min(C.SHAP_BG_ROWS, len(X_bg))),
                max_abs=max_abs, max_rel=max_rel)


# ------------------------------------------------------------------ 单目标
def _split_indices(df: pd.DataFrame, protocol: str):
    if protocol == "molecule3":
        return molecule_holdout_three_way(df["molecule"].to_numpy())
    if protocol == "temperature3":
        return temperature_train_val_test(df["T/K"].to_numpy(float))
    raise ValueError(f"未知 protocol：{protocol!r}（只支持 molecule3 / temperature3）")


def explain_target(df: pd.DataFrame, X: pd.DataFrame, columns: list[str],
                   protocol: str, best: dict, *, seed: int = C.RANDOM_STATE,
                   max_rows: int | None = None) -> ExplanationBundle:
    """解释一个 (protocol, target) 的最优模型。"""
    target = best["target"]
    model_name = best["model"]
    path = C.MODEL_DIR_3 / str(best["path"])
    model = trainer.load_model(path)

    tr, va, te = _split_indices(df, protocol)
    y_all = df[target].to_numpy(float)
    ok = np.isfinite(y_all)
    tr_ok = tr[ok[tr]]
    te_ok = te[ok[te]]
    if len(te_ok) == 0:
        raise ValueError(f"{protocol}/{target}: 测试集没有有效标签")

    # 缺失填补只用训练段统计量；测试段不参与任何统计。
    fill = feature_builder.train_fill(df, tr_ok)
    Xtr = X.iloc[tr_ok].fillna(fill).reset_index(drop=True)
    Xte = X.iloc[te_ok].fillna(fill).reset_index(drop=True)
    baseline_col = getattr(model, "baseline_col", None)
    b = (df[baseline_col].to_numpy(float)[te_ok]
         if baseline_col else None)

    # 先算全部测试行的预测，用于挑“最差/典型”局部样本。
    inner = _inner_model(model)
    pred_inner_all = np.asarray(inner.predict(Xte), float)
    pred_all = pred_inner_all + b if b is not None else pred_inner_all
    y_te = y_all[te_ok]
    if max_rows is None:
        max_rows = (C.SHAP_MAX_ROWS if not _needs_permutation(model)
                    else C.SHAP_PERM_ROWS)
    sel = _pick_rows(y_te, pred_all, max_rows, seed)
    if len(sel) == 0:
        raise ValueError(f"{protocol}/{target}: 无法选出解释样本")

    Xs = Xte.iloc[sel].reset_index(drop=True)
    res = _explain_matrix(inner, Xs, Xtr, columns, seed=seed,
                          max_evals=max(C.SHAP_MAX_EVALS, 2 * len(columns) + 1))

    y_true = y_te[sel]
    pred_g = res["pred"]
    base_g = res["base"]
    if b is not None:
        b_sel = np.asarray(b, float)[sel]
        base_full = base_g + b_sel
        pred_full = pred_g + b_sel
        output_space = f"全尺度 y；特征贡献 = 残差 g = y − {baseline_col}"
    else:
        b_sel = None
        base_full = base_g
        pred_full = pred_g
        output_space = "预测值 y"

    # 全尺度（y）的加性校验：base_full + ΣSHAP = b + g。
    recon = base_full + res["values"].sum(axis=1)
    err = np.abs(recon - pred_full)
    if np.nanmax(err) > 1e-4 * np.maximum(1.0, np.abs(pred_full)).max():
        raise RuntimeError(f"{protocol}/{target}: 全尺度 SHAP 加性校验失败")

    rows = pd.DataFrame({
        "row_id": np.asarray(te_ok)[sel],
        "molecule": df["molecule"].to_numpy()[te_ok][sel],
        "T/K": df["T/K"].to_numpy(float)[te_ok][sel],
        "split": "test",
    })
    return ExplanationBundle(
        protocol=protocol, target=target, model=model_name,
        feature_names=list(columns), values=res["values"],
        base_values=base_full, X=Xs, rows=rows, y_true=y_true,
        y_pred=pred_full, baseline=b_sel,
        explainer=res["explainer"], background_n=res["background_n"],
        additivity_max_abs=float(np.max(err)) if len(err) else 0.0,
        additivity_max_rel=res["max_rel"], output_space=output_space,
        best=dict(best),
    )


# ------------------------------------------------------------------ 落盘与报告
def _protocol_dir(protocol: str) -> Path:
    p = C.SHAP_DIR_3 / protocol
    (p / "metrics").mkdir(parents=True, exist_ok=True)
    (p / "figures").mkdir(parents=True, exist_ok=True)
    return p


def _save_bundle(bundle: ExplanationBundle, out_dir: Path) -> None:
    short = TARGETS[bundle.target]["short"]
    bundle.importance().to_csv(
        out_dir / "metrics" / f"shap_importance_{short}.csv",
        index=False, encoding="utf-8-sig")
    bundle.long_values().to_csv(
        out_dir / "metrics" / f"shap_values_{short}.csv",
        index=False, encoding="utf-8-sig")
    meta = {
        "protocol": bundle.protocol,
        "target": bundle.target,
        "model": bundle.model,
        "output_space": bundle.output_space,
        "feature_names": bundle.feature_names,
        "explainer": bundle.explainer,
        "background_n": bundle.background_n,
        "n_explained": int(len(bundle.rows)),
        "additivity_max_abs": bundle.additivity_max_abs,
        "additivity_max_rel": bundle.additivity_max_rel,
        "selection": bundle.best.get("selection"),
        "val_r2": float(bundle.best.get("val_r2", np.nan)),
        "test_r2": float(bundle.best.get("r2", np.nan)),
        "test_rmse": float(bundle.best.get("rmse", np.nan)),
        "versions": _versions(),
    }
    (out_dir / "metrics" / f"shap_meta_{short}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _top_rows(bundle: ExplanationBundle) -> pd.DataFrame:
    """最差误差行与典型误差行，用于 waterfall。"""
    resid = np.abs(bundle.y_pred - bundle.y_true)
    worst = int(np.argmax(resid))
    med = float(np.median(resid))
    typical = int(np.argmin(np.abs(resid - med)))
    return pd.DataFrame([
        dict(tag="worst", position=worst, **bundle.rows.iloc[worst].to_dict()),
        dict(tag="typical", position=typical,
             **bundle.rows.iloc[typical].to_dict()),
    ])


def _draw(bundle: ExplanationBundle, out_dir: Path) -> list[str]:
    """画 beeswarm / bar / 两个 waterfall / 一个 dependence。"""
    from .plotting import plot_shap as PS

    made: list[str] = []
    info = TARGETS[bundle.target]
    exp = bundle.explanation()
    with PS.use_output(out_dir / "figures", bundle.protocol):
        PS.setup()
        made += PS.fig_shap_beeswarm(exp, bundle.target, bundle.model,
                                     space=bundle.output_space)
        made += PS.fig_shap_bar(bundle.importance(), bundle.target,
                                bundle.model, space=bundle.output_space)
        for _, r in _top_rows(bundle).iterrows():
            made += PS.fig_shap_waterfall(exp, int(r["position"]),
                                          bundle.target, r["tag"],
                                          bundle.model,
                                          str(r["molecule"]),
                                          float(r["T/K"]),
                                          space=bundle.output_space)
        top = bundle.importance().iloc[0]["feature"]
        made += PS.fig_shap_dependence(exp, str(top), bundle.target,
                                       bundle.model,
                                       space=bundle.output_space)
    return made


def _global_heatmap(protocol: str, out_dir: Path) -> list[str]:
    from .plotting import plot_shap as PS
    import pandas as pd

    frames = []
    for target in TARGET_ORDER:
        short = TARGETS[target]["short"]
        p = out_dir / "metrics" / f"shap_importance_{short}.csv"
        if p.exists():
            frames.append(pd.read_csv(p, encoding="utf-8-sig"))
    if not frames:
        return []
    tab = pd.concat(frames, ignore_index=True)
    with PS.use_output(out_dir / "figures", protocol):
        PS.setup()
        return PS.fig_shap_global_heatmap(tab, protocol)


def _write_report(protocol: str, bundles: dict[str, ExplanationBundle],
                  out_dir: Path) -> Path:
    lines = [f"# SHAP 可解释性报告（{C.PROTOCOL_LABEL[protocol]['cn']}）", "",
             "SHAP 描述的是**已拟合模型**在给定背景分布下的输出归因，",
             "不是因果效应，也不替代测试集泛化指标。", "",
             "## 方法", "",
             "| 项目 | 设置 |", "|---|---|",
             f"| 解释对象 | 测试段最优模型（按验证集 R² 选择） |",
             f"| 输出 | 全尺度 y；四条热力学曲线的特征贡献是残差 g 的 SHAP，基线含解析项 b |",
             f"| 背景 | 训练段随机抽样，最多 {C.SHAP_BG_ROWS} 行；测试行不入背景 |",
             f"| 树模型 | TreeExplainer（精确、路径依赖） |",
             f"| 非树/管道模型 | PermutationExplainer，max_evals={C.SHAP_MAX_EVALS} |",
             f"| 加性校验 | base + ΣSHAP 与预测比对，超差即报错 |", ""]

    for target, b in bundles.items():
        info = TARGETS[target]
        if b.values.size:
            imp = b.importance()
        else:  # 复用缓存：从 CSV 重建报告表，不伪造 SHAP 矩阵
            short = info["short"]
            p = out_dir / "metrics" / f"shap_importance_{short}.csv"
            imp = (pd.read_csv(p, encoding="utf-8-sig") if p.exists()
                   else pd.DataFrame(columns=["rank", "feature", "mean_abs",
                                              "share"]))
        top = imp.head(5)
        test_r2 = float(b.best.get("r2", b.best.get("test_r2", np.nan)))
        val_r2 = float(b.best.get("val_r2", np.nan))
        rmse = float(b.best.get("rmse", b.best.get("test_rmse", np.nan)))
        n_expl = int(len(b.rows)) if len(b.rows) else int(
            b.best.get("n_explained", 0))
        lines += [f"## {info['cn']}（`{b.model}`）", "",
                  f"- 测试 R² = {test_r2:.4f}；"
                  f"验证 R² = {val_r2:.4f}；"
                  f"RMSE = {rmse:.3f} {info['unit']}",
                  f"- 解释器：{b.explainer}；样本 {n_expl} 行；"
                  + (f"背景 {b.background_n} 行" if b.background_n
                     else "背景不需要（TreeExplainer 直接用树结构）"),
                  f"- 输出空间：{b.output_space}",
                  f"- 最大加性误差：{b.additivity_max_abs:.3e}", "",
                  "| 排名 | 特征 | mean\\|SHAP\\| | 占比 |",
                  "|---|---:|---:|---:|"]
        for _, r in top.iterrows():
            lines.append(f"| {int(r['rank'])} | {FEATURE_CN.get(r['feature'], r['feature'])} "
                         f"| {r['mean_abs']:.4g} | {100*r['share']:.1f}% |")
        lines.append("")

    lines += ["## 读图与限制", "",
              "- `fig_shap_beeswarm`：每个点是一行测试样本；横轴为 SHAP 值，",
              "  颜色为该特征取值。分布越宽，说明该特征对该目标的影响越大。",
              "- `fig_shap_bar`：mean|SHAP| 的全局排名；相关性强的特征会分摊",
              "  归因，不能据此删除“看起来不重要”的物理量。",
              "- `fig_shap_waterfall_worst/typical`：单行解释；worst 是该目标",
              "  测试集绝对误差最大的行，typical 是误差最接近中位数的行。",
              "- 温度协议下测试段在 ≥5000 K，背景却在 <3000 K；SHAP 描述的",
              "  是“模型在训练分布背景上如何外推”，不是高温段的因果机制。",
              "- 整分子协议下测试分子完全未参与训练；SHAP 描述模型对“新分子”",
              "  的归因，但特征相关性仍可能让归因分摊到多个光谱常数。", ""]
    path = out_dir / "report_shap.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_protocol(protocol: str, *, force: bool = False,
                 logger=print) -> dict[str, ExplanationBundle]:
    """跑一套三段划分的 SHAP；只读模型与划分，不重训。"""
    _require_shap()
    if protocol not in ("molecule3", "temperature3"):
        raise ValueError("protocol 只支持 molecule3 / temperature3")
    out_dir = _protocol_dir(protocol)
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, columns = feature_builder.build_matrix(df)
    best_path = C.METRIC_DIR_3 / f"best_models_{protocol}.csv"
    if not best_path.exists():
        raise FileNotFoundError(
            f"缺 {best_path.name}；先跑 python run_pipeline.py split3 --force")
    best = pd.read_csv(best_path, encoding="utf-8-sig")

    bundles: dict[str, ExplanationBundle] = {}
    for _, row in best.iterrows():
        target = row["target"]
        short = TARGETS[target]["short"]
        imp_p = out_dir / "metrics" / f"shap_importance_{short}.csv"
        meta_p = out_dir / "metrics" / f"shap_meta_{short}.json"
        if not force and imp_p.exists() and meta_p.exists():
            try:
                meta_c = json.loads(meta_p.read_text(encoding="utf-8"))
                cached_model = meta_c.get("model")
                cached_features = meta_c.get("feature_names")
            except Exception:
                cached_model, cached_features = None, None
            if cached_model == row["model"] and cached_features == columns:
                logger(f"  复用 {protocol}/{target}（{short}）")
                # 复用时不重建 Explanation，只读表；报告用轻量占位
                continue
            logger(f"  重算 {protocol}/{target}（模型 {cached_model} → "
                   f"{row['model']}）")
        t0 = time.perf_counter()
        b = explain_target(df, X, columns, protocol, row.to_dict())
        _save_bundle(b, out_dir)
        made = _draw(b, out_dir)
        bundles[target] = b
        logger(f"  {protocol}/{target:>13s} | {b.model:<18s} "
               f"n={len(b.rows):3d} {b.explainer:<18s} "
               f"maxerr={b.additivity_max_abs:.2e} "
               f"{time.perf_counter()-t0:5.1f}s  figs={len(made)}")

    made = _global_heatmap(protocol, out_dir)
    logger(f"  全局热图：{len(made)//2} 张（PNG+PDF）")

    # 部分目标复用、部分新算时，报告仍需覆盖全部目标：把缓存补进来。
    for target, cached in _load_cached_bundles(protocol, out_dir).items():
        bundles.setdefault(target, cached)
    report = _write_report(protocol, bundles, out_dir)
    logger(f"  → {report}")
    return bundles


def _load_cached_bundles(protocol: str,
                         out_dir: Path) -> dict[str, ExplanationBundle]:
    """从落盘 CSV 重建报告所需的轻量 bundle（values 不重算）。"""
    bundles = {}
    for target in TARGET_ORDER:
        short = TARGETS[target]["short"]
        imp_p = out_dir / "metrics" / f"shap_importance_{short}.csv"
        meta_p = out_dir / "metrics" / f"shap_meta_{short}.json"
        if not imp_p.exists() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        imp = pd.read_csv(imp_p, encoding="utf-8-sig")
        # 只填报告/画图需要的字段；不伪造 SHAP 矩阵
        bundles[target] = ExplanationBundle(
            protocol=protocol, target=target, model=meta["model"],
            feature_names=meta["feature_names"],
            values=np.zeros((0, len(meta["feature_names"]))),
            base_values=np.zeros(0), X=pd.DataFrame(),
            rows=pd.DataFrame({"row_id": []}), y_true=np.zeros(0),
            y_pred=np.zeros(0), baseline=None, explainer=meta["explainer"],
            background_n=meta["background_n"],
            additivity_max_abs=meta["additivity_max_abs"],
            additivity_max_rel=meta["additivity_max_rel"],
            output_space=meta["output_space"], best=meta)
    return bundles


def run_all(*, force: bool = False, logger=print) -> None:
    for protocol in ("molecule3", "temperature3"):
        logger("")
        logger("=" * 78)
        logger(f"[SHAP] {protocol}")
        logger("=" * 78)
        run_protocol(protocol, force=force, logger=logger)


__all__ = ["ExplanationBundle", "explain_target", "run_protocol", "run_all"]
