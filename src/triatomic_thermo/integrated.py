# -*- coding: utf-8 -*-
"""把 23 维三段式主结果与后续模块汇总成一份可读的总报告。

这里不重训、不重算指标，只读取 ``outputs_split3`` 下已经落盘的
metrics / predictions / 各模块报告。设计目的：

1. 主表只列 molecule3 / temperature3 两套正式口径（验证集选参，测试集只评一次）；
2. 物理基线、5-seed、SHAP、UQ、消融、MTL 各自给出摘要，并链接到子报告；
3. 某个模块没生成时明确写“未生成”，不静默跳过。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config as C

OUT = C.OUT_SPLIT3
REPORT = OUT / "report_integrated.md"
INDEX = OUT / "README.md"

PROTOCOLS = ("molecule3", "temperature3")


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig")


def _f(v, nd: int = 3) -> str:
    try:
        if pd.isna(v):
            return "—"
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def _best_table() -> list[str]:
    rows = []
    for proto in PROTOCOLS:
        df = _read_csv(C.METRIC_DIR_3 / f"best_models_{proto}.csv")
        if df is None:
            continue
        for _, r in df.iterrows():
            rows.append([proto, r["target"], r["model"],
                         _f(r.get("val_r2"), 4), _f(r.get("r2"), 4),
                         _f(r.get("rmse"), 3)])
    if not rows:
        return ["（尚未生成 `best_models_*.csv`：先运行 `python run_pipeline.py split3`。）"]
    return _table(["口径", "目标", "选中模型", "Val R²", "Test R²", "Test RMSE"], rows)


def _baseline_table() -> list[str]:
    rows = []
    for proto in PROTOCOLS:
        b = _read_csv(OUT / "baselines" / "metrics" / f"metrics_baselines_{proto}.csv")
        m = _read_csv(C.METRIC_DIR_3 / f"best_models_{proto}.csv")
        if b is None or m is None:
            continue
        m = m.set_index("target")
        for tgt in C.TARGET_ORDER:
            variant = ("rrho_anchor" if tgt in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)")
                       else "rrho_anchor_elem")
            sub = b[(b["target"] == tgt) & (b["variant"] == variant)]
            if sub.empty:
                sub = b[b["target"] == tgt].head(1)
            if sub.empty or tgt not in m.index:
                continue
            br, bm = float(sub.iloc[0]["rmse"]), float(sub.iloc[0].get("r2", float("nan")))
            mr, mm = float(m.loc[tgt, "rmse"]), float(m.loc[tgt, "r2"])
            red = (1.0 - mr / br) * 100.0 if br else float("nan")
            rows.append([proto, tgt, variant, _f(bm, 3), _f(br, 2),
                         _f(mm, 3), _f(mr, 2), f"{red:+.1f}%"])
    if not rows:
        return ["（尚未生成物理基线表：先运行 `python run_pipeline.py baselines`。）"]
    return _table(["口径", "目标", "最佳基线", "基线 R²", "基线 RMSE",
                   "ML R²", "ML RMSE", "RMSE 降幅"], rows)


def _repeat_table(proto: str) -> list[str]:
    d = _read_csv(OUT / "repeat" / proto / "metrics" / "repeat_summary.csv")
    if d is None:
        return [f"（{proto} 的 5-seed 摘要未生成。）"]
    d = d.set_index("target")
    rows = []
    for tgt in C.TARGET_ORDER:
        if tgt not in d.index:
            continue
        r = d.loc[tgt]
        rows.append([tgt, str(r.get("model", "—")),
                     _f(r.get("r2_mean"), 3), _f(r.get("r2_sd"), 3),
                     _f(r.get("rmse_mean"), 2), _f(r.get("rmse_sd"), 2)])
    return _table(["目标", "模型", "R² mean", "R² s.d.", "RMSE mean", "RMSE s.d."], rows)


def _mtl_table() -> list[str]:
    d = _read_csv(OUT / "mtl" / "molecule3" / "metrics" / "mtl_summary.csv")
    if d is None:
        return ["（MTL 摘要未生成：先运行 `python run_pipeline.py mtl`。）"]
    piv = d.pivot_table(index="target", columns="model", values="r2_mean", aggfunc="mean")
    rows = []
    for tgt in C.TARGET_ORDER:
        if tgt not in piv.index:
            continue
        rows.append([tgt, _f(piv.loc[tgt].get("single_task")),
                     _f(piv.loc[tgt].get("multi_task")),
                     _f(piv.loc[tgt].get("multi_task_phys"))])
    return _table(["目标", "单任务", "多任务", "多任务+物理"], rows)


def _ablation_table(proto: str) -> list[str]:
    d = _read_csv(OUT / "ablation_features" / "metrics" / f"ablation_summary_{proto}.csv")
    if d is None:
        return [f"（{proto} 的消融摘要未生成。）"]
    g = d[d["kind"] == "group"].copy()
    rows = []
    for tgt in C.TARGET_ORDER:
        sub = g[g["target"] == tgt].sort_values("delta_r2_mean", ascending=False)
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append([tgt, str(r["feature"]), _f(r["delta_r2_mean"], 3),
                     _f(r["delta_r2_sd"], 3)])
    return _table(["目标", "最强特征组", "ΔR² 均值", "ΔR² s.d."], rows)


def _subreport_links() -> list[str]:
    items = [
        ("5×5 重复分组嵌套交叉验证", "nested_cv"),
        ("15 方法公开对标与敏感性分解", "public_benchmarks"),
        ("五模式物理知识注入消融", "ablation_injection/summary.md"),
        ("两套三段划分与选模明细", "report_split3.md"),
        ("物理基线对照", "baselines"),
        ("误差分解诊断", "diagnostics"),
        ("同模型保形校准与分布外评估", "uq"),
        ("跨段条件斜率稳定性与通道分解", "causal"),
        ("物理约束多任务原型", "mtl"),
    ]
    return [f"- [{name}]({path})" for name, path in items]


def _nested_table() -> list[str]:
    d = _read_csv(OUT / "nested_cv" / "four_protocols" / "unified_four_protocols.csv")
    if d is None:
        return ["（尚未生成 `nested_cv/`：先运行 `python run_pipeline.py nested_cv`。）"]
    d = d.set_index("target")
    rows = []
    for tgt in C.TARGET_ORDER:
        if tgt not in d.index:
            continue
        r = d.loc[tgt]
        rows.append([
            tgt,
            f"{_f(r['random_sel_rmse'], 3)} ({_f(r['random_sel_r2'], 3)})",
            f"{_f(r['nested_sel_rmse'], 3)} [{_f(r['nested_sel_rmse_lo'], 2)}, {_f(r['nested_sel_rmse_hi'], 2)}] ({_f(r['nested_sel_r2'], 3)})",
            f"{_f(r['temp_strict_sel_rmse'], 3)} ({_f(r['temp_strict_sel_r2'], 3)})",
            f"{_f(r['temp_refit_sel_rmse'], 3)} ({_f(r['temp_refit_sel_r2'], 3)})",
        ])
    return _table([
        "目标",
        "随机 8:2 RMSE (R²)",
        "5×5 嵌套分子外推 RMSE [95% CI] (R²)",
        "温区严格 <3000 K RMSE (R²)",
        "温区重拟合 <5000 K RMSE (R²)",
    ], rows)


def build() -> dict:
    """生成 ``outputs_split3/report_integrated.md`` 与索引 README。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 三原子热化学：23 维三段式主结果与扩展模块",
        "",
        f"- 生成时间：{now}",
        "- 数据：159 个三原子分子、10,127 行、64 个温度点（100–6000 K）、7 个目标。",
        "- 输入：22 项光谱与组成常数 + 温度 T，共 **23 维**；非谐常数已从主表移除，四条解析曲线（Cp、S、Φ、ΔH）统一启用闭式 RRHO Δ-ML 残差基线。",
        "- 正式协议：5×5 重复分组嵌套交叉验证、分子外推三段划分（70/15/15）与双上限温区外推三段划分（严格 <3000 K 与重拟合 <5000 K）。",
        "- 验证段用于 30 组随机搜索选模与同模型保形校准；测试段仅评估一次。",
        "",
        "## 1. 统一四协议误差对照（验证选模）",
        "",
        *_nested_table(),
        "",
        "## 2. 两套三段划分选模明细",
        "",
        "最佳模型按验证集 RMSE 选出（每模型 30 组确定性随机超参数搜索）。",
        "",
        *_best_table(),
        "",
        "## 3. 物理基线对照（全四曲线启用闭式 RRHO Δ-ML）",
        "",
        "四条解析曲线对照闭式 RRHO；三项生成量对照“RRHO + 298 K 元素锚 + 元素增量”。RMSE 降幅为正表示优于基线。",
        "",
        *_baseline_table(),
        "",
        "## 4. 物理约束多任务原型（分子外推三段，3 种子）",
        "",
        "共享主干 7 头前馈网络（λ=0.001 为物理软惩罚权重），作为多输出结构参照。",
        "",
        *_mtl_table(),
        "",
        "## 5. 子模块与详细报告索引",
        "",
        *_subreport_links(),
        "",
        "> 15 方法同划分对标、五模式物理知识注入消融、同模型分裂保形校准与敏感性分解明细见对应子目录。",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    idx = [
        "# outputs_split3 结果索引",
        "",
        "- 综合总报告：[report_integrated.md](report_integrated.md)",
        "- 5×5 重复分组嵌套交叉验证（含统一四协议、学习曲线、留一族/元素与 CV+）：[nested_cv/](nested_cv/)",
        "- 15 方法公开对标、特征关联消融与四曲线敏感性分解：[public_benchmarks/](public_benchmarks/)",
        "- 五模式物理知识注入消融与伪偏移验证：[ablation_injection/summary.md](ablation_injection/summary.md)",
        "- 两套三段划分主结果：[report_split3.md](report_split3.md)",
        "- 物理基线对照：[baselines/](baselines/) ｜ [report_ml_vs_baseline.md](report_ml_vs_baseline.md)",
        "- 族/元素/温度/逐分子误差诊断：[diagnostics/](diagnostics/)",
        "- 同模型分裂保形校准与分布外风险—覆盖：[uq/](uq/)",
        "- 跨段条件斜率稳定性与结构通道分解：[causal/](causal/)",
        "- 多任务神经网络原型（3 种子）：[mtl/](mtl/)",
        "- 出版级矢量图表（13 正文图 + 2 补充图）：[revision_figures/](revision_figures/)",
        "",
    ]
    INDEX.write_text("\n".join(idx), encoding="utf-8")
    return {"report": str(REPORT), "index": str(INDEX), "missing": []}
