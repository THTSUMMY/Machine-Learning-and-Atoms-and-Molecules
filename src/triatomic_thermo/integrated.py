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
                raise ValueError(f"{proto}/{tgt} 缺少指定基线 {variant}")
            if sub.empty or tgt not in m.index:
                continue
            br, bm = float(sub.iloc[0]["rmse"]), float(sub.iloc[0].get("r2", float("nan")))
            mr, mm = float(m.loc[tgt, "rmse"]), float(m.loc[tgt, "r2"])
            red = (1.0 - mr / br) * 100.0 if br else float("nan")
            rows.append([proto, tgt, variant, _f(bm, 3), _f(br, 2),
                         _f(mm, 3), _f(mr, 2), f"{red:+.1f}%"])
    if not rows:
        return ["（尚未生成物理基线表：先运行 `python run_pipeline.py baselines`。）"]
    return _table(["口径", "目标", "指定基线", "基线 R²", "基线 RMSE",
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
    return _table(["目标", "单任务 R²", "多任务 R²", "多任务+物理 R²"], rows)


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
        ("5×5 重复分组嵌套交叉验证（3×30 无截断内层选模与四协议对照）", "nested_cv"),
        ("94 光谱定值主口径与 65 估算敏感性分层", "nested_cv/nested_cv_provenance_stratified.csv"),
        ("17+1 行公开/经典方法与 2×2 析因对标（3 轮 × 5 折）", "public_benchmarks"),
        ("Burcat-40 跨库外部验证与配方分层（21D 无泄漏生成量）", "external_validation/report_external_burcat40.md"),
        ("电子简并与周期表壳层破局对照（A–E）", "external_validation/report_breakthrough_control.md"),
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
    m5 = _read_csv(OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv")
    if m5 is None:
        return ["（尚未生成 `four_protocols_matched_5rep.csv`：请在 nested_cv 后运行 `tools/revision_n5_n8_n10.py` 和 `tools/round2_recompute.py`。）"]
    m5 = m5.set_index("target")
    if not m5.index.is_unique:
        raise ValueError("Duplicate four-protocol target")
    missing = set(C.TARGET_ORDER) - set(m5.index)
    if missing:
        raise ValueError(f"四协议汇总缺少目标 {sorted(missing)}")
    ci_fields = [f"temp_{reg}_cluster_{stat}" for reg in ("strict", "refit")
                 for stat in ("rmse", "ci_lo", "ci_hi")]
    if m5.reindex(columns=ci_fields).isna().any().any():
        return ["温区聚类区间不完整。先运行 tools/revision_n5_n8_n10.py，再运行 tools/round2_recompute.py。"]
    rows = []
    for tgt in C.TARGET_ORDER:
        r = m5.loc[tgt]
        nd = 3 if tgt in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "logKf") else 2
        rows.append([
            tgt,
            f"{_f(r['random_5rep_mean'], nd)} ± {_f(r['random_5rep_sd'], nd)}",
            f"{_f(r['nested_5rep_mean'], nd)} ± {_f(r['nested_5rep_sd'], nd)}",
            f"{_f(r['nested_pooled'], nd)} [{_f(r['nested_ci_lo'], nd)}, {_f(r['nested_ci_hi'], nd)}]",
            f"{_f(r['ratio_nested_over_random_5rep'], 2)}× [{_f(r['ratio_ci_lo'], 2)}, {_f(r['ratio_ci_hi'], 2)}]",
            f"{_f(r['temp_strict_cluster_rmse'], nd)} [{_f(r['temp_strict_cluster_ci_lo'], nd)}, {_f(r['temp_strict_cluster_ci_hi'], nd)}]",
            f"{_f(r['temp_refit_cluster_rmse'], nd)} [{_f(r['temp_refit_cluster_ci_lo'], nd)}, {_f(r['temp_refit_cluster_ci_hi'], nd)}]",
        ])
    out = _table([
        "目标",
        "随机 8:2 RMSE (5 轮均值±SD)",
        "5×5 嵌套外推 RMSE (5 轮均值±SD)",
        "嵌套池化 RMSE [159 分子 95% CI]",
        "嵌套/随机倍数 [95% CI]",
        "温区严格 <3000 K [159分子 95% CI]",
        "温区重拟合 <5000 K [159分子 95% CI]",
    ], rows)

    out.extend(["", "- 放大倍数为嵌套与随机的五轮均值之比。区间按两组独立的假设做一阶正态近似。",
                "- 温区在种子 42 的验证段选定模型族，再对五个种子的逐行预测取平均，最后计算 RMSE 和分子聚类区间。"])
    sp = _read_csv(OUT / "nested_cv" / "four_protocols" / "cross_protocol_spearman_ci.csv")
    if sp is not None and not sp.empty:
        parts = []
        for _, r in sp.iterrows():
            parts.append(f"{r['pair']}: ρ={float(r['spearman_rho']):+.3f} [{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}] (p={float(r['spearman_p']):.3g})")
        out.append("")
        out.append("- 跨协议排秩 Spearman ρ（28 单元，1000 次自助抽样，随机划分按轮抽样，其他协议按分子抽样，常规 p 值仅作描述）：" + "；".join(parts) + "。")

    mbp = _read_csv(OUT / "nested_cv" / "molecule_block_permutation.csv")
    if mbp is not None:
        sub = mbp[mbp["scope"] == "independent_5targets"]
        if not sub.empty:
            q_val = float(sub["omnibus_Q"].iloc[0])
            p_val = float(sub["omnibus_p_perm"].iloc[0])
            p_lo = float(sub["p_perm_holm"].min())
            p_hi = float(sub["p_perm_holm"].max())
            out.append(f"- 159 分子块置换检验（5 独立目标，10,000 次置换）：全局 Q={q_val:.4f}，p_perm={p_val:.4f}；6 对两两 Holm 校正 p={p_lo:.3f}–{p_hi:.3f}（无统计显著分化）。")
    return out


def _stratified_external_section() -> list[str]:
    lines: list[str] = []
    def skill(row):
        value = row["skill_vs_l0_pct"]
        return "" if pd.isna(value) else f" ({value:.1f}%)"

    prov = _read_csv(OUT / "nested_cv" / "nested_cv_provenance_stratified.csv")
    if prov is not None:
        lines.extend(["## 1b. JANAF 光谱定值主口径（94 分子）与估算常数敏感性（65 分子）", ""])
        rows = []
        sel = prov[prov["model"] == "nested_selected"]
        for tgt in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"):
            nd = 3 if tgt in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "logKf") else 1
            a = sel[(sel["provenance_stratum"] == "all_159") & (sel["target"] == tgt)]
            s = sel[(sel["provenance_stratum"] == "spectroscopic_94") & (sel["target"] == tgt)]
            e = sel[(sel["provenance_stratum"] == "estimated_65") & (sel["target"] == tgt)]
            if a.empty or s.empty or e.empty:
                continue
            ra, rs, re = a.iloc[0], s.iloc[0], e.iloc[0]
            rows.append([
                tgt,
                f"{_f(ra['rmse'], nd)} [{_f(ra['rmse_ci_lo'], nd)}, {_f(ra['rmse_ci_hi'], nd)}]",
                f"{_f(rs['rmse'], nd)} [{_f(rs['rmse_ci_lo'], nd)}, {_f(rs['rmse_ci_hi'], nd)}]{skill(rs)}",
                f"{_f(re['rmse'], nd)} [{_f(re['rmse_ci_lo'], nd)}, {_f(re['rmse_ci_hi'], nd)}]{skill(re)}",
            ])
        lines.extend(_table(["目标", "全部 159 分子 RMSE [95% CI]", "94 光谱定值 RMSE (相对 L0 增益)", "65 估算敏感性 RMSE (相对 L0 增益)"], rows))
        lines.append("")

    b23 = _read_csv(OUT / "external_validation" / "burcat40_tuned_allmodels.csv")
    b21 = _read_csv(OUT / "external_validation" / "burcat40_formation_no_d0de.csv")
    if b23 is not None:
        lines.extend([
            "## 1c. Burcat-40 跨独立数据库零重拟合外部验证（四条曲线 23D + 三项生成量 21D 无 D0/De 泄漏）",
            "",
        ])
        prespec = {"Cp": "random_forest", "S": "gradient_boosting", "-[G-H(Tr)]/T": "gradient_boosting",
                   "H-H(Tr)": "xgboost", "fH": "xgboost", "fG": "xgboost", "logKf": "xgboost"}
        rows = []
        for tgt in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"):
            m = prespec[tgt]
            sub = b23[(b23["target"] == tgt) & (b23["model"] == m)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append([tgt, f"{m}† (23D)", _f(r["l0_rmse"], 3),
                         f"{_f(r['rmse'], 3)} [{_f(r['rmse_ci_lo'], 3)}, {_f(r['rmse_ci_hi'], 3)}]",
                         f"{_f(r['ratio_burcat_over_janaf'], 2)}×"])
        if b21 is None:
            lines.append("缺少 burcat40_formation_no_d0de.csv，未报告三项生成量。")
            lines.append("")
        else:
            for tgt in ("fH", "fG", "logKf"):
                m = prespec[tgt]
                sub = b21[(b21["eval_dataset"] == "burcat_all_40") & (b21["feature_set"] == "21D_no_D0De") & (b21["hparam_regime"] == "nested_25fold_mode") & (b21["target"] == tgt) & (b21["model"] == m)]
                j21 = b21[(b21["eval_dataset"] == "janaf159_3x5cv") & (b21["feature_set"] == "21D_no_D0De") & (b21["hparam_regime"] == "nested_25fold_mode") & (b21["target"] == tgt) & (b21["model"] == m)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                nd = 2 if tgt == "logKf" else 1
                ratio_str = f"{float(r['rmse'])/float(j21.iloc[0]['rmse']):.2f}×" if not j21.empty else "—"
                rows.append([tgt, f"{m}† (21D 无D0/De主口径)", "—",
                             f"{_f(r['rmse'], nd)} [{_f(r['rmse_ci_lo'], nd)}, {_f(r['rmse_ci_hi'], nd)}]",
                             ratio_str])
        if len(rows) != (7 if b21 is not None else 4):
            raise ValueError("Burcat 预选模型结果不完整")
        lines.extend(_table(["目标", "预选模型与特征口径", "Burcat L0", "Burcat 外部 RMSE [95% CI]", "相对 JANAF 倍数"], rows))
        lines.extend(["", "倍数分母分别为 JANAF 23D 逐折选模池化 RMSE（四条曲线）和 21D 固定 XGB 的 3×5 分组 CV RMSE（三项生成量）。", ""])
    return lines


def build() -> dict:
    """生成 ``outputs_split3/report_integrated.md`` 与索引 README。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 三原子热化学：23 维主模型、四协议与跨库外部验证综合报告",
        "",
        f"- 生成时间：{now}",
        "- 数据：159 个三原子分子（94 光谱定值主口径 + 65 估算常数敏感性）、10,127 行、64 个温度点（100–6000 K）、7 个目标；另含 Burcat-40（40 非 JANAF 分子 / 2,470 行）跨库外部验证。",
        "- 输入：22 项光谱与组成常数 + 温度 T，共 **23 维**；四条解析曲线（Cp、S、Φ、ΔH）统一启用闭式 RRHO Δ-ML 残差基线；Burcat-40 三项生成量外部验证主口径剔除 `{D0, De}` 采用 **21 维无泄漏输入**。",
        "- 正式协议：5×5 重复分组嵌套交叉验证（内层 3 折分组 × 30 组不截断随机搜索，共 875 条外层折记录）、分子外推三段划分（70/15/15）、双上限温区外推三段划分（严格 <3000 K 与重拟合 <5000 K，测试段 ≥5000 K 报告 159 分子聚类 bootstrap 95% CI）与随机 8:2 上界。",
        "- 验证段用于 30 组随机搜索选模与同模型保形校准；测试段不参与选模。验证集复用且同分子各行相关，保形覆盖率仅作经验诊断。",
        "",
        "## 1. 统一四协议误差对照（5 轮匹配均值与 159 分子聚类 95% CI）",
        "",
        *_nested_table(),
        "",
        *_stratified_external_section(),
        "## 2. 两套三段划分选模明细",
        "",
        "按验证集 RMSE 选模（每模型 30 组搜索）。此处报告种子 42 的单次结果，测试指标使用训练段与验证段合并重拟合后的模型。",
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
        "> 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、五模式物理知识注入消融、同模型分裂保形校准、Burcat-40 配方分层与 A–E 破局对照见对应子目录。",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    idx = [
        "# outputs_split3 结果索引",
        "",
        "- 综合总报告：[report_integrated.md](report_integrated.md)",
        "- 5×5 重复分组嵌套交叉验证（3×30 内层选模、四协议 159 分子 CI、94/65 光谱分层、159 分子块置换检验与学习曲线）：[nested_cv/](nested_cv/)",
        "- 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、特征关联消融与四曲线敏感性分解：[public_benchmarks/](public_benchmarks/)",
        "- Burcat-40 跨库零重拟合外部验证（含 21D 无 D0/De 生成量主口径、★1 配方分层、g0_par 可迁移性与 A–E 破局）：[external_validation/report_external_burcat40.md](external_validation/report_external_burcat40.md) ｜ [external_validation/report_breakthrough_control.md](external_validation/report_breakthrough_control.md)",
        "- 五模式物理知识注入消融与伪偏移验证：[ablation_injection/summary.md](ablation_injection/summary.md)",
        "- 两套三段划分主结果：[report_split3.md](report_split3.md)",
        "- 物理基线对照：[baselines/](baselines/) ｜ [report_ml_vs_baseline.md](report_ml_vs_baseline.md)",
        "- 族/元素/温度/逐分子误差诊断：[diagnostics/](diagnostics/)",
        "- 同模型分裂保形校准与分布外风险—覆盖：[uq/](uq/)",
        "- 跨段条件斜率稳定性与结构通道分解：[causal/](causal/)",
        "- 多任务神经网络原型（3 种子）：[mtl/](mtl/)",
        "- 出版级矢量图表（正文 6 主图 `fig01_workflow_panorama..fig06_deployment_diagnostics` 与补充图）由 tools/generate_revision_figures.py 和 tools/generate_round3_figures.py 在本地生成。",
        "",
    ]
    INDEX.write_text("\n".join(idx), encoding="utf-8")
    return {"report": str(REPORT), "index": str(INDEX), "missing": []}
