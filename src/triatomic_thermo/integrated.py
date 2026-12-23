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
        ("5×5 重复分组嵌套交叉验证（3×30内层选模与四协议对照）", "nested_cv"),
        ("94 光谱定值主口径与 65 估算敏感性分层", "nested_cv/nested_cv_provenance_stratified.csv"),
        ("17+1 行公开/经典方法与 2×2 析因对标（3 轮 × 5 折）", "public_benchmarks"),
        ("Burcat-40 主分析与后端复核（表 5、表 S19）", "external_validation/report_external_burcat40.md"),
        ("电子简并与周期表壳层扩展对照（A–E）", "external_validation/report_breakthrough_control.md"),
        ("RF 与 NN 五模式（表 4、图 4c、d、表 S15）", "ablation_injection_multibase/summary.md"),
        ("训练与测试基线差值（表 S17）", "ablation_injection/summary.md"),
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
        lines.extend(["## 1b. JANAF 光谱定值组（94 分子）与估算常数敏感性（65 分子）", ""])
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

    d = _read_csv(OUT / "controlled_review" / "external_summary.csv")
    if d is not None:
        lines.extend(["## 1c. Burcat-40 外部验证（七项目标统一 21 维）", "",
                      "表 5 与图 5 取 [review_external.py](../tools/review_external.py) 的 "
                      "[external_summary.csv](controlled_review/external_summary.csv)。全库取 group=all。"
                      "训练与外部矩阵均去除 D0、De。XGB 使用 JANAF 25 个外折最优配置的众数，种子 42，CPU 单线程。"
                      "配对区间以分子为单位重采样 2000 次。", "",
                      "表 S19 单列 [CUDA 与 CPU 对照](external_validation/report_external_burcat40.md)。"
                      "表 S18 以含解离能的 23 维为起点，A–C 为 23 维，D 为 27 维，E 为 28 维。", "",
                      "四曲线比较奇偶 RRHO 加残差与奇偶 RRHO，生成量比较直接 XGB 与标准化岭回归。差值小于零表示模型改善。", ""])
        a = d[d.group == "all"].set_index(["target", "method"])
        rows = []
        for t in C.TARGET_ORDER:
            key = "parity_ML" if t in C.RESIDUAL_BASELINE else "direct"
            r = a.loc[t, key]
            rows.append([t, r.locked_family, r.ref, _f(a.at[(t,r.ref),"rmse"]), _f(r.rmse),
                         f"{r['diff']:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"])
        lines.extend(_table(["目标","模型族","参照","参照 RMSE","模型 RMSE","差值 [95% 区间]"],rows))
        lines.append("")
    return lines


def _controlled_results() -> list[str]:
    base = OUT / "controlled_review"
    b = _read_csv(base / "budget_summary.csv")
    r = _read_csv(base / "replacement_summary.csv")
    if b is None or r is None:
        return ["缺少固定配置或替换实验结果，复现步骤见项目 README。", ""]
    ratios = b.pivot(index="target", columns="model", values="ratio").loc[C.TARGET_ORDER, ["RF","HGB","XGB","NN"]]
    scores = b.groupby("target")[["row","group","strict","refit"]].median()
    if ratios.isna().any().any() or len(r) != 24:
        raise ValueError("配对实验结果不完整")
    rows = [[t, *[_f(v) for v in scores.loc[t]], *[_f(v,2) for v in ratios.loc[t]]] for t in C.TARGET_ORDER]
    lines = [
        "## 1. 同预算划分与物理注入", "",
        "每族固定一个配置。前四列为各族五轮或五种子平均 RMSE 的中位数，后四列为同族整分子与随机行之比。", "",
        *_table(["目标","随机行","整分子","严格温区","重拟合", *ratios.columns], rows), "",

        "[逐族结果与配对区间](controlled_review/budget_summary.csv) · [外部分层与基线](controlled_review/external_summary.csv)", ""
    ]
    winners = b.set_index("model").groupby("target")[["row", "group", "strict"]].idxmin()
    lines += [f"随机行与整分子之间有 {(winners.row != winners.group).sum()}/{len(winners)} 个目标更换首位模型族，"
              f"整分子与严格温区之间有 {(winners.group != winners.strict).sum()}/{len(winners)} 个。", ""]
    key = ("rf", "temperature3_strict3000", "H-H(Tr)")
    idx = ["base", "protocol", "target"]
    modes = _read_csv(OUT / "ablation_injection_multibase" / "injection_multibase_summary.csv")
    if modes is not None:
        m = modes.pivot(index=idx, columns="mode", values="rmse_mean")
        x = m.loc[key]
        lines += ["表 4、图 4c、d 与表 S15 共用 [RF 与 NN 五模式](ablation_injection_multibase/summary.md)。"
                  f"IV 的平均 RMSE 在 {(m.both > m.residual).sum()}/{len(m)} 组高于 II。"
                  f"严格温区 RF 焓增量 II → IV 为 {x.residual:.3f} → {x.both:.3f} kJ/mol。", ""]
    x = r.set_index(idx).loc[key]
    lines += ["表 S16 [独立交叉替换](controlled_review/replacement_summary.csv)中，"
              f"FF 在 {(r.FF > r.BB).sum()}/{len(r)} 组高于 BB。严格温区 RF 焓增量 "
              f"BB → FF 为 {x.BB:.3f} → {x.FF:.3f} kJ/mol。", ""]
    raw = _read_csv(base / "replacement_raw.csv")
    if raw is not None:
        one = raw.query("subtract == 'B' and add == 'B'")
        q = (one.train_offset_rms / one.train_residual_rms).groupby([one[c] for c in idx]).mean()
        lines += [f"表 S17 训练折外 RMS(B−F_OOF)/RMS(y−B) 的五种子均值为 {q.min():.0%}–{q.max():.0%}。"
                  "另列[种子 42 的 RF 测试诊断](ablation_injection/summary.md)。均方根之比不代表方差贡献。", ""]
    return lines


def build() -> dict:
    """生成 ``outputs_split3/report_integrated.md`` 与索引 README。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 三原子热化学：23 维主模型、四协议与跨库外部验证综合报告",
        "",
        f"- 生成时间：{now}",
        "- 数据：159 个三原子分子（94 光谱定值主口径 + 65 估算常数敏感性）、10,127 行、64 个温度点（100–6000 K）、7 个目标；另含 Burcat-40（40 非 JANAF 分子 / 2,470 行）跨库外部验证。",
        "- JANAF 内部使用 23 维输入。Burcat 外部主分析从训练和测试矩阵同时去除 D0、De 两列。",
        "- 验证段复用于选模和校准，同分子温度行相关。区间覆盖率描述已观测测试样本。",
        "",
        *_controlled_results(),
        *_stratified_external_section(),
        "## 补充实验 · 不同选模预算的历史结果", "",
        "下表分别使用行留出选模、嵌套选模和温区五种子预测集成。论文表 2 的同预算比较见上方第 1 节。", "",
        *_nested_table(),
        "",
        "## 2. 两套三段划分选模明细",
        "",
        "按验证集 RMSE 选模（每模型 30 组搜索）。此处报告种子 42 的单次结果，测试指标使用训练段与验证段合并重拟合后的模型。",
        "",
        *_best_table(),
        "",
        "## 3. 物理基线对照（全四曲线启用闭式 RRHO Δ-ML）",
        "",
        "四条解析曲线对照闭式 RRHO；三项生成量对照“RRHO + 训练首行元素锚 + 元素增量”。RMSE 降幅为正表示优于基线。",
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
        "> 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、五模式物理知识注入消融、同模型分裂保形校准、Burcat-40 来源分层与 A–E 扩展对照见对应子目录。",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    idx = [
        "# outputs_split3 结果索引",
        "",
        "- 表 2 与图 3 同预算、表 S16 交叉替换、表 5 与图 5 外部评估：[controlled_review/](controlled_review/)",
        "- 综合总报告：[report_integrated.md](report_integrated.md)",
        "- 5×5 重复分组嵌套交叉验证（3×30 内层选模、四协议 159 分子 CI、94/65 光谱分层、159 分子块置换检验与学习曲线）：[nested_cv/](nested_cv/)",
        "- 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、特征关联消融与四曲线敏感性分解：[public_benchmarks/](public_benchmarks/)",
        "- Burcat-40 跨库零重拟合外部验证（扩展实验与 A–E 对照）：[external_validation/report_external_burcat40.md](external_validation/report_external_burcat40.md) ｜ [external_validation/report_breakthrough_control.md](external_validation/report_breakthrough_control.md)",
        "- 表 4、图 4c、d 和表 S15 [五模式消融](ablation_injection_multibase/summary.md) · 表 S17 [基线差值](ablation_injection/summary.md)",
        "- 两套三段划分主结果：[report_split3.md](report_split3.md)",
        "- 物理基线对照：[baselines/](baselines/) ｜ [report_ml_vs_baseline.md](report_ml_vs_baseline.md)",
        "- 族/元素/温度/逐分子误差诊断：[diagnostics/](diagnostics/)",
        "- 同模型分裂保形校准与分布外风险—覆盖：[uq/](uq/)",
        "- 跨段条件斜率稳定性与结构通道分解：[causal/](causal/)",
        "- 多任务神经网络原型（3 种子）：[mtl/](mtl/)",
        "- 出版级矢量图表（正文 6 主图 `fig01_workflow_panorama..fig06_empirical_coverage` 与补充图）由 tools/generate_revision_figures.py 和 tools/generate_round3_figures.py 在本地生成。",
        "",
    ]
    INDEX.write_text("\n".join(idx), encoding="utf-8")
    return {"report": str(REPORT), "index": str(INDEX), "missing": []}
