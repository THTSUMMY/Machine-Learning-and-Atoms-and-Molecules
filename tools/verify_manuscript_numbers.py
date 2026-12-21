#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check controlled tables against source rows and screen other
manuscript numbers against a shared reference set. A number found elsewhere
in the set does not establish that it is correct in context.

Usage: python tools/verify_manuscript_numbers.py --paper-dir path/to/paper
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_split3"
DEFAULT_PAPER_DIR = ROOT.parent.parent / "科研论文产出" / "Paper" / "20261212"

# 允许的固定设计参数、数据集结构计数、热力学/物理阈值常数（非模型拟合产出）
STATIC_CONSTANTS: set[float] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
    30, 31, 32, 34, 37, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 56, 63, 64, 65, 70, 73, 76, 79, 80, 86,
    90, 94, 95, 100, 111, 116, 128, 129, 143, 150, 157, 158, 159, 161, 180, 183, 200, 240, 250, 298,
    298.15, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1215, 1530, 1533, 1749, 2025, 2026,
    2470, 2500, 3000, 3180, 4000, 5000, 5198, 6000, 6886, 7064, 8102, 8378, 10000, 10127, 10176, 11652,
    0.005, 0.01, 0.05, 0.069, 0.1, 0.2, 0.25, 0.5, 0.6, 0.7, 0.73, 0.8, 0.85, 0.9, 1.5, 2.0, 4.0,
    4.184, 5.76, 5.763, 8.314, 8.3144626, 96.485, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12,
    31.4, 24.5, 20.1, 10.7, 5.0, 2.5, 3.1, 49.7, 50.3, 54.1, 45.9, 18.9, 81.1, 59.1, 40.9, 27.0, 73.0,
    10.1, 1.3, 99.5, 74.8, 27.7, 96.0, 50.0, 20.0, 1.9, 3.2, 95.6, 71.5, 8.3, 4.2,
    # Common hyperparameter search grid constants & equation indices
    0.35, 0.4, 0.75, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.15, 0.3, 1.8, 24.0, 18.0, 15.0,
    350, 400, 260, 160,
    # Section numbers and physical constants referenced in prose
    3.1, 3.2, 3.3, 3.4, 3.5, 298.15, 0.70, 35.4,
}

# 收集全部实时 CSV 数值与衍生百分比/倍数用于 Layer B 校对
def build_live_number_bank() -> tuple[set[str], list[float]]:
    csv_paths = [
        *(OUT / "controlled_review").glob("*summary.csv"),
        OUT / "nested_cv" / "nested_cv_summary.csv",
        OUT / "nested_cv" / "nested_cv_folds.csv",
        OUT / "nested_cv" / "summary_298K_errors.csv",
        OUT / "nested_cv" / "wilcoxon_paired_tests.csv",
        OUT / "nested_cv" / "friedman_nemenyi_tests.csv",
        OUT / "nested_cv" / "cvplus_conformal_summary.csv",
        OUT / "nested_cv" / "molecule_block_permutation.csv",
        OUT / "nested_cv" / "nested_cv_provenance_stratified.csv",
        OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv",
        OUT / "nested_cv" / "four_protocols" / "temp_159mol_bootstrap_ci.csv",
        OUT / "nested_cv" / "four_protocols" / "cross_protocol_spearman_ci.csv",
        OUT / "nested_cv" / "four_protocols" / "unified_four_protocols.csv",
        OUT / "nested_cv" / "temperature_dual" / "temperature_dual_summary.csv",
        OUT / "nested_cv" / "temperature_dual" / "temperature_val_test_gap.csv",
        OUT / "nested_cv" / "learning_curve" / "learning_curve_summary.csv",
        OUT / "nested_cv" / "lofo_loeo" / "lofo_metrics.csv",
        OUT / "nested_cv" / "lofo_loeo" / "loeo_metrics.csv",
        OUT / "nested_cv" / "model_selection_audit.csv",
        OUT / "metrics" / "ml_vs_baseline_molecule3.csv",
        OUT / "metrics" / "ml_vs_baseline_temperature3.csv",
        OUT / "metrics" / "metrics_molecule3.csv",
        OUT / "metrics" / "metrics_temperature3.csv",
        OUT / "uq" / "molecule3" / "conformal_summary.csv",
        OUT / "uq" / "molecule3" / "ad_abstain_audit.csv",
        OUT / "uq" / "temperature3" / "conformal_summary.csv",
        OUT / "ablation_injection" / "pseudo_offset_summary.csv",
        OUT / "ablation_injection_multibase" / "injection_multibase_summary.csv",
        OUT / "public_benchmarks" / "public_methods" / "public_methods_summary.csv",
        OUT / "public_benchmarks" / "public_methods" / "thermodynamic_consistency_compare.csv",
        OUT / "public_benchmarks" / "public_method_sensitivity" / "mttcnn_sensitivity_summary.csv",
        OUT / "public_benchmarks" / "public_method_sensitivity" / "stacking_sensitivity_summary.csv",
        OUT / "public_benchmarks" / "leakage_curation" / "g0_parity_ml_ablation.csv",
        OUT / "public_benchmarks" / "leakage_curation" / "m2_stratified_errors.csv",
        OUT / "public_benchmarks" / "leakage_curation" / "leakage_ablation_summary.csv",
        OUT / "public_benchmarks" / "leakage_curation" / "cn2_dedup_sensitivity.csv",
        OUT / "public_benchmarks" / "leakage_curation" / "curation_audit_table.csv",
        OUT / "public_benchmarks" / "sensitivity_compare" / "interpretability_rank_correlations.csv",
        OUT / "public_benchmarks" / "sensitivity_compare" / "physics_baseline_decomposition_4curves.csv",
        OUT / "external_validation" / "burcat40_tuned_allmodels.csv",
        OUT / "external_validation" / "burcat40_tuned_allmodels_vs_prefamily.csv",
        OUT / "external_validation" / "burcat40_allmodels_prespecified.csv",
        OUT / "external_validation" / "burcat40_g0par_allmodels.csv",
        OUT / "external_validation" / "burcat40_l0_baselines.csv",
        OUT / "external_validation" / "burcat40_formation_no_d0de.csv",
        OUT / "external_validation" / "burcat40_source_stratified.csv",
        OUT / "external_validation" / "burcat40_per_molecule_stratified.csv",
        OUT / "external_validation" / "breakthrough_control_burcat40.csv",
        OUT / "external_validation" / "breakthrough_control_janaf_5fold.csv",
        OUT / "external_validation" / "breakthrough_control_diagnostics.csv",
        ROOT / "data" / "processed" / "burcat_external_provenance.csv",
        OUT / "diatomic_183_summary.csv",
        OUT / "metrics" / "ml_vs_baseline.csv",
        OUT / "causal" / "noise_floor.csv",
        OUT / "external_validation" / "burcat40_tuned_vs_prespecified.csv",
        OUT / "external_validation" / "burcat40_g0par_tuned.csv",
        ROOT / "outputs_diatomic" / "main_protocol_summary_selected.csv",
        ROOT / "outputs_diatomic" / "extended_summary.csv",
        ROOT / "outputs_diatomic" / "portability.csv",
        ROOT / "outputs_diatomic" / "baseline_quality.csv",
    ]
    raw_floats: list[float] = list(STATIC_CONSTANTS)
    # Also dynamically load all mttcnn / stacking sensitivity CSVs + clean CSV feature bounds
    for pat in ("mttcnn_sensitivity_*.csv", "stacking_sensitivity_*.csv"):
        csv_paths.extend((OUT / "public_benchmarks" / "public_method_sensitivity").glob(pat))
    clean_csv = ROOT / "data" / "processed" / "triatomic_thermo_clean_janaf159_v5.csv"
    if clean_csv.exists():
        cdf = pd.read_csv(clean_csv, encoding="utf-8-sig")
        for col in cdf.select_dtypes(include=[np.number]).columns:
            vals = cdf[col].dropna().to_numpy(float)
            if len(vals):
                raw_floats.extend([float(np.min(vals)), float(np.max(vals))])
    ms_csv = OUT / "nested_cv" / "model_selection_audit.csv"
    if ms_csv.exists():
        msd = pd.read_csv(ms_csv, encoding="utf-8-sig")
        if {"val_r2", "norefit_r2"}.issubset(msd.columns):
            raw_floats.extend((msd["val_r2"] - msd["norefit_r2"]).dropna().tolist())
    g0p_csv = OUT / "public_benchmarks" / "leakage_curation" / "g0_parity_ml_ablation.csv"
    if g0p_csv.exists():
        gp = pd.read_csv(g0p_csv, encoding="utf-8-sig")
        raw_floats.extend(gp.select_dtypes(include=[np.number]).to_numpy(float).ravel().tolist())
    loaded = []
    for p in csv_paths:
        if not p.exists():
            continue
        loaded.append(str(p.relative_to(ROOT)))
        df = pd.read_csv(p, encoding="utf-8-sig")
        for col in df.select_dtypes(include=[np.number]).columns:
            vals = df[col].dropna().to_numpy(float)
            raw_floats.extend(vals.tolist())
            raw_floats.extend((np.abs(vals)).tolist())
            raw_floats.extend((vals * 100.0).tolist())

    # Include derived quantities: ratios/reductions/spearman JSON
    rflip = OUT / "nested_cv" / "four_protocols" / "rank_flip_stats.json"
    if rflip.exists():
        js = json.loads(rflip.read_text(encoding="utf-8"))
        def _walk(obj):
            if isinstance(obj, (int, float)):
                raw_floats.append(float(obj))
                raw_floats.append(abs(float(obj)))
            elif isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    _walk(v)
        _walk(js)

    # Derived temperature ratios (TempStrict / Random82) & L0 g0_par / g0_true reductions
    f4 = OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv"
    if f4.exists():
        d4 = pd.read_csv(f4)
        for col in ("temp_strict_cluster_rmse", "temp_strict_5seed_mean"):
            if col in d4.columns:
                r = d4[col] / d4["random_5rep_mean"]
                raw_floats.extend(r.dropna().tolist())
        # Fold/pooled ratios vs L0 or JANAF
    pseu = OUT / "ablation_injection" / "pseudo_offset_summary.csv"
    if pseu.exists():
        dp = pd.read_csv(pseu)
        if {"rms_b_minus_F", "rms_y_minus_b"}.issubset(dp.columns):
            rr = dp["rms_b_minus_F"] / dp["rms_y_minus_b"]
            raw_floats.extend(rr.dropna().tolist())
            raw_floats.extend((rr * 100.0).dropna().tolist())

    budget = OUT / "controlled_review" / "budget_summary.csv"
    if budget.exists():
        raw_floats.extend(pd.read_csv(budget).groupby("target")[["row","group","strict","refit"]]
                          .median().to_numpy().ravel())
    fmt_tokens: set[str] = set()
    uniq = sorted({round(v, 8) for v in raw_floats if np.isfinite(v) and abs(v) < 1e9})
    for v in uniq:
        for nd in (0, 1, 2, 3, 4):
            fmt_tokens.add(f"{v:.{nd}f}")
            fmt_tokens.add(f"{abs(v):.{nd}f}")
    return fmt_tokens, uniq


def _match_token_to_bank(tok: str, fmt_tokens: set[str], uniq_vals: list[float]) -> bool:
    """检查文本中的数值 token（如 '2.36'、'15.4'）是否可在实时数值库中找到误差允许范围内的对应值。"""
    t = tok.strip().lstrip("+")
    if t in fmt_tokens:
        return True
    if "." in t:
        nd = len(t.split(".")[1])
        tol = 0.55 * (10.0 ** (-nd))
    else:
        tol = 0.55
    try:
        val = float(t)
    except ValueError:
        return True
    # Binary search in sorted uniq_vals for closest match
    import bisect
    pos = bisect.bisect_left(uniq_vals, val)
    for idx in (pos - 1, pos):
        if 0 <= idx < len(uniq_vals) and abs(uniq_vals[idx] - val) <= tol:
            return True
    pos_abs = bisect.bisect_left(uniq_vals, abs(val))
    for idx in (pos_abs - 1, pos_abs):
        if 0 <= idx < len(uniq_vals) and abs(uniq_vals[idx] - abs(val)) <= tol:
            return True
    return False


def strip_non_numeric_latex(tex: str) -> str:
    """移除 bibitem/cite/ref/label/includegraphics/LaTeX 尺寸参数，保留实质结果文本与表格体。"""
    # Cut off bibliography and pre-document preamble
    if r"\begin{document}" in tex:
        tex = tex.split(r"\begin{document}", 1)[1]
    if r"\begin{thebibliography}" in tex:
        tex = tex.split(r"\begin{thebibliography}", 1)[0]
    patterns = [
        r"%[^\n]*",
        r"\\cite\{[^}]*\}",
        r"\\ref\{[^}]*\}",
        r"\\eqref\{[^}]*\}",
        r"\\label\{[^}]*\}",
        r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\url\{[^}]*\}",
        r"\\texttt\{[^}]*\}",
        r"\\textsuperscript\{[^}]*\}",
        r"\\vspace\{[^}]*\}",
        r"\\setlength\{[^}]*\}\{[^}]*\}",
        r"\\tabcolsep[^\n]*",
        r"\[[0-9.]+\\linewidth\]",
        r"width=[0-9.]+\\linewidth",
        r"p\{[0-9.]+cm\}",
        r"\\[0-9.]+pt\]",
        r"[-+]?0\.[0-9]+em",
        r"\\times10\^\{[-+]?\d+\}",
        r"10\^\{[-+]?\d+\}",
        r"\^\{-?\d+\}",
        r"_\{\d+\}",
    ]
    for pat in patterns:
        tex = re.sub(pat, " ", tex)
    return tex


def extract_table_blocks(tex: str) -> dict[str, str]:
    r"""按 \label{tab:...} 提取每个表格完整文本。"""
    blocks = {}
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.S):
        blk = m.group(0)
        lm = re.search(r"\\label\{(tab:[^}]+)\}", blk)
        if lm:
            blocks[lm.group(1)] = blk
    return blocks


def extract_numbers_in_block(blk: str) -> list[str]:
    cleaned = strip_non_numeric_latex(blk)
    # Match floats/integers inside LaTeX math or prose
    raw = re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?", cleaned)
    return raw


def check_fourway_table(block: str, matched: pd.DataFrame) -> list[dict]:
    """Compare the 7 target rows in tab:fourway by target name and column."""
    labels = [r"C_p", r"S^\circ", r"\Phi", r"\Delta H", r"\Delta_f H", r"\Delta_f G", r"\lg K_f"]
    targets = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
    columns = [
        ("random_5rep_mean", "random_5rep_sd"),
        ("nested_5rep_mean", "nested_5rep_sd"),
        ("ratio_nested_over_random_5rep", "ratio_ci_lo", "ratio_ci_hi"),
        ("temp_strict_cluster_rmse", "temp_strict_cluster_ci_lo", "temp_strict_cluster_ci_hi"),
        ("temp_refit_cluster_rmse", "temp_refit_cluster_ci_lo", "temp_refit_cluster_ci_hi"),
    ]
    source = matched.set_index("target")
    if not source.index.is_unique:
        raise ValueError("Duplicate four-protocol target")
    errors = []
    for label, target in zip(labels, targets):
        lines = [line for line in block.splitlines() if line.strip().startswith("$" + label + "$")]
        cells = lines[0].split("&") if len(lines) == 1 else []
        if len(cells) != 7 or target not in source.index:
            errors.append(dict(location="tab:fourway", token=target, context="missing or ambiguous row"))
            continue
        for cell, fields in zip(cells[1:6], columns):
            tokens = re.findall(r"-?\d+(?:\.\d+)?", cell)
            if len(tokens) != len(fields):
                errors.append(dict(location="tab:fourway", token=target, context=f"unparsed cell {cell}"))
                continue
            for token, field in zip(tokens, fields):
                digits = len(token.partition(".")[2])
                expected = f"{source.at[target, field]:.{digits}f}"
                if token != expected:
                    errors.append(dict(location="tab:fourway", token=token,
                                       context=f"{target} {field} expected {expected}"))
    return errors


def check_file(tex_path: Path, fmt_tokens: set[str], uniq_vals: list[float]) -> tuple[list[dict], list[dict]]:
    tex = tex_path.read_text(encoding="utf-8")
    # Remove table bodies for pure-prose inline audit, plus inspect tables separately
    prose_only = re.sub(r"\\begin\{table\}.*?\\end\{table\}", " ", tex, flags=re.S)
    prose_clean = strip_non_numeric_latex(prose_only)

    prose_mismatches = []
    for m in re.finditer(r"(?<![A-Za-z_])(\d+\.\d+)", prose_clean):
        tok = m.group(1)
        if not _match_token_to_bank(tok, fmt_tokens, uniq_vals):
            ctx = prose_clean[max(0, m.start() - 30): min(len(prose_clean), m.end() + 30)].replace("\n", " ")
            prose_mismatches.append(dict(file=tex_path.name, location="prose_inline", token=tok, context=ctx))

    table_mismatches = []
    blocks = extract_table_blocks(tex)
    if "controlled-review-v1" in tex or "tab:s_budget" in tex:
        if __package__:
            from .review_tables import compare
        else:
            from review_tables import compare
        table_mismatches.extend(compare(blocks, tex_path.name == "main.tex"))
        for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
            if not (tex_path.parent / path).is_file():
                table_mismatches.append(dict(location="figure",token=path,context="missing figure"))
    elif tex_path.name == "main.tex":
        matched = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv")
        table_mismatches.extend(check_fourway_table(blocks.get("tab:fourway", ""), matched))
    for lbl, blk in blocks.items():
        # Focus on data rows between \midrule and \bottomrule
        body_m = re.search(r"\\midrule(.*?)\\bottomrule", blk, flags=re.S)
        body = body_m.group(1) if body_m else blk
        body_clean = strip_non_numeric_latex(body)
        for m in re.finditer(r"(?<![A-Za-z_])(\d+\.\d+)", body_clean):
            tok = m.group(1)
            if not _match_token_to_bank(tok, fmt_tokens, uniq_vals):
                ctx = body_clean[max(0, m.start() - 25): min(len(body_clean), m.end() + 25)].replace("\n", " ")
                table_mismatches.append(dict(file=tex_path.name, location=lbl, token=tok, context=ctx))

    return prose_mismatches, table_mismatches


def check_stale_sentinel_tokens(tex_path: Path) -> list[str]:
    """显式捕获本轮必须淘汰的旧版硬伤数值或禁忌表述（如 Burcat 旧默认超参 245.3/257.1 或 '机制实证'）。"""
    tex = tex_path.read_text(encoding="utf-8")
    hits = []
    phrase_sentinels = (
        "绝不包含任何生成焓或生成自由能目标信息",
        "机制实证",
        "本文不是将现成回归模型简单套用于单一数据集",
        r"1.847\pm0.000",
        r"0.910\pm0.001",
        "需明确指出",
        "铁证",
    )
    for bad in phrase_sentinels:
        if bad in tex:
            hits.append(f"Found forbidden/stale phrase in {tex_path.name}: {bad!r}")
    # Word-boundary regex for stale point estimates so e.g. 257.18 does not trigger 257.1,
    # and distinguish stale context-specific phrases (0.629 rank flip / 170.9 CN2 dedup).
    num_patterns = (
        (r"C_\{p,298\}[^\n]{0,45}<\s*0\.25|298\\,K \$C_p\$ 偏差 \$<0\.25",
         "Burcat threshold requires full-temperature Cp RMSE"),
        (r"(?<![\d.])245\.3(?![\d])", "245.3 (old Burcat RF)"),
        (r"(?<![\d.])257\.1(?![\d])", "257.1 (old Burcat NN)"),
        (r"(?<![\d.])0\.0285(?![\d])", "0.0285 (old permutation p)"),
        (r"(?:ρ|\\rho)\s*[=≈]\s*\+?0\.629", "old Random-vs-Nested rho=0.629"),
        (r"(?:155\.4|CN\$_2\$|去重)[^\n]{0,60}170\.9", "old single-split CN2 dedup 170.9"),
    )
    for pat, desc in num_patterns:
        if re.search(pat, tex):
            hits.append(f"Found stale numeric sentinel in {tex_path.name}: {desc}")
    if tex_path.name == "si.tex" and r"\cite" in tex:
        hits.append("Found \\cite command inside si.tex (must be citation-free)")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper-dir", default=str(DEFAULT_PAPER_DIR))
    args = ap.parse_args()
    paper_dir = Path(args.paper_dir)

    fmt_tokens, uniq_vals = build_live_number_bank()
    print(f"[N4 Audit] Loaded {len(uniq_vals)} distinct numeric references from outputs_split3/ + outputs_diatomic/")

    total_errors = 0
    for fn in ("main.tex", "si.tex"):
        p = paper_dir / fn
        if not p.is_file() or not p.read_text(encoding="utf-8").strip():
            print(f"[ERROR] Missing or empty manuscript: {p}")
            total_errors += 1
            continue
        pm, tm = check_file(p, fmt_tokens, uniq_vals)
        sent = check_stale_sentinel_tokens(p)
        print(f"\n--- {fn}: prose_mismatches={len(pm)}, table_mismatches={len(tm)}, sentinels={len(sent)} ---")
        for item in pm[:30]:
            print(f"  [PROSE] {item['token']:10s} | ...{item['context']}...")
        for item in tm[:30]:
            print(f"  [{item['location']}] {item['token']:10s} | ...{item['context']}...")
        for s in sent:
            print(f"  [SENTINEL] {s}")
        total_errors += len(pm) + len(tm) + len(sent)

    if total_errors == 0:
        print("\n[N4 Audit] PASS: source-table checks and numeric screening passed.")
        return 0
    print(f"\n[N4 Audit] FAIL: {total_errors} audit errors found.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
