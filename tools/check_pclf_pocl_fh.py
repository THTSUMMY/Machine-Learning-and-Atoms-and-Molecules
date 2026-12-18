#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核查 Burcat-40 中 PClF 与 POCl 的 fH°(298 K) 相同（-269.3 kJ/mol）是否为
原始记录真实值，还是构建/解析错误。

做法：直接读取 data/external/BURCAT.THR.txt 与 THERM.DAT 的原始 PCLF / POCl
记录，按 build_burcat_external_dataset.py 完全相同的 parse_nasa / eval_nasa7 /
元素参考态选取逻辑，独立复算：
  - 298.15 K 的 H_abs（NASA-7 焓，参考 0 K 元素）、S、Cp；
  - 逐元素参考态（BURCAT 同库最稳定相）298.15 K 焓和，扣得 fH°(298.15)，
    以及 fG°(298.15)；
  - 低温段 a8 系数（NASA-7 中通常为 H°(298.15)/R 的标记）与 header 注释中的
    HF298 数值；
  - 与 data/processed/burcat_external.csv 中 T=298 行的 fH/fG 及
    burcat_external_provenance.csv 的 fH_298_kJmol 对照。

输出：
  outputs_split3/external_validation/pclf_pocl_fh_audit.csv
  outputs_split3/external_validation/pclf_pocl_raw_nasa_records.txt
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# 复用构建脚本的解析/求值函数，保证同一口径
spec = importlib.util.spec_from_file_location(
    "build_burcat_external_dataset", ROOT / "tools" / "build_burcat_external_dataset.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)
is_nasa, parse_nasa, eval_nasa7 = bb.is_nasa, bb.parse_nasa, bb.eval_nasa7
R_J, R_KJ = bb.R_J, bb.R_KJ

OUT = ROOT / "outputs_split3" / "external_validation"
OUT.mkdir(parents=True, exist_ok=True)
T_REF = 298.15


def main() -> int:
    lines = (ROOT / "data" / "external" / "BURCAT.THR.txt").read_text(
        encoding="latin-1").splitlines()

    # ---- 1) 原始记录文本（NASA 4 行 + 前文注释/来源/CAS）----
    raw_out = []
    recs_all = []
    for i in range(len(lines) - 3):
        if is_nasa(lines[i], "1") and is_nasa(lines[i + 1], "2") \
                and is_nasa(lines[i + 2], "3") and is_nasa(lines[i + 3], "4"):
            rec = parse_nasa(lines[i], lines[i + 1], lines[i + 2], lines[i + 3])
            if rec is None:
                continue
            rec["_line_idx"] = i
            recs_all.append(rec)

    target_names = {"PCLF", "POCL"}
    target_atoms = {"PClF": {"P": 1, "Cl": 1, "F": 1},
                    "POCl": {"P": 1, "O": 1, "Cl": 1}}
    blocks = {}
    for rec in recs_all:
        key = None
        for mol_k, at in target_atoms.items():
            if rec["phase"] == "G" and rec["atoms"] == at:
                key = mol_k.upper()
                break
        if key is None and rec["name"].upper().split()[0] in target_names:
            key = rec["name"].upper().split()[0]
        if key:
            i = rec["_line_idx"]
            ctx = lines[max(0, i - 6): i + 4]
            blocks.setdefault(key, []).append(
                dict(idx=i, ctx=ctx, rec=rec))
    raw_out.append("=" * 90)
    raw_out.append("BURCAT.THR.txt 原始记录（每块含前 6 行上下文 + 4 行 NASA）")
    raw_out.append("=" * 90)
    for key in ("PCLF", "POCL"):
        raw_out.append(f"\n########## {key} ##########")
        for b in blocks.get(key, []):
            raw_out.append(f"--- line idx {b['idx']} (0-based, file line {b['idx']+1}) ---")
            raw_out.extend(b["ctx"])
            raw_out.append("")

    therm = (ROOT / "data" / "external" / "THERM.DAT").read_text(
        encoding="latin-1").splitlines()
    raw_out.append("=" * 90)
    raw_out.append("THERM.DAT 中包含 PCLF / POCL 的行")
    raw_out.append("=" * 90)
    for j, ln in enumerate(therm):
        if re.search(r"\bPCLF\b|\bPOCL\b", ln.upper()):
            raw_out.append(f"{j+1}: {ln}")
            if j > 0:
                raw_out.append(f"     prev: {therm[j-1]}")
    # THERM.DAT 的完整 4 行 NASA 记录（含 PCLF/POCL 的低温/高温系数）
    for j, ln in enumerate(therm):
        if is_nasa(ln, "1") and "PCLF" in ln[:18].upper() or \
           (is_nasa(ln, "1") and "POCL" in ln[:18].upper()):
            raw_out.append("--- THERM.DAT NASA 4 lines ---")
            raw_out.extend(therm[j:j + 4])
    (OUT / "pclf_pocl_raw_nasa_records.txt").write_text(
        "\n".join(raw_out), encoding="utf-8")

    # ---- 2) 元素参考态复算（与 builder main 中逻辑一致）----
    elem_phases = {}
    for rec in recs_all:
        if len(rec["atoms"]) == 1:
            el = next(iter(rec["atoms"].keys()))
            elem_phases.setdefault(el, []).append(rec)

    def get_ref_cands(el: str):
        cands = []
        for r in elem_phases.get(el, []):
            nm = r["name"].upper()
            n = r["atoms"][el]
            if any(bad in nm for bad in [
                "C60", "C70", "DIAMOND", "FULLER", "O3", "S3", "S4", "S5", "S6", "S7", "S8",
                "N3", "P3", "P4", "C3", "C4", "C5", "1D", "1S", "3P", "EXC", "SINGLET", "TRIPLET",
                "RED", "BLACK", "AMORPH",
            ]):
                if not (el == "S" and nm in ("S(A)", "S(B)", "S(L) REF ELEMENT", "S2")):
                    continue
            if r["phase"] == "G":
                if el in ("H", "N", "O", "F", "Cl", "Br", "I"):
                    if n != 2 or not nm.startswith(el.upper() + "2"):
                        continue
                elif el in ("S", "P"):
                    if n != 2:
                        continue
                elif el == "C":
                    continue
                else:
                    if n != 1 or (nm != el.upper() and not nm.startswith(el.upper() + " ")):
                        continue
            cands.append(r)
        return cands

    def eval_ref_element(el: str, T: float):
        cands = get_ref_cands(el)
        best = None
        chosen = None
        for r in cands:
            if r["tmin"] - 1.0 <= T <= r["tmax"] + 1.0:
                _, s, h, g = eval_nasa7(r, T)
                n = r["atoms"][el]
                ga = g / n
                if best is None or ga < best[0]:
                    best = (ga, h / n, s / n)
                    chosen = r
        if best is None:
            r = max(cands, key=lambda x: x["tmax"])
            _, s, h, g = eval_nasa7(r, T)
            n = r["atoms"][el]
            best = (g / n, h / n, s / n)
            chosen = r
        return best[1], best[2], chosen["name"]

    # ---- 3) 复算 PClF / POCl ----
    ext = pd.read_csv(ROOT / "data" / "processed" / "burcat_external.csv",
                      encoding="utf-8-sig")
    prov = pd.read_csv(ROOT / "data" / "processed" / "burcat_external_provenance.csv",
                       encoding="utf-8-sig")
    rows = []
    audit_lines = ["", "=" * 90, "复算结果", "=" * 90]
    for mol_key in ("PClF", "POCl"):
        b = blocks[mol_key.upper()][0]
        rec = b["rec"]
        cp, s, h, g = eval_nasa7(rec, T_REF)
        els = []
        for el, cnt in rec["atoms"].items():
            els.extend([el] * cnt)
        h_ref, s_ref, ref_names = 0.0, 0.0, []
        for el in els:
            hr, sr, nm = eval_ref_element(el, T_REF)
            h_ref += hr
            s_ref += sr
            ref_names.append(f"{el}:{nm}")
        fh = h - h_ref
        dg = fh - T_REF * (s - s_ref) * 1e-3
        logkf = -1000.0 * dg / (R_J * T_REF * math.log(10.0))
        # 低温段 a8 = 行尾第 5 个数（parse_nasa 未解析）
        i = b["idx"]
        low_line = lines[i + 3]
        try:
            a8 = float(low_line[60:75])
        except ValueError:
            a8 = np.nan
        h298_over_r = a8 * R_KJ if np.isfinite(a8) else np.nan
        # 注释行 header / CAS
        ctx = b["ctx"]
        comment = [x for x in ctx if "HF298" in x]
        cas_lines = [x for x in ctx[:-4] if re.search(r"\d{2,7}-\d{2}-\d", x)]
        comment_join = " ".join(x.strip() for x in comment)
        matches = re.findall(
            r"HF298\s*=\s*([-+]?\d+(?:\.\d+)?)\s*(?:\+/-[\d.]+\s*)?(kcal|kJ)",
            comment_join)
        header_entries = []
        for val, unit in matches:
            header_entries.append((float(val), unit,
                                   float(val) * 4.184 if unit == "kcal" else float(val)))
        primary_val = header_entries[0] if header_entries else (np.nan, "", np.nan)
        header_hf_kj = primary_val[2]
        e = ext[(ext["molecule"] == mol_key) & (ext["T/K"] == 298)]
        e = e.iloc[0]
        p = prov[prov["molecule"] == mol_key].iloc[0]
        rows.append(dict(
            molecule=mol_key, burcat_name=rec["name"], cas=p.get("cas", ""),
            nasa_tmin_K=rec["tmin"], nasa_tmax_K=rec["tmax"],
            header_HF298_kJmol=header_hf_kj,
            header_HF298_primary_value=primary_val[0],
            header_HF298_primary_unit=primary_val[1],
            header_HF298_all=";".join(f"{v}{u}={kj:.3f}kJ" for v, u, kj in header_entries),
            low_T_a8=a8, a8_times_R_kJmol=h298_over_r,
            H_abs_29815_kJmol=h, S_29815_JmolK=s, Cp_29815_JmolK=cp,
            ref_elements=";".join(ref_names),
            H_ref_elements_29815_kJmol=h_ref, S_ref_elements_29815_JmolK=s_ref,
            fH_29815_from_elements_kJmol=fh,
            fG_29815_from_elements_kJmol=dg,
            logKf_29815_from_elements=logkf,
            ext_csv_fH_298_kJmol=float(e["fH"]),
            ext_csv_fG_298_kJmol=float(e["fG"]),
            ext_csv_logKf_298=float(e["logKf"]),
            ext_csv_S_298_JmolK=float(e["S"]),
            ext_csv_Cp_298_JmolK=float(e["Cp"]),
            prov_fH_298_kJmol=float(p["fH_298_kJmol"]),
            diff_fH_nasa_vs_header_kJmol=fh - header_hf_kj,
            diff_fH_nasa_vs_ext_kJmol=fh - float(e["fH"]),
            diff_S_nasa_vs_ext=float(s - e["S"]),
            diff_Cp_nasa_vs_ext=float(cp - e["Cp"]),
            comment_text=" ".join(x.strip() for x in comment),
        ))
        audit_lines.append(
            f"{mol_key}: H298={h:.4f}, S298={s:.4f}, Cp298={cp:.4f}, "
            f"fH298={fh:.4f} (header {header_hf_kj:.3f}, ext {float(e['fH']):.4f}), "
            f"fG298={dg:.4f}, logKf={logkf:.4f}, a8*R={h298_over_r:.4f}; "
            f"refs={ref_names}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pclf_pocl_fh_audit.csv", index=False, encoding="utf-8-sig")
    pdf = df.set_index("molecule")
    audit_lines.append("")
    audit_lines.append("PClF vs POCl 差异：")
    for col in ["header_HF298_kJmol", "H_abs_29815_kJmol", "fH_29815_from_elements_kJmol",
                "ext_csv_fH_298_kJmol", "prov_fH_298_kJmol", "fG_29815_from_elements_kJmol"]:
        audit_lines.append(f"  {col}: PClF={pdf.loc['PClF', col]:.4f}  "
                           f"POCl={pdf.loc['POCl', col]:.4f}  "
                           f"diff={pdf.loc['PClF', col] - pdf.loc['POCl', col]:+.4f}")
    text = "\n".join(audit_lines)
    (OUT / "pclf_pocl_fh_audit.txt").write_text(text, encoding="utf-8")
    print(text)
    print(df.T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
