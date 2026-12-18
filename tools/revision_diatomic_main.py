#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""双原子 183 表的主协议重算（审稿意见第 2 项）。

相对旧 ``tools/diatomic_portability.py`` 的差异：
  1) 特征可移植性映射显式区分三原子 ν3（Vea，反对称伸缩基频）与双原子
     ωeχe（wexe，非谐性常数），后者作为「双原子专有」新增列登记，绝不由
     Vea 映射；三原子 De/eV 与双原子 De(cm^-1) 做单位换算后再对齐。
  2) 主协议：30 组超参搜索（验证段 RMSE 选参）→ train+val 重拟合（molecule3
     与 temperature3 双上限：严格 <3000 K 训练 / 3000–<5000 K 验证 / ≥5000 K
     测试，以及 <5000 K 的 train+val 重拟合上限）、训练集内中位数填补、
     5 个种子（42–46）。
  3) 解析基线（RRHO）质量统计与 Cp 物理分组（电子数奇偶、金属/类金属/非金属、
     极性/离子/非极性键、Cp 是否超过经典上限 4.5R），用于解释 Cp 基线弱。

输出（outputs_diatomic）：
  features_transfer_v2.csv, baseline_quality_v2.csv, baseline_cp_groups.csv,
  baseline_cp_by_molecule.csv, main_protocol_metrics_<protocol>.csv,
  main_protocol_selected.csv, main_protocol_summary_selected.csv,
  main_protocol_summary_bymodel.csv, main_protocol_vs_old.csv,
  diatomic_revision_summary.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 限制 BLAS 线程，joblib 已按候选并行；避免 8x8 线程超订
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from triatomic_thermo import config as C, model_zoo, tuning  # noqa: E402
from diatomic_portability import FEATURES as OLD_FEATURES, rrho_baseline  # noqa: E402

OUT = ROOT / "outputs_diatomic"
OUT.mkdir(parents=True, exist_ok=True)
XLSX = ROOT / "data" / "processed" / "JANAF_diatomic_183.xlsx"
if not XLSX.exists():
    XLSX = ROOT / "data" / "processed" / "JANAF_doulb_moleculer_183.xlsx"
SHEET = "gpmax_De_aligned_clean_183"
CURVES = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
BASELINE_COL = {"Cp": "cp_harmonic", "S": "s_harmonic",
                "-[G-H(Tr)]/T": "phi_rrho", "H-H(Tr)": "H_rrho"}
MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
SEEDS = [42, 43, 44, 45, 46]
PROTOCOLS = ["molecule3", "temperature3"]
CM_TO_EV = 8065.543937  # 1 eV = 8065.543937 cm^-1 (CODATA)
R = 8.314462618
CLASSICAL_CP_DIATOMIC = 4.5 * R  # 37.415 J/mol/K (平动+转动+振动经典上限)

# 修正后的输入特征（16 维）：三方可对应 12 列 + 双原子专有 3 列 + T
FEATURES_V2 = ["De/eV", "we", "wexe", "Be", "ae", "re", "M", "Mamu",
               "EleX", "number1", "number2", "M1", "M2", "Ele1", "Ele2", "T/K"]

METALS = {"Al", "Ba", "Be", "Ca", "Co", "Cr", "Cs", "Cu", "Fe", "Hg", "K",
          "Li", "Mg", "Mo", "Na", "Nb", "Ni", "Pb", "Rb", "Sr", "Ta", "Ti",
          "V", "W", "Zr"}
METALLOIDS = {"B", "Si"}

# 电子数奇偶分组只对奇电子数给出「开壳层强制」的确定结论；偶电子数分子
# 仍可能是开壳层（如 O2 基态三重态），因此标注为近似/下界分组。
BOND_EN = {"极性共价": "polar_covalent", "离子性": "ionic", "非极性": "nonpolar"}


def load_diatomic() -> pd.DataFrame:
    df = pd.read_excel(XLSX, sheet_name=SHEET)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed and "bond_character" not in df.columns:
        df = df.rename(columns={unnamed[0]: "bond_character"})
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    df = df.dropna(subset=CURVES).reset_index(drop=True)
    df["bond_character"] = df["bond_character"].map(BOND_EN).fillna(
        df["bond_character"])
    df["De/eV"] = df["De"].astype(float) / CM_TO_EV
    return df


def build_transfer_table() -> pd.DataFrame:
    notes = {
        "De/eV": "可对应但需单位换算：双原子 De 为 cm^-1，复算特征用 De/eV = De/8065.543937；三原子 De/eV 为 eV",
        "Ves/cm^-1": "近似对应：三原子 ν1 对称伸缩基频（cm^-1）↔ 双原子 ωe 谐振频率（cm^-1）；两者定义略有差异，仅作物理近似",
        "Vea/cm^-1": "不可对应：三原子 ν3 反对称伸缩基频；双原子无反对称伸缩。绝对不可映射为 ωeχe（非谐性常数，定义与数值含义均不同）",
        "D0/eV": "双原子表只有 De（无 D0/eV 列）",
        "Veb/cm^-1": "双原子只有 1 个振动模式，无弯曲模式 Veb",
        "Be_B": "双原子只有 1 个转动常数 Be，无 Be_B/Be_C",
        "Be_C": "双原子只有 1 个转动常数 Be，无 Be_B/Be_C",
        "re1/ Å": "可对应：双原子唯一键长 re",
        "re2/ Å": "双原子只有 1 个键长",
        "angle": "双原子为线性，无键角自由度",
        "number3": "双原子只有 2 个原子",
        "M3": "双原子只有 2 个原子质量",
        "Ele3": "双原子只有 2 个原子电负性",
        "M": "可对应：分子总摩尔质量",
        "EleX": "可对应：电负性差",
        "number1": "可对应：原子 1 核电荷数",
        "number2": "可对应：原子 2 核电荷数",
        "M1": "可对应：原子 1 质量",
        "M2": "可对应：原子 2 质量",
        "Ele1": "可对应：原子 1 电负性",
        "Ele2": "可对应：原子 2 电负性",
        "T/K": "可对应：温度",
    }
    mapping = {"De/eV": "De", "Ves/cm^-1": "we", "Be_A": "Be",
               "re1/ Å": "re", "M": "M", "EleX": "EleX",
               "number1": "number1", "number2": "number2",
               "M1": "M1", "M2": "M2", "Ele1": "Ele1", "Ele2": "Ele2"}
    rows = []
    for c in list(C.FEATURE_COLUMNS):
        if c in mapping:
            transferable = "是"
            di_col = mapping[c]
        elif c == "T/K":
            transferable = "是"
            di_col = "T/K"
        else:
            transferable = "否"
            di_col = ""
        rows.append(dict(triatomic_feature=c, diatomic_column=di_col,
                         transferable=transferable,
                         note=notes.get(c, "")))
    for k, why in [
        ("wexe", "双原子专有：ωeχe 非谐性常数（cm^-1）；三原子主表无对应列，不能用 Vea（ν3）代替；作为新增特征进入双原子模型"),
        ("ae", "双原子专有：振转耦合常数（cm^-1）；三原子主表已剔除 ae；作为新增特征"),
        ("Mamu", "双原子专有：约化质量（amu）；作为新增特征"),
    ]:
        rows.append(dict(triatomic_feature=f"（双原子专有）{k}",
                         diatomic_column=k,
                         transferable="新增（三原子无对应列）",
                         note=why))
    return pd.DataFrame(rows)


def subgroup_columns(mol_df: pd.DataFrame) -> pd.DataFrame:
    m = mol_df.copy()
    m["electron_parity_group"] = np.where(
        (m["number1"].astype(int) + m["number2"].astype(int)) % 2 == 1,
        "odd_electrons_open_shell_forced", "even_electrons_approx")
    def metal_group(row):
        atoms = {str(row["Atom1"]), str(row["Atom2"])}
        if atoms & METALS:
            return "contains_metal"
        if atoms & METALLOIDS:
            return "contains_metalloid"
        return "nonmetal_only"
    m["metal_group"] = m.apply(metal_group, axis=1)
    return m[["molecule", "electron_parity_group", "metal_group",
              "bond_character", "number1", "number2", "Atom1", "Atom2"]]


def baseline_outputs(df: pd.DataFrame) -> pd.DataFrame:
    base = rrho_baseline(df)
    for t in CURVES:
        df[BASELINE_COL[t]] = base[t].to_numpy(float)
    rows = []
    for t in CURVES:
        y = df[t].to_numpy(float)
        b = df[BASELINE_COL[t]].to_numpy(float)
        rows.append(dict(
            target=t, n_rows=len(y), n_molecules=df["molecule"].nunique(),
            r2_baseline=float(r2_score(y, b)),
            rmse_baseline=float(np.sqrt(mean_squared_error(y, b))),
            mae_baseline=float(mean_absolute_error(y, b)),
            bias=float(np.mean(y - b))))
    pd.DataFrame(rows).to_csv(OUT / "baseline_quality_v2.csv", index=False,
                              encoding="utf-8-sig")

    mol = subgroup_columns(df.drop_duplicates("molecule").copy())
    df = df.merge(mol, on="molecule", how="left", suffixes=("", "_mol"))
    cp = df.copy()
    cp["cp_above_classical"] = cp["Cp"] > CLASSICAL_CP_DIATOMIC
    grp_rows = []
    for gvar in ["electron_parity_group", "metal_group", "bond_character",
                 "cp_above_classical"]:
        for gval, sub in cp.groupby(gvar, dropna=False):
            y = sub["Cp"].to_numpy(float)
            b = sub[BASELINE_COL["Cp"]].to_numpy(float)
            grp_rows.append(dict(
                group_variable=gvar, group_value=str(gval),
                n_rows=int(len(sub)), n_molecules=int(sub["molecule"].nunique()),
                cp_mean_obs=float(np.mean(y)), cp_mean_base=float(np.mean(b)),
                r2_baseline=float(r2_score(y, b)),
                rmse_baseline=float(np.sqrt(mean_squared_error(y, b))),
                mae_baseline=float(mean_absolute_error(y, b)),
                bias=float(np.mean(y - b)),
                frac_cp_above_classical=float(np.mean(y > CLASSICAL_CP_DIATOMIC))))
    pd.DataFrame(grp_rows).to_csv(OUT / "baseline_cp_groups.csv", index=False,
                                  encoding="utf-8-sig")

    mol_rows = []
    for _, sub in df.groupby("molecule"):
        y = sub["Cp"].to_numpy(float)
        b = sub[BASELINE_COL["Cp"]].to_numpy(float)
        mol_rows.append(dict(
            molecule=sub["molecule"].iloc[0],
            Atom1=sub["Atom1"].iloc[0], Atom2=sub["Atom2"].iloc[0],
            bond_character=sub["bond_character"].iloc[0],
            metal_group=sub["metal_group"].iloc[0],
            electron_parity_group=sub["electron_parity_group"].iloc[0],
            n_rows=int(len(sub)), cp_max=float(np.max(y)),
            cp_mean=float(np.mean(y)),
            cp_base_rmse=float(np.sqrt(mean_squared_error(y, b))),
            cp_base_bias=float(np.mean(y - b)),
            frac_cp_above_classical=float(np.mean(y > CLASSICAL_CP_DIATOMIC))))
    pd.DataFrame(mol_rows).to_csv(OUT / "baseline_cp_by_molecule.csv",
                                  index=False, encoding="utf-8-sig")
    return df


def fit_predict(model_name: str, params: dict, Xtr, ytr, Xte, seed: int):
    p = dict(params)
    if model_name in ("random_forest", "xgboost"):
        p["n_jobs"] = 1
    est = model_zoo.make(model_name, Xtr.shape[1], seed=seed, params=p)
    est.fit(Xtr, ytr)
    return np.asarray(est.predict(Xte), float)


def metrics(y, p) -> dict:
    return dict(r2=float(r2_score(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)),
                bias=float(np.mean(y - p)))


def run_task(protocol: str, seed: int, target: str, model_name: str,
             df: pd.DataFrame, X: pd.DataFrame, out_csv: Path,
             fixed_params: dict | None = None, write: bool = True) -> dict:
    t0 = time.perf_counter()
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    if protocol == "molecule3":
        from triatomic_thermo.data_splitter import molecule_holdout_three_way
        tr, va, te = molecule_holdout_three_way(mol, seed=seed)
    else:
        from triatomic_thermo.data_splitter import temperature_train_val_test
        tr, va, te = temperature_train_val_test(temp, train_max=3000.0,
                                                val_max=5000.0)
    y = df[target].to_numpy(float)
    b = df[BASELINE_COL[target]].to_numpy(float)
    # 训练段中位数填补（只用训练段统计量）
    med_tr = X.iloc[tr].median(numeric_only=True)
    Xtr = X.iloc[tr].fillna(med_tr)
    Xva = X.iloc[va].fillna(med_tr)
    Xte_tr = X.iloc[te].fillna(med_tr)
    if fixed_params is None:
        cands = tuning.candidate_params(model_name, max_trials=None)
        if len(cands) != 30:
            raise RuntimeError(f"{model_name} 候选数 {len(cands)} != 30")

        def eval_trial(params):
            pva = fit_predict(model_name, params, Xtr, (y - b)[tr], Xva, seed)
            p_va = b[va] + pva
            return params, float(np.sqrt(np.mean((y[va] - p_va) ** 2))), p_va

        trials = Parallel(n_jobs=8)(delayed(eval_trial)(p) for p in cands)
        best_params, best_val_rmse, p_va = min(trials, key=lambda t: (
            t[1] if np.isfinite(t[1]) else np.inf))
        n_trials = len(trials)
        tuning_mode = "tuned"
    else:
        best_params = dict(fixed_params)
        p_va = b[va] + fit_predict(model_name, best_params, Xtr, (y - b)[tr], Xva, seed)
        best_val_rmse = float(np.sqrt(np.mean((y[va] - p_va) ** 2)))
        n_trials = 0
        tuning_mode = "fixed_from_seed42"
    # 同一训练段模型（未用验证集重拟合）的测试预测：严格 <3000 K / 严格 train-only
    p_te_norefit = b[te] + fit_predict(model_name, best_params, Xtr,
                                       (y - b)[tr], Xte_tr, seed)
    m_nr = metrics(y[te], p_te_norefit)
    # train+val 重拟合（验证标签只用于选参，之后并入训练）
    trva = np.sort(np.concatenate([tr, va]))
    med_tv = X.iloc[trva].median(numeric_only=True)
    Xtrva = X.iloc[trva].fillna(med_tv)
    Xte = X.iloc[te].fillna(med_tv)
    p_te = b[te] + fit_predict(model_name, best_params, Xtrva,
                               (y - b)[trva], Xte, seed)
    m_refit = metrics(y[te], p_te)
    row = dict(
        protocol=protocol, seed=int(seed), target=target, model=model_name,
        baseline_col=BASELINE_COL[target], n_trials=n_trials,
        tuning_mode=tuning_mode,
        n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
        best_params=json.dumps(best_params, ensure_ascii=False, sort_keys=True,
                               default=list),
        val_r2=float(r2_score(y[va], p_va)),
        val_rmse=float(best_val_rmse),
        val_mae=float(mean_absolute_error(y[va], p_va)),
        norefit_r2=m_nr["r2"], norefit_rmse=m_nr["rmse"],
        norefit_mae=m_nr["mae"], norefit_bias=m_nr["bias"],
        refit_r2=m_refit["r2"], refit_rmse=m_refit["rmse"],
        refit_mae=m_refit["mae"], refit_bias=m_refit["bias"],
        baseline_test_r2=float(r2_score(y[te], b[te])),
        baseline_test_rmse=float(np.sqrt(mean_squared_error(y[te], b[te]))),
        elapsed_s=round(time.perf_counter() - t0, 2))
    if write:
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(),
                                   index=False, encoding="utf-8-sig")
    print(f"[{protocol} seed={seed}] {target:>13s} | {model_name:<17s} "
          f"val={best_val_rmse:.4f} norefit={m_nr['rmse']:.4f} "
          f"refit={m_refit['rmse']:.4f} R2={m_refit['r2']:+.4f} "
          f"({row['elapsed_s']}s)", flush=True)
    return row


def run_protocol(protocol: str, seeds: list[int], df: pd.DataFrame,
                 X: pd.DataFrame, resume: bool = True) -> None:
    out_csv = OUT / f"main_protocol_metrics_{protocol}.csv"
    done = set()
    if resume and out_csv.exists():
        old = pd.read_csv(out_csv)
        done = set(map(tuple, old[["protocol", "seed", "target", "model"]]
                       .astype(str).to_numpy().tolist()))
    params_lookup: dict[tuple[str, str], dict] = {}
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        s0 = old[old["seed"] == SEEDS[0]]
        for _, row in s0.iterrows():
            try:
                params_lookup[(row["target"], row["model"])] = json.loads(row["best_params"])
            except Exception:
                pass
    for seed in seeds:
        pending_fixed = []
        for target in CURVES:
            for model_name in MODELS:
                key = tuple(map(str, [protocol, seed, target, model_name]))
                if key in done:
                    print(f"skip done {key}", flush=True)
                    continue
                if seed != SEEDS[0] and (target, model_name) in params_lookup:
                    pending_fixed.append((target, model_name))
                    continue
                row = run_task(protocol, seed, target, model_name, df, X, out_csv)
                try:
                    params_lookup[(target, model_name)] = json.loads(row["best_params"])
                except Exception:
                    pass
        if pending_fixed:
            rows = Parallel(n_jobs=8)(
                delayed(run_task)(protocol, seed, target, model_name, df, X, out_csv,
                                  fixed_params=params_lookup[(target, model_name)],
                                  write=False)
                for target, model_name in pending_fixed)
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(),
                                      index=False, encoding="utf-8-sig")


def aggregate() -> None:
    mats = []
    for p in PROTOCOLS:
        f = OUT / f"main_protocol_metrics_{p}.csv"
        if f.exists():
            mats.append(pd.read_csv(f))
    if not mats:
        print("no metrics files yet")
        return
    met = pd.concat(mats, ignore_index=True)
    met = met.drop_duplicates(["protocol", "seed", "target", "model"],
                              keep="last").sort_values(
        ["protocol", "seed", "target", "model"])
    met.to_csv(OUT / "main_protocol_metrics.csv", index=False,
               encoding="utf-8-sig")

    # 每 (protocol, seed, target) 用 val_rmse 选模型族（测试集不参与选模）
    sel_rows = []
    for (p, s, t), sub in met.groupby(["protocol", "seed", "target"]):
        best = sub.loc[sub["val_rmse"].idxmin()]
        sel_rows.append(best.to_dict())
    sel = pd.DataFrame(sel_rows).sort_values(["protocol", "seed", "target"])
    sel.to_csv(OUT / "main_protocol_selected.csv", index=False,
               encoding="utf-8-sig")

    # 跨种子汇总：选模结果
    sum_rows = []
    for (p, t), sub in sel.groupby(["protocol", "target"]):
        families = sub["model"].value_counts().to_dict()
        sum_rows.append(dict(
            protocol=p, target=t, n_seeds=len(sub),
            selected_families=json.dumps(families, ensure_ascii=False),
            val_rmse_mean=sub["val_rmse"].mean(),
            val_rmse_sd=sub["val_rmse"].std(ddof=1),
            norefit_rmse_mean=sub["norefit_rmse"].mean(),
            norefit_rmse_sd=sub["norefit_rmse"].std(ddof=1),
            norefit_r2_mean=sub["norefit_r2"].mean(),
            norefit_r2_sd=sub["norefit_r2"].std(ddof=1),
            refit_rmse_mean=sub["refit_rmse"].mean(),
            refit_rmse_sd=sub["refit_rmse"].std(ddof=1),
            refit_r2_mean=sub["refit_r2"].mean(),
            refit_r2_sd=sub["refit_r2"].std(ddof=1),
            refit_mae_mean=sub["refit_mae"].mean(),
            baseline_test_rmse_mean=sub["baseline_test_rmse"].mean(),
            baseline_test_r2_mean=sub["baseline_test_r2"].mean()))
    pd.DataFrame(sum_rows).to_csv(OUT / "main_protocol_summary_selected.csv",
                                  index=False, encoding="utf-8-sig")

    # 跨种子汇总：按模型族
    bm_rows = []
    for (p, t, m), sub in met.groupby(["protocol", "target", "model"]):
        bm_rows.append(dict(
            protocol=p, target=t, model=m, n_seeds=len(sub),
            val_rmse_mean=sub["val_rmse"].mean(),
            val_rmse_sd=sub["val_rmse"].std(ddof=1),
            norefit_rmse_mean=sub["norefit_rmse"].mean(),
            norefit_rmse_sd=sub["norefit_rmse"].std(ddof=1),
            norefit_r2_mean=sub["norefit_r2"].mean(),
            refit_rmse_mean=sub["refit_rmse"].mean(),
            refit_rmse_sd=sub["refit_rmse"].std(ddof=1),
            refit_r2_mean=sub["refit_r2"].mean(),
            refit_r2_sd=sub["refit_r2"].std(ddof=1),
            refit_mae_mean=sub["refit_mae"].mean(),
            refit_bias_mean=sub["refit_bias"].mean()))
    pd.DataFrame(bm_rows).to_csv(OUT / "main_protocol_summary_bymodel.csv",
                                 index=False, encoding="utf-8-sig")

    # 与旧 diatomic_portability 结果对比（旧结果只存 molecule3 单种子 42、RF 4 组网格）
    old_path = OUT / "portability.csv"
    if old_path.exists():
        comp = []
        new_sel = sel[(sel["protocol"] == "molecule3") &
                      (sel["seed"] == 42)].set_index("target")
        for _, r in pd.read_csv(old_path).iterrows():
            if r["protocol"] != "molecule3":
                continue
            t = r["target"]
            if t not in new_sel.index:
                continue
            nr = new_sel.loc[t]
            comp.append(dict(
                target=t, old_r2_test=r["r2_test"], old_rmse_test=r["rmse_test"],
                old_rmse_val=r["rmse_val"],
                new_r2_test=nr["refit_r2"], new_rmse_test=nr["refit_rmse"],
                new_val_rmse=nr["val_rmse"], new_norefit_rmse=nr["norefit_rmse"],
                selected_model=nr["model"],
                delta_r2=nr["refit_r2"] - r["r2_test"],
                delta_rmse_test=nr["refit_rmse"] - r["rmse_test"]))
        pd.DataFrame(comp).to_csv(OUT / "main_protocol_vs_old.csv", index=False,
                                  encoding="utf-8-sig")
    print("aggregated →", OUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=PROTOCOLS + ["setup"], default="setup")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--no-aggregate", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if args.protocol == "setup":
        df = load_diatomic()
        print(f"双原子表 {len(df)} 行 / {df['molecule'].nunique()} 分子 / "
              f"{df['T/K'].nunique()} 温度点", flush=True)
        build_transfer_table().to_csv(OUT / "features_transfer_v2.csv",
                                      index=False, encoding="utf-8-sig")
        df = baseline_outputs(df)
        print((OUT / "baseline_quality_v2.csv").read_text(encoding="utf-8-sig"))
        if not args.aggregate:
            return

    if args.protocol in PROTOCOLS:
        df = load_diatomic()
        df = baseline_outputs(df)
        X = df[FEATURES_V2].astype(float)
        run_protocol(args.protocol, args.seeds, df, X,
                     resume=not args.no_resume)
    if (args.aggregate or args.protocol in PROTOCOLS) and not args.no_aggregate:
        aggregate()


if __name__ == "__main__":
    main()
