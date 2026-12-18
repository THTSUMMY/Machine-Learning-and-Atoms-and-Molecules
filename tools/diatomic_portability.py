#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨表可移植性检验（历史对照脚本，非正文协议）：单种子、4 组超参网格、16 维输入（含双原子专有 wexe/ae）。当前正文双原子复核使用 tools/revision_diatomic_main.py（30 组搜索、5 种子、train+val 重拟合）；本脚本仅保留早期可移植性对照，运行产物不得覆盖主协议结果。

检验的不是精度，而是**协议能否照原样执行**：
  1) 参考特征表与目标表的字段交集，逐列判定「可移植 / 不存在」；
  2) 同一套解析基线（双原子 RRHO 闭式）+ 残差学习 + 分子级三段划分；
  3) 同一验证段选模规则，报告选模前后的验证/测试落差；
  4) 与同表随机 8:2 划分对照，量化「划分口径」造成的差距。

产物：outputs_diatomic/portability.csv、features_transfer.csv、summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import config as C  # noqa: E402

OUT = ROOT / "outputs_diatomic"
OUT.mkdir(parents=True, exist_ok=True)

XLSX = ROOT / "data" / "processed" / "JANAF_diatomic_183.xlsx"
if not XLSX.exists():
    XLSX = ROOT / "data" / "processed" / "JANAF_doulb_moleculer_183.xlsx"
SHEET = "gpmax_De_aligned_clean_183"

R = 8.314462618
H = 6.62607015e-34
KB = 1.380649e-23
CM = 2.99792458e10
AMU = 1.66053906660e-27
TR = 298.15
P0 = 1.0e5

# 特征：双原子专有特征（wexe = 非谐常数、ae = 振转耦合）与三原子共享特征
# 同时保留。注意：三原子的 Vea（反对称伸缩 ν3）与双原子的 wexe 物理含义
# 不同，不能互相映射；双原子 we 只对应三原子的 Ves（对称伸缩）。
FEATURES = ["De", "we", "wexe", "Be", "ae", "re", "M", "Mamu",
            "EleX", "number1", "number2", "M1", "M2", "Ele1", "Ele2"]
CURVES = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]


def theta_v(we: np.ndarray) -> np.ndarray:
    return H * CM * we / KB


def theta_r(mamu: np.ndarray, re_ang: np.ndarray) -> np.ndarray:
    inertia = mamu * AMU * (re_ang * 1e-10) ** 2
    return H ** 2 / (8.0 * np.pi ** 2 * inertia * KB)


def rrho_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """双原子谐振子—刚性转子解析基线（逐行闭式，无拟合参数）。"""
    T = df["T/K"].to_numpy(float)
    we = df["we"].to_numpy(float)
    mamu = np.clip(df["Mamu"].to_numpy(float), 1e-3, None)
    re = np.clip(df["re"].to_numpy(float), 1e-3, None)
    sigma = np.where(df["Atom1"].to_numpy() == df["Atom2"].to_numpy(), 2.0, 1.0)
    mass = np.clip(df["M"].to_numpy(float), 1e-3, None) * AMU

    tv = theta_v(we)
    tr = theta_r(mamu, re)
    x = tv / T

    s_trans = R * (np.log((2 * np.pi * mass * KB * T / H ** 2) ** 1.5 * KB * T / P0) + 2.5)
    s_rot = R * (np.log(T / (sigma * tr)) + 1.0)
    s_vib = R * (x / np.expm1(x) - np.log(-np.expm1(-x)))
    cp_trans, cp_rot = 2.5 * R, np.ones_like(T) * R
    cp_vib = R * x ** 2 * np.exp(x) / np.expm1(x) ** 2

    h_trans = 2.5 * R * (T - TR)              # J/mol
    h_rot = R * (T - TR)                      # J/mol
    h_vib = R * tv / np.expm1(tv / T) - R * tv / np.expm1(tv / TR)
    h_j = h_trans + h_rot + h_vib             # J/mol（表内 H 列为 kJ/mol）

    out = pd.DataFrame(index=df.index)
    out["Cp"] = cp_trans + cp_rot + cp_vib
    out["S"] = s_trans + s_rot + s_vib
    out["H-H(Tr)"] = h_j / 1000.0
    out["-[G-H(Tr)]/T"] = out["S"] - h_j / T
    return out


def r2(y, p):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def split_molecules(mols, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(mols)))
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr, n_va = int(round(0.7 * n)), int(round(0.15 * n))
    return set(uniq[:n_tr]), set(uniq[n_tr:n_tr + n_va]), set(uniq[n_tr + n_va:])


GRID = [dict(n_estimators=300, max_features=0.5, min_samples_leaf=2),
        dict(n_estimators=300, max_features=0.8, min_samples_leaf=1),
        dict(n_estimators=500, max_features=0.5, min_samples_leaf=1),
        dict(n_estimators=500, max_features=1.0, min_samples_leaf=2)]


def fit_select(Xtr, ytr, Xva, yva, seed=42):
    best, best_r2 = None, -np.inf
    for hp in GRID:
        m = RandomForestRegressor(random_state=seed, n_jobs=-1, **hp).fit(Xtr, ytr)
        r = r2(yva, m.predict(Xva))
        if r > best_r2:
            best, best_r2 = m, r
    return best, best_r2


def run(df, X, mode, seed=42):
    """mode='molecule3' 按分子三段；mode='random' 行级 8:2。"""
    y_all = {t: df[t].to_numpy(float) for t in CURVES}
    if mode == "molecule3":
        s_tr, s_va, s_te = split_molecules(df["molecule"].to_numpy(), seed)
        i_tr = df["molecule"].isin(s_tr).to_numpy()
        i_va = df["molecule"].isin(s_va).to_numpy()
        i_te = df["molecule"].isin(s_te).to_numpy()
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(df))
        n_te = int(0.2 * len(df))
        i_te = np.zeros(len(df), bool); i_te[idx[:n_te]] = True
        i_va = np.zeros(len(df), bool); i_va[idx[n_te:2 * n_te]] = True
        i_tr = ~(i_te | i_va)

    rows = []
    for tgt in CURVES:
        b = df[f"_b_{tgt}"].to_numpy(float)
        y = y_all[tgt]
        # 残差学习：只学 y − b
        m, val_r2 = fit_select(X[i_tr], (y - b)[i_tr], X[i_va], (y - b)[i_va])
        pred_tr = b[i_tr] + m.predict(X[i_tr])
        pred_va = b[i_va] + m.predict(X[i_va])
        pred_te = b[i_te] + m.predict(X[i_te])
        rows.append(dict(protocol=mode, target=tgt,
                         n_train=int(i_tr.sum()), n_val=int(i_va.sum()), n_test=int(i_te.sum()),
                         r2_train=r2(y[i_tr], pred_tr),
                         r2_val=val_r2,
                         r2_test=r2(y[i_te], pred_te),
                         rmse_val=rmse(y[i_va], pred_va),
                         rmse_test=rmse(y[i_te], pred_te),
                         r2_base_test=r2(y[i_te], b[i_te]),
                         rmse_base_test=rmse(y[i_te], b[i_te])))
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_excel(XLSX, sheet_name=SHEET)
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    df = df.dropna(subset=FEATURES + ["T/K"] + CURVES).reset_index(drop=True)
    print(f"双原子表清洗后 {len(df)} 行 / {df['molecule'].nunique()} 个分子 / "
          f"{df['T/K'].nunique()} 个温度点")

    # 特征可移植性清单
    tri = list(C.FEATURE_COLUMNS)
    # 只登记物理含义可对应的列；Vea（ν3 反对称伸缩）不映射到 wexe
    # （非谐常数），三原子主表也已剔除 WeX/ae 这类非谐与振转耦合项。
    mapping = {"De/eV": "De", "Ves/cm^-1": "we",
               "Be_A": "Be", "re1/ Å": "re", "M": "M", "EleX": "EleX",
               "number1": "number1", "number2": "number2", "M1": "M1", "M2": "M2",
               "Ele1": "Ele1", "Ele2": "Ele2"}
    # wexe（ωeχe，非谐性常数）是双原子专有列，三原子主表无对应项，
    # 尤其不能由 Vea（ν3 反对称伸缩基频）映射而来；ae、Mamu 同为专有列。
    extra = {"wexe": "wexe", "ae": "ae", "Mamu": "Mamu"}
    notes = {
        "De/eV": "对应但需单位换算：双原子 De 为 cm^-1，复算特征用 De/eV=De/8065.543937",
        "Ves/cm^-1": "近似对应：三原子 ν1 对称伸缩基频 ↔ 双原子 ωe 谐振频率",
        "Vea/cm^-1": "不可对应：ν3 反对称伸缩基频；双原子无此模式，不可映射为 ωeχe（非谐性常数）",
        "（双原子专有）wexe": "ωeχe 非谐性常数，三原子主表无对应列；不能由 Vea 代替",
        "（双原子专有）ae": "振转耦合常数，双原子专有列",
        "（双原子专有）Mamu": "约化质量，双原子专有列",
    }
    rows = []
    for c in tri:
        rows.append(dict(triatomic_feature=c,
                         diatomic_column=mapping.get(c, ""),
                         transferable="是" if c in mapping else "否",
                         note=notes.get(c, "")))
    for k, v in extra.items():
        rows.append(dict(triatomic_feature=f"（双原子专有）{k}", diatomic_column=v,
                         transferable="新增（三原子无对应列）",
                         note=notes.get(f"（双原子专有）{k}", "")))
    feats = pd.DataFrame(rows)
    feats.to_csv(OUT / "features_transfer.csv", index=False, encoding="utf-8-sig")
    n_t = int((feats.transferable == "是").sum())
    n_no = int((feats.transferable == "否").sum())
    print(f"参考表 23 列 → 可对应 {n_t} 列，不存在/不可对应 {n_no} 列；"
          f"另加双原子专有 {len(extra)} 列（wexe/ae/Mamu）与 T/K，"
          f"实际输入 {len(FEATURES) + 1} 维")

    base = rrho_baseline(df)
    for tgt in CURVES:
        df[f"_b_{tgt}"] = base[tgt].to_numpy()
    X = df[FEATURES + ["T/K"]].astype(float).to_numpy()

    tabs = [run(df, X, "molecule3"), run(df, X, "random")]
    met = pd.concat(tabs, ignore_index=True)
    met.to_csv(OUT / "portability.csv", index=False, encoding="utf-8-sig")

    # 基线质量（解释为什么 Cp/S 的残差很小）
    bl = []
    for tgt in CURVES:
        y = df[tgt].to_numpy(float)
        b = df[f"_b_{tgt}"].to_numpy(float)
        bl.append(dict(target=tgt, r2_baseline=r2(y, b), rmse_baseline=rmse(y, b),
                       bias=float(np.mean(y - b))))
    pd.DataFrame(bl).to_csv(OUT / "baseline_quality.csv", index=False, encoding="utf-8-sig")

    lines = ["# 双原子表可移植性检验\n",
             f"数据：JANAF 双原子表 {len(df)} 行 / {df['molecule'].nunique()} 分子；"
             f"参考特征 {len(tri)} 列中 {n_t} 列可一一对应，{n_no} 列在双原子体系中不存在或物理含义"
             f"不可对应（按规则整列剔除）。双原子表另有 wexe（非谐常数）与 ae（振转耦合）两列，"
             f"三原子主表已剔除这两种非谐/振转耦合描述符，故双原子输入为 16 维（含专有列）"
             f"而三原子为 23 维。\n",
             "| 目标 | 分子外推 R²(测试) | 随机 8:2 R²(测试) | 解析基线 R² |",
             "|---|---|---|---|"]
    for tgt in CURVES:
        a = met[(met.protocol == "molecule3") & (met.target == tgt)].iloc[0]
        b = met[(met.protocol == "random") & (met.target == tgt)].iloc[0]
        lines.append(f"| {tgt} | {a.r2_test:.3f} | {b.r2_test:.3f} | {a.r2_base_test:.3f} |")
    gap = (met[met.protocol == "random"].set_index("target").r2_test
           - met[met.protocol == "molecule3"].set_index("target").r2_test)
    lines.append("\n随机划分相对分子外推的平均 R² 抬升："
                 f"{gap.mean():+.3f}（范围 {gap.min():+.3f} ~ {gap.max():+.3f}）。")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(met.round(3).to_string(index=False))
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
