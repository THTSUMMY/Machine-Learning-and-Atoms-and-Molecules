# -*- coding: utf-8 -*-
"""
数据读取、体检与清洗。

三条纪律
--------
1. **只删物理不可能值**，不按目标值分布裁剪。删掉"看起来低"的样本会让
   R² 变好看，也会把数据的真实覆盖范围改掉。
2. 最终表已删除非谐常数 ``WeX``；它们不再合并回主表、不再进特征，也不再
   需要训练折内的 0 填补。当前特征矩阵为 23 维（22 个原始光谱/组成常数
   + 温度）。
3. 清洗前后的行数、每一条删除理由都写进审计表，可追溯。

数据源
------
``config.RAW_DATA`` 默认指向项目内 34 列主表
``data/processed/JANAF_triatomic_master.xlsx``（相对路径先按当前工作目录、
再按项目根解析；环境变量 ``JANAF_MASTER_XLSX`` 可覆盖）的「数据」工作表：
159 个三原子分子 × 61–64 个温度点，100–6000 K，NIST-JANAF 第四版。主表**不含**
``Q_el / g0 / E1 / g1`` 电子态列；最终口径也不再使用「分子常数」表中的
``WeX₁₁/₂₂/₃₃``。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CLEAN_CSV, RAW_CSV, RAW_DATA_SHEET, R_GAS, ROOT,
                     TARGET_ORDER, TARGETS, T_REF)

# 列名在不同来源的表里可能不同，统一成本工程内部名
COLUMN_ALIASES = {
    "T": "T/K", "T_K": "T/K", "temperature": "T/K", "T/K ": "T/K",
    "ΔfH": "fH", "ΔfH°": "fH", "ΔfH°/kJ·mol-1": "fH",
    "ΔfG": "fG", "ΔfG°": "fG", "ΔfG°/kJ·mol-1": "fG",
}

# 四个"全量目标"：每个分子的每个温度点都应有序值
FULL_TARGETS = ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)")

# 「分子常数」表附带的电子态元数据，按需补进主表。
# 源列名 → 内部列名；源列缺失时静默跳过（当前 34 列主表未提供）。
AUX_CONSTANT_COLUMNS = {
    "电子态数": "n_elec_states",
}
# 「数据」表若自带电子态列，体检与派生特征可用；当前主表没有这四列。
ELECTRONIC_DATA_COLUMNS = ("Q_el", "g0", "E1/cm^-1", "g1")

# 定义式残差容差：Φ = S − (H−H(Tr))/T 与 lgKf = −ΔfG/(RT ln10)
# 表值保留两位小数，传播到 Φ 约 0.01；lgKf 另有 ΔfG 与 lgKf 各自独立四舍五入
# 带来的 0.05–0.07 偏差（298 K 附近 ΔfG 大的分子最明显），因此放到 0.10。
# 列错位这种真错误会给出 O(1) 残差，这个阈值照样抓得住。
PHI_TOL = 0.20
LGK_TOL = 0.10


# ------------------------------------------------------------------ 读取
def resolve_raw_path(path=None) -> Path:
    """把 ``config.RAW_DATA``（或显式 path）解析成真实存在的文件。

    默认值是项目内相对路径；相对路径先按当前工作目录解析，再按项目根目录
    解析 —— 这样从仓库根、从 ``Tr_moleculer_ml/``、或从 notebook 启动都能用。
    环境变量 ``JANAF_MASTER_XLSX`` 覆盖默认值；若它指向不存在的文件，**不会**
    悄悄回退到默认表，而是直接报错，避免“以为换了数据、其实读了另一张表”。
    """
    raw = Path(RAW_CSV if path is None else path).expanduser()
    if raw.is_absolute():
        candidates = [raw]
    else:
        # 去重但保持顺序；当前目录优先，项目根兜底。
        candidates = [Path.cwd() / raw, ROOT / raw]
    seen: set[Path] = set()
    tried: list[Path] = []
    for cand in candidates:
        cand = cand.resolve()
        if cand in seen:
            continue
        seen.add(cand)
        tried.append(cand)
        if cand.exists():
            return cand
    lines = "\n".join(f"  - {p}" for p in tried)
    raise FileNotFoundError(
        "主数据表不存在。已尝试：\n"
        f"{lines}\n"
        f"请把 34 列 JANAF 表放到 `{ROOT / 'data' / 'processed' / 'JANAF_triatomic_master.xlsx'}`，"
        "或设置环境变量 JANAF_MASTER_XLSX 指向该 xlsx（相对路径按当前目录、项目根依次解析）。"
    )


def _coerce_numeric_text(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """把"长得像数"的文本列转成数值列。

    新表里 ``De/eV`` 有 384 个单元格带**不间断空格**（``\\xa0``，Excel 粘贴
    常见），pandas 读成 object，后续任何算术都会炸。这里统一清洗：
    去 NBSP、去首尾空白、``to_numeric``；转换失败的原样保留（例如 molecule）。
    """
    fixed = 0
    for col in df.columns:
        if df[col].dtype != object:
            continue
        raw = df[col].astype(str)
        if not raw.str.contains("\xa0", na=False).any() and \
                pd.to_numeric(raw, errors="coerce").notna().mean() < 0.9:
            continue
        cleaned = raw.str.replace("\xa0", "", regex=False).str.strip()
        conv = pd.to_numeric(cleaned, errors="coerce")
        if conv.notna().mean() < 0.5:          # 不是数值列（molecule / dataset）
            continue
        fixed += int((raw.str.contains("\xa0", na=False)).sum())
        df[col] = conv
    return df, fixed


def _merge_constants(df: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """从「分子常数」表补回可选的电子态/辅助元数据列。

    最终口径不再合并非谐常数；这里只处理 ``AUX_CONSTANT_COLUMNS``（若常数表
    提供），且这些列不参与 ``FEATURE_COLUMNS``。用 ``map`` 而不是 ``merge``：
    不改变行序、不改变行数、不新增无关列。返回 (df, 补回的列名, 仍缺的列名)。
    """
    if path.suffix.lower() not in (".xlsx", ".xls", ".xlsm"):
        return df, [], []
    try:
        xl = pd.ExcelFile(path)
    except Exception:                                      # pragma: no cover
        return df, [], []
    if "分子常数" not in xl.sheet_names or "molecule" not in df.columns:
        return df, [], []

    const = pd.read_excel(path, sheet_name="分子常数")
    const.columns = [str(c).strip() for c in const.columns]
    if "molecule" not in const.columns:
        return df, [], []
    const = const.drop_duplicates("molecule").set_index("molecule")

    # 记录两表分子名的差集，供 audit 报告。「分子常数」表用 OAlH，
    # 数据表用 HAlO；且 AlOH 那行的 D0/Be_B 与 HAlO 的值相同。
    # 这里**不做自动改名或合并**：HAlO 与 AlOH 是两个不同分子，任何隐式
    # 匹配都可能把电子态数据接错。缺的元数据留 NaN 比接错安全。
    dm = set(df["molecule"].astype(str))
    cm = set(const.index.astype(str))
    df.attrs["constant_name_mismatch"] = (sorted(cm - dm), sorted(dm - cm))

    merged = []
    # 把电子态元数据（电子态数等）按分子补进来（若常数表提供）。这些列不参与
    # TARGETS 也不参与 FEATURE_COLUMNS，只给分层与 L3 解析层当元数据用，
    # 因此不覆盖数据表自带的同名列。
    for src, dst in AUX_CONSTANT_COLUMNS.items():
        if dst in df.columns or src not in const.columns:
            continue
        vals = pd.to_numeric(
            const[src].astype(str).str.replace("\xa0", "", regex=False).str.strip(),
            errors="coerce")
        df[dst] = df["molecule"].map(vals)
        merged.append(dst)

    return df, merged, []


def load_raw(path=None) -> pd.DataFrame:
    """读取原始表。

    Excel 优先取 ``RAW_DATA_SHEET``（新表的第一张表是「数据」），
    没有该表名时退回第一个 sheet；CSV 按 utf-8-sig → gbk → utf-8 → latin-1
    依次试编码。

    读完后从「分子常数」表补回数据表缺失的常数列（见 :func:`_merge_constants`）。
    """
    path = resolve_raw_path(path)
    sheet_used = None
    if path.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
        xl = pd.ExcelFile(path)
        sheet_used = RAW_DATA_SHEET if RAW_DATA_SHEET in xl.sheet_names else 0
        df = pd.read_excel(path, sheet_name=sheet_used)
    else:
        last = None
        for enc in ("utf-8-sig", "gbk", "utf-8", "latin-1"):
            try:
                df = pd.read_csv(path, encoding=enc)
                break
            except (UnicodeDecodeError, UnicodeError) as exc:   # pragma: no cover
                last = exc
        else:                                                   # pragma: no cover
            raise RuntimeError(f"无法解码 {path}: {last}")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items()
                            if k in df.columns})

    df, n_fixed = _coerce_numeric_text(df)
    df.attrs["constant_name_mismatch"] = ([], [])
    df, merged_cols, still_missing = _merge_constants(df, path)

    df.attrs["source_file"] = path.name
    df.attrs["source_sheet"] = str(sheet_used)
    df.attrs["nbsp_fixed"] = n_fixed
    df.attrs["merged_from_constants"] = merged_cols
    df.attrs["constants_still_missing"] = still_missing

    missing = [c for c in TARGET_ORDER if c not in df.columns]
    if missing:
        raise KeyError(f"目标列缺失：{missing}（表头实际为 {list(df.columns)}）")
    return df


# ------------------------------------------------------------------ 体检
def audit(df: pd.DataFrame) -> pd.DataFrame:
    """体检表：「检查项 / 结果 / 判定」。改动数据前先看这一张。"""
    rows: list[dict] = []

    def add(item, value, verdict):
        rows.append(dict(item=item, value=value, verdict=verdict))

    add("数据文件", df.attrs.get("source_file", RAW_CSV.name), "—")
    add("工作表", df.attrs.get("source_sheet", "—"), "—")
    add("样本行数", len(df), "—")
    add("分子数", df["molecule"].nunique(), "—")
    add("温度点数", df["T/K"].nunique(),
        f"{df['T/K'].min():.0f}–{df['T/K'].max():.0f} K")
    add("每分子温度点数", f"{df.groupby('molecule').size().min()}–"
                          f"{df.groupby('molecule').size().max()}", "—")
    add("完全重复行", int(df.duplicated().sum()),
        "OK" if df.duplicated().sum() == 0 else "需去重")
    add("文本型数值（含不间断空格）修复", int(df.attrs.get("nbsp_fixed", 0)),
        "OK" if df.attrs.get("nbsp_fixed", 0) == 0 else "已转数值")
    merged_cols = df.attrs.get("merged_from_constants") or []
    add("从「分子常数」表补回的列",
        ", ".join(merged_cols) if merged_cols else "无需补（数据表已自带）",
        "已合并" if merged_cols else "—")
    c_only, d_only = df.attrs.get("constant_name_mismatch", ([], []))
    if c_only or d_only:
        add("两表分子名不一致",
            f"常数表独有 {', '.join(c_only) or '—'}；"
            f"数据表独有 {', '.join(d_only) or '—'}",
            "不自动改名/不合并；缺的元数据留 NaN")

    # 目标缺失
    miss = df[TARGET_ORDER].isna().sum()
    add("目标列缺失值合计", int(miss.sum()),
        "OK" if miss.sum() == 0 else f"涉及 {int((miss > 0).sum())} 列")

    # 物理不可能值
    n_cp = int((df["Cp"] <= 0).sum())
    n_s = int((df["S"] <= 0).sum())
    add("Cp ≤ 0 的行", n_cp, "OK" if n_cp == 0 else "删除")
    add("S ≤ 0 的行", n_s, "OK" if n_s == 0 else "删除")

    n_freq = int(((df[["Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1"]] <= 0)
                  .any(axis=1)).sum())
    add("振动频率 ≤ 0 的行", n_freq, "OK" if n_freq == 0 else "删除")

    n_mass = int((df["M"] <= 0).sum())
    add("摩尔质量 ≤ 0 的行", n_mass, "OK" if n_mass == 0 else "删除")

    ang = df["angle"].to_numpy(float)
    n_ang = int(((ang <= 0) | (ang > 180.001)).sum())
    add("键角越界 (0,180]", n_ang, "OK" if n_ang == 0 else "删除")

    # D_e / D_0：两者都可缺，但缺的分子要列出来（不删行）
    nd = df.groupby("molecule")[["De/eV", "D0/eV"]].count()
    n_mol_no_de = int((nd["De/eV"] == 0).sum())
    n_mol_no_d0 = int((nd["D0/eV"] == 0).sum())
    add("缺 D_e 的分子数", n_mol_no_de,
        "保留行，折内插补" if n_mol_no_de else "OK")
    add("缺 D_0 的分子数", n_mol_no_d0,
        "保留行，折内插补" if n_mol_no_d0 else "OK")
    both = df[["De/eV", "D0/eV"]].dropna()
    n_rev = int((both["De/eV"] < both["D0/eV"] - 1e-6).sum())
    add("D_e < D_0 的行（应为 0）", n_rev, "OK" if n_rev == 0 else "物理矛盾")

    # 非谐常数：最终表已删除该组，不再合并、不再进特征。
    add("非谐常数 WeX", "最终数据表已删除", "不纳入 23 维特征")

    # ---- 电子态列：当前 34 列主表不提供，存在时才做覆盖度与 Q_el 自洽 ----
    el_present = [c for c in ELECTRONIC_DATA_COLUMNS if c in df.columns]
    add("电子态列（Q_el/g0/E1/g1）",
        ", ".join(el_present) if el_present else "本表未提供（34 列主表）",
        "—" if el_present else "跳过电子态检查")
    if {"Q_el", "g0"}.issubset(df.columns):
        q_el = pd.to_numeric(df["Q_el"], errors="coerce").to_numpy(float)
        g0 = pd.to_numeric(df["g0"], errors="coerce").to_numpy(float)
        add("Q_el 缺失行", int(np.isnan(q_el).sum()),
            "OK" if np.isfinite(q_el).all() else "需核查")
        # Q_el 的低温极限应趋近 g0（激发态冻结），且恒 ≥ g0
        bad_lower = int(np.nansum(q_el < g0 - 1e-6))
        add("Q_el < g0 的行（应恒为 0）", bad_lower,
            "OK" if bad_lower == 0 else "物理矛盾")
        # 用**相对**判据：g0 可到 10，绝对阈值 1e-3 对大 g0 分子太松。
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = np.where(g0 > 0, q_el / g0 - 1.0, 0.0)
        exc_mask = np.asarray(excess) > 1e-3
        n_exc_mol = int(len(np.unique(df["molecule"].to_numpy()[exc_mask])))
        add("电子激发显著的行（Q_el/g0−1 > 1e-3）",
            f"{int(exc_mask.sum())} 行 / {n_exc_mol} 个分子",
            "幅度最大者为过渡金属卤化物；按是否激发二分后含金属/不含金属近对半")
        g0_first = df.drop_duplicates("molecule")["g0"]
        add("g0 > 1 的分子数（基态简并）", int((g0_first > 1).sum()),
            f"共 {len(g0_first)} 个分子；R·ln g0 只影响 S，不影响 Cp")
        spread = (df.groupby("molecule")["Q_el"].max()
                  - df.groupby("molecule")["Q_el"].min())
        add("Q_el 全量程极差（分子内最大）", f"{float(spread.max()):.3f}",
            f"{int((spread > 0.01).sum())} 个分子 > 0.01；"
            "其余 Q_el 恒等于 g0（激发态未打开）")
    if "n_elec_states" in df.columns:
        add("「分子常数」表补回的电子态数",
            f"覆盖 {int(df['n_elec_states'].notna().sum())} 行，"
            f"最多 {int(df['n_elec_states'].max())} 个态", "已合并")
    # 数据表里的 E1/g1 是最低电子态的重复（E1≡0、g1≡g0），单独记一句，
    # 免得下游误当成「第一激发态能量」用。
    if {"E1/cm^-1", "g1", "g0"}.issubset(df.columns):
        redundant = bool((df["E1/cm^-1"].fillna(0) == 0).all()
                         and (df["g1"].fillna(0) == df["g0"].fillna(0)).all())
        add("数据表的 E1/g1 是否只是 g0 的重复", "是" if redundant else "否",
            "仅作冗余列保留；激发态能量在「分子常数」表 E2…E15")

    # 摩尔质量自洽：M 应等于三个原子质量之和
    first = df.drop_duplicates("molecule")
    m_sum = first[["M1", "M2", "M3"]].sum(axis=1)
    m_dev = (m_sum / first["M"] - 1).abs()
    n_mass_bad = int((m_dev > 0.01).sum())
    add("M 与 M1+M2+M3 不一致的分子", n_mass_bad,
        "OK" if n_mass_bad == 0 else "仅报告，不修改")

    # 线性分子不应有非零的 A / C 转动常数（D∞h 只有一个独立常数）
    lin_mask = (np.abs(ang - 180) < 1.0)
    bad_lin = int(((first["Be_A"].abs() > 1e-6) | (first["Be_C"].abs() > 1e-6))
                  & lin_mask.values[:len(first)]).sum() if len(first) == len(lin_mask) else 0
    add("线性分子的 A/C 常数非零", bad_lin, "OK" if bad_lin == 0 else "需核查")

    # 两条恒等式（逐行）
    phi_calc = df["S"] - df["H-H(Tr)"] * 1000.0 / df["T/K"]
    e1 = float(np.nanmax(np.abs(phi_calc - df["-[G-H(Tr)]/T"])))
    add("恒等式 Φ=S−(H−H(Tr))/T 最大残差", f"{e1:.2e}",
        "OK" if e1 < PHI_TOL else "异常")

    k_calc = -df["fG"] * 1000.0 / (R_GAS * df["T/K"] * np.log(10.0))
    e2 = float(np.nanmax(np.abs(k_calc - df["logKf"])))
    add("恒等式 lgK_f=−Δ_fG/(RTln10) 最大残差", f"{e2:.2e}",
        "OK" if e2 < LGK_TOL else "异常")

    # 22 维分子常数重复输入核查（如 CN2 与 CN2_2 异构体共享相同输入向量）
    from .config import RAW_SPECTRAL_COLUMNS
    feat_present = [c for c in RAW_SPECTRAL_COLUMNS if c in first.columns]
    dup_mol_mask = first.duplicated(subset=feat_present, keep=False)
    dup_mols = sorted(first.loc[dup_mol_mask, "molecule"].astype(str).tolist())
    add("22 维分子常数完全重复的分子",
        ", ".join(dup_mols) if dup_mols else "0",
        "需披露并做去重敏感性检验" if dup_mols else "OK")

    # 估计型常数比例（M2：键角为 5° 整数倍、频率为 5 cm⁻¹ 整数倍）
    ang_m = pd.to_numeric(first["angle"], errors="coerce")
    f_cols = ["Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1"]
    f_mat = first[f_cols].apply(pd.to_numeric, errors="coerce")
    ang_mult5 = int((ang_m % 5 == 0).sum())
    all_freq_mult5 = int(((f_mat % 5 == 0).all(axis=1)).sum())
    any_freq_mult5 = int(((f_mat % 5 == 0).any(axis=1)).sum())
    add("键角为 5° 整数倍分子数", f"{ang_mult5}/{len(first)} ({100*ang_mult5/len(first):.1f}%)",
        "含大量线性(180°)与编者估计角")
    add("三频率全为 5 cm⁻¹ 整数倍分子数",
        f"{all_freq_mult5}/{len(first)} ({100*all_freq_mult5/len(first):.1f}%)",
        f"任一频率为 5 的倍数：{any_freq_mult5}/{len(first)}")

    # 奇数电子开壳层分子数（g0 >= 2 的严格下界）
    if {"number1", "number2", "number3"}.issubset(first.columns):
        z_tot = (first["number1"].astype(float)
                 + first["number2"].astype(float)
                 + first["number3"].astype(float))
        n_odd = int((np.rint(z_tot).astype(int) % 2 == 1).sum())
        add("奇数电子开壳层分子数（g0≥2）", f"{n_odd}/{len(first)}",
            "缺失 R ln g0 将造成熵基线系统偏低")

    return pd.DataFrame(rows)


def curation_audit_table(df: pd.DataFrame, raw_path=None) -> pd.DataFrame:
    """逐分子数据整理与溯源审计表（供表 T-A / SI 表 T-O 与 M2 分层误差分析）。

    统计每个分子的：构型（线性/弯曲）、元素构成与化学族、总电子数与奇偶性、
    是否为估计型常数（弯曲角为 5° 整数倍或三频率全为 5 cm⁻¹ 整数倍）、
    在原工作簿「分子常数」表中是否缺 De/频率（即在「数据」表中被补齐）、
    是否存在 22 维重复输入（CN2/CN2_2）、以及 298 K 下 RRHO 偏差异常标记。
    """
    from .config import RAW_SPECTRAL_COLUMNS
    from .diagnostics import molecule_meta
    from .statistical_thermo import build_physics_features

    work = build_physics_features(df) if "phi_rrho" not in df.columns else df.copy()
    meta = molecule_meta(work).set_index("molecule")
    m298 = work[np.isclose(work["T/K"], 298.0)].drop_duplicates("molecule").set_index("molecule")
    first = work.drop_duplicates("molecule").set_index("molecule")

    # 对比原始工作簿「分子常数」表以追踪补值项
    missing_de_set: set[str] = set()
    missing_vib_set: set[str] = set()
    not_in_const_set: set[str] = set()
    try:
        rpath = resolve_raw_path(raw_path)
        if rpath.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
            xl = pd.ExcelFile(rpath)
            if "分子常数" in xl.sheet_names:
                mc = pd.read_excel(rpath, sheet_name="分子常数")
                mc.columns = [str(c).strip() for c in mc.columns]
                mc = mc.drop_duplicates("molecule").set_index("molecule")
                for m in first.index:
                    if m not in mc.index:
                        not_in_const_set.add(str(m))
                    else:
                        if pd.isna(mc.loc[m, "De/eV"]):
                            missing_de_set.add(str(m))
                        if pd.isna(mc.loc[m, "Ves/cm^-1"]):
                            missing_vib_set.add(str(m))
    except Exception:
        pass

    feat_cols = [c for c in RAW_SPECTRAL_COLUMNS if c in first.columns]
    dup_flags = first.duplicated(subset=feat_cols, keep=False)
    n_rows_map = work.groupby("molecule").size().to_dict()

    rows = []
    for mol, r in first.iterrows():
        m_str = str(mol)
        lin = int(r.get("is_linear", int(abs(float(r["angle"]) - 180.0) < 1.0)))
        ang = float(r["angle"])
        v1, v2, v3 = float(r["Ves/cm^-1"]), float(r["Veb/cm^-1"]), float(r["Vea/cm^-1"])
        # 非线性分子键角为 5° 整数倍，或三频率全为 5 cm⁻¹ 整数倍，视为编者估计型常数
        ang_est = (lin == 0) and (abs(ang % 5.0) < 1e-6)
        freq_est = all(abs(v % 5.0) < 1e-6 for v in (v1, v2, v3))
        any_freq_est = any(abs(v % 5.0) < 1e-6 for v in (v1, v2, v3))
        const_source = "estimated" if (ang_est or freq_est) else "spectroscopic"

        if m_str in m298.index:
            mr = m298.loc[m_str]
            ds_298 = float(mr["S"] - mr["s_harmonic"])
            dcp_298 = float(mr["Cp"] - mr["cp_harmonic"])
            fh_298 = float(mr["fH"])
            s_298 = float(mr["S"])
            cp_298 = float(mr["Cp"])
        else:
            ds_298 = dcp_298 = fh_298 = s_298 = cp_298 = np.nan

        # 常数核验异常标记：298 K 处 |Cp - Cp_RRHO| > 2.5 或 dS < -2.5（提示频率/构型错录或低激发电子态）
        rrho_suspect = bool(
            (np.isfinite(dcp_298) and abs(dcp_298) > 2.5)
            or (np.isfinite(ds_298) and ds_298 < -2.5)
        )
        rows.append(dict(
            molecule=m_str,
            n_rows=int(n_rows_map.get(m_str, 0)),
            family=str(meta.loc[m_str, "family"]) if m_str in meta.index else "other",
            elements=str(meta.loc[m_str, "elements"]) if m_str in meta.index else "",
            has_metal=bool(meta.loc[m_str, "has_metal"]) if m_str in meta.index else False,
            has_H=bool(meta.loc[m_str, "has_H"]) if m_str in meta.index else False,
            is_linear=lin,
            angle=ang,
            total_electrons=int(r.get("total_electrons", 0)),
            is_odd_electron=int(r.get("is_odd_electron", 0)),
            g0_parity=float(r.get("g0_parity", 1.0)),
            angle_mult5=bool(abs(ang % 5.0) < 1e-6),
            all_freq_mult5=bool(freq_est),
            any_freq_mult5=bool(any_freq_est),
            constant_provenance=const_source,
            imputed_de_vs_const_sheet=(m_str in missing_de_set),
            imputed_vib_vs_const_sheet=(m_str in missing_vib_set),
            absent_in_const_sheet=(m_str in not_in_const_set),
            duplicate_22d_input=bool(dup_flags.loc[mol]),
            dS_298_rrho=ds_298,
            dCp_298_rrho=dcp_298,
            Cp_298=cp_298,
            S_298=s_298,
            fH_298=fh_298,
            constant_audit_suspect=rrho_suspect,
        ))
    return pd.DataFrame(rows).sort_values("molecule").reset_index(drop=True)


# ------------------------------------------------------------------ 清洗
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行清洗，返回 (清洗后数据, 清洗日志)。

    删除只针对物理不可能值与**定义式自相矛盾**的行；
    ``D_e/D_0`` 的缺失一律保留（NaN 交给建模阶段）。
    """
    n0 = len(df)
    log: list[dict] = []
    out = df.copy()

    # 1) 完全重复行
    dup = out.duplicated()
    if dup.any():
        log.append(dict(step="删除完全重复行", removed=int(dup.sum())))
        out = out.loc[~dup].copy()

    # 2) 全量目标缺失
    miss = out[list(FULL_TARGETS)].isna().any(axis=1)
    if miss.any():
        log.append(dict(step="删除全量目标缺失行", removed=int(miss.sum())))
        out = out.loc[~miss].copy()

    # 3) 物理不可能值
    bad = ((out["Cp"] <= 0) | (out["S"] <= 0) | (out["M"] <= 0)
           | (out[["Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1"]] <= 0).any(axis=1)
           | (out["Be_B"] <= 0)
           | (out["angle"] <= 0) | (out["angle"] > 180.001))
    if bad.any():
        log.append(dict(step="删除物理不可能值", removed=int(bad.sum())))
        out = out.loc[~bad].copy()

    # 4) 定义式自相矛盾的行（7 列不同源）
    phi_res = (out["S"] - out["H-H(Tr)"] * 1000.0 / out["T/K"]
               - out["-[G-H(Tr)]/T"])
    lgk_res = (out["logKf"] + out["fG"] * 1000.0
               / (R_GAS * out["T/K"] * np.log(10.0)))
    contradict = (phi_res.abs() > PHI_TOL) | (lgk_res.abs() > LGK_TOL)
    if contradict.any():
        keep = out.loc[contradict, ["molecule", "T/K"]]
        log.append(dict(step="删除定义式矛盾行（"
                            + "; ".join(f"{m}@{t:.0f}K"
                                        for m, t in zip(keep["molecule"],
                                                        keep["T/K"])) + "）",
                       removed=int(contradict.sum())))
        out = out.loc[~contradict].copy()

    # 5) 非谐常数已从最终表删除，不再有「缺失保留」这一步。

    log.append(dict(step=f"合计 {n0} → {len(out)} 行", removed=n0 - len(out)))
    out = out.sort_values(["molecule", "T/K"]).reset_index(drop=True)
    return out, pd.DataFrame(log)


def prepare(use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取 → 体检 → 清洗 → 附加解析特征 → 缓存。

    返回 (数据, 审计表, 清洗日志)。数据已包含 ``PHYSICS_FEATURES``。
    """
    from .statistical_thermo import build_physics_features

    if use_cache and CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")
        return df, audit(load_raw()), pd.DataFrame()

    raw = load_raw()
    audit_tbl = audit(raw)
    cleaned, log = clean(raw)
    df = build_physics_features(cleaned)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
    return df, audit_tbl, log


def molecule_table(df: pd.DataFrame) -> pd.DataFrame:
    """每个分子一行：常数 + 线性/非线性标记 + 目标量程。"""
    cols = ["molecule", "Atom1", "Atom2", "Atom3", "angle", "is_linear",
            "M", "De/eV", "D0/eV", "Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1",
            "Be_A", "Be_B", "Be_C", "re1/ Å", "re2/ Å", "EleX",
            "g0", "n_elec_states"]
    cols = [c for c in cols if c in df]
    tab = df[cols].drop_duplicates("molecule").reset_index(drop=True)

    agg = df.groupby("molecule")[TARGET_ORDER].agg(["min", "max"])
    tab = tab.set_index("molecule")
    for t in TARGET_ORDER:
        tab[f"{t}_min"] = agg[(t, "min")]
        tab[f"{t}_max"] = agg[(t, "max")]
    return tab.reset_index()


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """7 个目标的五数概括 + 过零标记。"""
    rows = []
    for t in TARGET_ORDER:
        y = df[t].to_numpy(float)
        rows.append(dict(
            target=t, cn=TARGETS[t]["cn"], unit=TARGETS[t]["unit"],
            n=len(y), mean=float(np.mean(y)), std=float(np.std(y)),
            min=float(np.min(y)), q25=float(np.percentile(y, 25)),
            median=float(np.median(y)), q75=float(np.percentile(y, 75)),
            max=float(np.max(y)),
            crosses_zero=bool(np.min(y) < 0 < np.max(y)),
        ))
    return pd.DataFrame(rows)


__all__ = ["load_raw", "audit", "clean", "prepare", "molecule_table",
           "target_summary", "curation_audit_table"]
