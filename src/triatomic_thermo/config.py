# -*- coding: utf-8 -*-
"""
全局配置：路径、物理常数、目标定义、特征定义、模型与划分参数。

本文件是**唯一真源** —— 其他模块只从这里取常量，不允许各自硬编码。
改数据路径、改目标列、改超参，只改这里。
"""
from __future__ import annotations

from pathlib import Path
import os

# =====================================================================
# 1. 目录结构
# =====================================================================
ROOT = Path(__file__).resolve().parents[2]          # …/Tr_moleculer_ml

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
# 主数据表：159 个三原子分子 / 10128 行（NIST-JANAF 第四版机读表）。
# 用户指定的 34 列版本：数据 / 分子常数 / 说明 三张表，**不含**电子态列
# （Q_el / g0 / E1 / g1）。
# 路径约定：默认用**项目内相对路径**，由 data_loader 解析（先当前工作目录，
# 再项目根目录）；JANAF_MASTER_XLSX 可覆盖默认值（相对路径也按同一顺序解析），
# 真正的“文件不存在”由 data_loader.load_raw() 给出候选路径与修复提示。
RAW_REL = Path("data") / "processed" / "JANAF_triatomic_master.xlsx"


def _env_raw_data() -> Path | None:
    """环境变量覆盖；相对路径保持相对，交给 data_loader 统一解析。"""
    value = os.environ.get("JANAF_MASTER_XLSX", "").strip()
    return Path(value).expanduser() if value else None


RAW_DATA = _env_raw_data() or RAW_REL
RAW_DATA_SHEET = "数据"                              # 该工作簿: 数据 / 分子常数 / 说明
RAW_CSV = RAW_DATA                                  # 兼容别名：report 用它显示来源文件名
# 兼容导入；新代码一律用 RAW_DATA。
RAW_DATA_MASTER = RAW_DATA

# 清洗缓存：必须与主表同源，否则 prepare()/stage_data 会静默复用其它表算出的特征。
# v5 = 34 列主表删除 WeX 后的 23 维口径（无电子态列、无非谐常数）。
CLEAN_CACHE_STEM = "triatomic_thermo_clean"
CLEAN_CSV = PROCESSED_DIR / "triatomic_thermo_clean_janaf159_v5.csv"

# ---------------------------------------------------------------------
# 残差学习：哪个目标减掉哪条解析基线（对齐 M4 修订口径）
# ---------------------------------------------------------------------
# 4 条热力学曲线目标（Cp / S / Φ / ΔH）均具备无目标泄漏的纯解析 RRHO
# 基线（H_rrho 以 298 K 闭式锚定，phi_rrho = s_harmonic - 1000*H_rrho/T），
# 全部启用 Δ-learning 残差学习（y = b + g）；
# 3 个生成量（fH / fG / logKf）无法仅由单分子光谱常数解析得到（需元素参考态），
# 在主评估中保持直接回归，并与训练集拟合的元素锚/原子化能基线对照。
RESIDUAL_BASELINE: dict[str, str] = {
    "Cp": "cp_harmonic",
    "S": "s_harmonic",
    "-[G-H(Tr)]/T": "phi_rrho",
    "H-H(Tr)": "H_rrho",
}
# 逐目标诊断表（含 skill score 与负结果标记）
RESIDUAL_REPORT = "residual_baseline_report.csv"

OUT_DIR = ROOT / "outputs"
METRIC_DIR = OUT_DIR / "metrics"
PRED_DIR = OUT_DIR / "predictions"
MODEL_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"
REPORT_MD = OUT_DIR / "report.md"

# ---------------------------------------------------------------------
# 第二套产物：分子分组口径（整分子留出 = 外推）。
#
# 与 outputs/ **完全隔离**：两套流程各自读写自己的目录，随机口径的
# 任何产物都不会被分组流程覆盖。共用的只有 data/ 与同一个特征矩阵。
# ---------------------------------------------------------------------
OUT_GROUP = ROOT / "outputs_group"
METRIC_DIR_G = OUT_GROUP / "metrics"
PRED_DIR_G = OUT_GROUP / "predictions"
MODEL_DIR_G = OUT_GROUP / "models"
FIG_DIR_G = OUT_GROUP / "figures"
REPORT_MD_G = OUT_GROUP / "report_group.md"

# ---------------------------------------------------------------------
# 第三套产物：训练/验证/测试三段划分（整分子留出 + 整温度区间留出）。
#
# 与 outputs/、outputs_group/ 完全隔离。验证集只用于调参，测试集只在
# 最后评估一次；测试集既不参与拟合，也不参与超参数选择。
# ---------------------------------------------------------------------
OUT_SPLIT3 = ROOT / "outputs_split3"
METRIC_DIR_3 = OUT_SPLIT3 / "metrics"
PRED_DIR_3 = OUT_SPLIT3 / "predictions"
MODEL_DIR_3 = OUT_SPLIT3 / "models"
FIG_DIR_3 = OUT_SPLIT3 / "figures"
REPORT_MD_3 = OUT_SPLIT3 / "report_split3.md"

# SHAP 解释产物单独放，避免与置换重要性/正式结果混在一起。
# 只读已落盘的最优模型与三段划分，不重训、不碰测试集。
SHAP_DIR_3 = OUT_SPLIT3 / "shap"
SHAP_METRIC_DIR_3 = SHAP_DIR_3 / "metrics"
SHAP_FIG_DIR_3 = SHAP_DIR_3 / "figures"
SHAP_REPORT_3 = SHAP_DIR_3 / "report_shap.md"
SHAP_MAX_ROWS = 240                  # 树模型可解释的测试行上限
SHAP_PERM_ROWS = 80                  # 置换解释器（HGB/NN）的测试行上限
SHAP_BG_ROWS = 100                   # 背景样本上限，只从训练段抽
SHAP_MAX_EVALS = 2 * 23 + 1          # 23 特征：一次完整前向/反向置换

# 只自动创建当前主流程（outputs_split3）需要的目录。
# random/group 是可选复核口径，不作为主表；需要时由 run_pipeline 的
# legacy 入口显式建目录，避免仅 import config 就重新长出空目录。
for _d in (PROCESSED_DIR, METRIC_DIR_3, PRED_DIR_3, MODEL_DIR_3, FIG_DIR_3,
           SHAP_DIR_3):
    _d.mkdir(parents=True, exist_ok=True)

# =====================================================================
# 1c. 两种划分口径的显示文案
# =====================================================================
# 同一张 parity 图，随机口径必须写"分子内插值"、分组口径必须写"整分子留出"，
# 否则两套图混在一起会让人把外推分数当成插值分数。
PROTOCOL_LABEL: dict[str, dict[str, str]] = {
    "random": dict(short="随机 8:2 划分",
                   cn="随机 8:2 划分（分子内插值）",
                   holdout="测试集",
                   note="同一分子的温度点两侧都有"),
    "group": dict(short="分子分组 5 折",
                  cn="分子分组 5 折（整分子留出）",
                  holdout="留出分子",
                  note="测试分子的所有温度点都不在训练集"),
    "molecule3": dict(short="整分子 70/15/15",
                      cn="整分子留出：训练 / 验证 / 测试",
                      holdout="验证 + 测试分子",
                      note="验证集调参，测试集只做最终检查；同一分子的全部温度点同属一段"),
    "temperature3": dict(short="温区 3000/5000 K",
                         cn="整温区留出：<3000 / 3000–5000 / ≥5000 K",
                         holdout="3000–5000 K 验证，≥5000 K 测试",
                         note="同时报告仅用 <3000 K 训练（无重拟合）与 train+val (<5000 K) 重拟合两组结果；测试温区 ≥5000 K 永不参与拟合与调参"),
}

# =====================================================================
# 2. 物理常数（CODATA 2018）
# =====================================================================
R_GAS = 8.314462618                 # J·mol⁻¹·K⁻¹
H_PLANCK = 6.62607015e-34           # J·s
K_BOLTZ = 1.380649e-23              # J/K
C_LIGHT_CM = 2.99792458e10          # cm/s
N_AVOGADRO = 6.02214076e23          # 1/mol

# 1 cm⁻¹ 的能量，换算成 J/mol
CM2J = H_PLANCK * C_LIGHT_CM * N_AVOGADRO      # ≈ 11.96266 J·mol⁻¹
# 特征温度换算系数：θ[K] = 1.438777 × ν[cm⁻¹]
CM2K = H_PLANCK * C_LIGHT_CM / K_BOLTZ         # ≈ 1.438777 K·cm
P_STANDARD = 1.0e5                             # Pa，标准态 1 bar

T_REF = 298.15                      # 参考温度 / K

# =====================================================================
# 3. 目标变量
# =====================================================================
# 列名必须与数据表完全一致（含全角/特殊字符），键是作图用的短标识
TARGETS: dict[str, dict] = {
    "Cp": dict(cn="定压热容 $C_p$", short="Cp", unit="J·mol$^{-1}$·K$^{-1}$",
               folder="01_Cp", crosses_zero=False),
    "S": dict(cn="标准熵 $S^\\circ$", short="S", unit="J·mol$^{-1}$·K$^{-1}$",
              folder="02_Entropy", crosses_zero=False),
    "-[G-H(Tr)]/T": dict(cn="自由能函数 $-[G-H(T_r)]/T$", short="Phi",
                         unit="J·mol$^{-1}$·K$^{-1}$", folder="03_Gibbs_function",
                         crosses_zero=False),
    "H-H(Tr)": dict(cn="焓增量 $H-H(T_r)$", short="dH", unit="kJ·mol$^{-1}$",
                    folder="04_Enthalpy_increment", crosses_zero=False),
    "fH": dict(cn="生成焓 $\\Delta_f H$", short="fH", unit="kJ·mol$^{-1}$",
               folder="05_Formation_enthalpy", crosses_zero=True),
    "fG": dict(cn="生成自由能 $\\Delta_f G$", short="fG", unit="kJ·mol$^{-1}$",
               folder="06_Formation_Gibbs", crosses_zero=True),
    "logKf": dict(cn="生成反应 $\\lg K_f$", short="logKf", unit="—",
                  folder="07_logKf", crosses_zero=True),
}

TARGET_ORDER = list(TARGETS)        # 固定顺序，保证所有产物行列一致

# =====================================================================
# 4. 特征定义
# =====================================================================
# 数据表中的原始光谱/结构常数（"raw"层）
#
# 注意 D_e 与 D_0 是**两个不同的物理量**，这里两者都保留：
#   D_e  势阱底部到解离极限（electronic）—— Morse 参数用它，与形变/非谐性直接相关
#   D_0  首根键断裂能（0 K，自 v=0 能级算起）—— 热化学意义上的真实解离能
#   D_e − D_0 = ΔZPE = ZPE(分子) − ZPE(碎片)，**不是**分子的零点能：
#               解离产物里的双原子碎片自己保留一份零点能，那部分不被扣掉。
#               例：H2O 的谐振 ZPE 是 4501 cm⁻¹，但 D_e−D_0 只有 2633 cm⁻¹
#               （= 4501 − ½ω_e(OH) 的 1868），差的正是 OH 碎片带走的零点能。
# 只用其中一个会让模型在"键强"这一维上缺一半信息。
RAW_SPECTRAL_COLUMNS = [
    "De/eV",            # 势阱深度 D_e（Morse 势底 → 渐近线）/ eV
    "D0/eV",            # 首键断裂能 D_0（0 K，自 v=0 能级）/ eV
    "Ves/cm^-1",        # 对称伸缩频率 ν1
    "Vea/cm^-1",        # 反对称伸缩频率 ν3
    "Veb/cm^-1",        # 弯曲频率 ν2
    "Be_A", "Be_B", "Be_C",   # 三个转动常数 / cm⁻¹
    "re1/ Å", "re2/ Å",       # 两条键长
    "angle",            # 键角 / 度（180 = 线性）
    "M",                # 摩尔质量 / g·mol⁻¹
    "EleX",             # 端原子电负性差
    "number1", "number2", "number3",   # 原子序数
    "M1", "M2", "M3",   # 原子摩尔质量
    "Ele1", "Ele2", "Ele3",            # 原子电负性
]

# 由光谱常数派生的无量纲物理量（"physics"层）
#
# 这些列全部由 statistical_thermo.build_features() 在**不看目标值**的
# 前提下算出。2026-11-25 起它们**不再进特征矩阵**（见下方
# EXCLUDE_ANALYTIC_FEATURES）：解析链路已经是"半个答案"，让模型直接吃它
# 会把"解析法能算的部分"算成模型的功劳。现在它们只有三个去处：
#   * cp_harmonic / s_harmonic / phi_rrho / H_rrho → 四条解析曲线的残差基线 b(X)
#     （在标签上减，不在特征里）
#   * s_trans/s_rot/s_vib 等   → 报告里的解析参考与下游一致性检查
#   * 四模型对照的 L0 仿真器   → ablation.py
PHYSICS_FEATURES = [
    "theta_v1", "theta_v2", "theta_v3",     # 三个振动特征温度 θ=hcν/k
    "theta_v1_over_T", "theta_v2_over_T", "theta_v3_over_T",
    "theta_rot",                            # 转动特征温度
    "theta_rot_over_T",
    "n_vib_modes",                          # 3N-6 或 3N-5
    "is_linear",                            # 线性分子标记
    "n_heavy_atoms",                        # 非氢原子数
    "mass_center_ratio",                    # 中心原子质量 / 总质量
    "re_mean", "re_asymmetry",              # 平均键长 / 键长不对称度
    "de_in_kj",                             # 势阱深度 D_e / kJ·mol⁻¹
    "d0_in_kj",                             # 首键断裂能 D_0 / kJ·mol⁻¹
    "zpe_ev",                               # ΔZPE = D_e − D_0（≠ 分子零点能）/ eV
    "zpe_over_de",                          # ΔZPE / D_e（零点能差占势阱深度比）
    "de_over_theta_v1",                     # 势阱深度 / 振动量子（Morse 参数）
    "d0_over_theta_v1",                     # 同上，用 D_0
    "de_over_d0",                           # D_e / D_0（≈1 表示 ΔZPE 占比小）
    "ele_neg_mean", "ele_neg_range",        # 电负性均值 / 极差
    # —— 解析配分函数直接给出的热力学量（每行随温度变化）
    "s_trans", "s_rot", "s_vib",            # 三个自由度对熵的贡献
    "cp_trans", "cp_rot", "cp_vib",         # 三个自由度对 Cp 的贡献
    "s_harmonic", "cp_harmonic",            # 谐振子-刚性转子总近似
    "H_rrho", "phi_rrho",                   # 闭式 298 K 锚定焓增量与自由能函数
    "cp_anharm", "s_anharm",                # Morse 一阶非谐物理对照基线
    "H_anharm", "phi_anharm",
    "total_electrons", "is_odd_electron",   # 电子数奇偶与最小基态简并度下界（零泄漏）
    "g0_parity", "s_harmonic_parity", "phi_rrho_parity",
    "hvib_over_RT",                         # 振动能 / RT
    "ln_q_total",                           # ln(平动×转动×振动)
]

# ---------------------------------------------------------------------
# 电子态派生量（由 build_physics_features 从 Q_el / g0 算出）
#
# 关键物理判断：绝大多数三原子分子的第一激发态在 11000–30000 cm⁻¹，
# 6000 K 时 kT ≈ 4170 cm⁻¹ 根本打不开。实测 Q_el 在 100–6000 K 上几乎
# 恒等于 g0，所以这批数据携带的主要是 **g0（基态简并度）**：
#   - 给 lnQ 加常数 ln g0 → S 多出 R·ln g0（可到 19 J·mol⁻¹·K⁻¹）
#   - 一阶/二阶温度导为零 → 对 Cp 几乎不贡献
# 这与「能量零点 / 对称数 / 核自旋权重不改变 Cp」是同一条结论。
# 因此它们更适合做**分层、加权、L3 解析层**，而不是直接塞进 Cp 的特征里。
# ---------------------------------------------------------------------
ELECTRONIC_FEATURES = [
    "ln_q_el",          # ln Q_el(T)：lnQ 的电子分量（可解析求导）
    "q_el_excess",      # Q_el/g0 − 1：激发态相对基态的超出（≈0 表示没打开）
    "g0",               # 基态简并度（量子权重）
    "has_elec_exc",     # 该温度行是否有显著电子激发（q_el_excess > 阈值）
]

# 主线严守「仅光谱常数」口径：默认**不**把电子态派生量喂给模型，
# 保证与剔弱前的 61 维结果可比。打开开关即可做「引入电子态是否带来增量」
# 的消融；分层/加权/L3 解析层始终能读到这些列（它们来自 df，不是来自 X）。
INCLUDE_ELECTRONIC_FEATURES = False

# ---------------------------------------------------------------------
# 喂给模型的特征 = **只有原始光谱常数**
#
# 2026-11-25 的第二次口径收缩：解析配分函数派生的 36 列（θ_v/T、S_trans、
# cp_harmonic、ln_q_total …）不再进特征矩阵。理由有两条：
#
#   1. 目标就是「从光谱常数出发」的预测。派生量本身是解析模型的输出，
#      把它当特征等于让解析模型先答一遍，模型只学残差；
#   2. 描述符贡献分析（§15）在 61 维上不可解释：cp_harmonic 一列就吃掉
#      绝大部分置换重要性，原始常数的排名被压成噪声。
#
# 派生量本身**仍然保留**，但只作两种用途，都明确不是特征：
#   * 四条解析曲线的残差学习基线 b(X)（Cp/S/Φ/H−H 分别对应
#     cp_harmonic/s_harmonic/phi_rrho/H_rrho，见 RESIDUAL_BASELINE）：
#     b 由模型外部算、在标签上减；
#   * 四模型对照里的 L0 仿真器（ablation）与下游一致性检查。
#
# 最终数据表删除 WeX 后，特征矩阵为 23 维（22 个原始光谱/组成常数 + 温度）；
# PHYSICS_FEATURES 仍由 statistical_thermo.build_physics_features 逐行算出并留在清洗表里。
# ---------------------------------------------------------------------
EXCLUDE_ANALYTIC_FEATURES = True
# 温度坐标：自变量，不是解析派生量。没有它，「积分量」（H−H(T_r)）在只含
# 分子常数的矩阵里根本无法表达（实测 R² 0.004）。
#
# 只留 T 本身，**不留 ln T**：对轴对齐的树模型，ln T 上的任意分裂等价于 T 上
# 阈值取 exp(c) 的分裂 —— 严格零信息，只会多占一个 max_features 名额，并把
# 置换重要性稀释成两半（两列互为共线，打乱任一列都能从另一列还原）。
TEMPERATURE_COLUMNS = ["T/K"]
FEATURE_COLUMNS = list(RAW_SPECTRAL_COLUMNS) + TEMPERATURE_COLUMNS
# 只作基线、不作特征的解析列（白名单；trainer 会以"载体列"方式临时附加，
# 模型本身看不到它们，见 residual.attach_baseline）
BASELINE_COLUMNS = tuple(sorted(set(RESIDUAL_BASELINE.values())))

# ---------------------------------------------------------------------
# 描述符权重占比（weights 阶段）
#
# 对每个 (划分口径, 目标) 取该口径下的最优模型，在留出集上逐列置换，
# 量出「打乱这一列，R² 掉多少」；负值截断后归一化成占比，再画成柱状图。
# 只做这一件事 —— 不再造加权复合列，也不再二次训练。
# ---------------------------------------------------------------------
CONTRIB_REPEATS = 3            # 置换重复次数
CONTRIB_MAX_ROWS = 500         # 单次置换评估的行数上限（提速，仍够稳定）
CONTRIB_MIN_WEIGHT = 0.0       # 负贡献截断到 0 后再归一化

# 特征层次标签：作图时按层着色，便于读"哪一类描述符在起作用"
FEATURE_LAYER = {}
for _c in RAW_SPECTRAL_COLUMNS:
    FEATURE_LAYER[_c] = "光谱常数"
for _c in PHYSICS_FEATURES:
    FEATURE_LAYER[_c] = "物理派生量"
for _c in ELECTRONIC_FEATURES:
    FEATURE_LAYER[_c] = "电子态派生量"
for _c in TEMPERATURE_COLUMNS:
    FEATURE_LAYER[_c] = "温度坐标"

# 中文显示名（图例与特征重要性图用）
FEATURE_CN = {
    "De/eV": "势阱深度 $D_e$", "D0/eV": "首键断裂能 $D_0$",
    "Ves/cm^-1": "对称伸缩 $\\nu_1$",
    "Vea/cm^-1": "反对称伸缩 $\\nu_3$", "Veb/cm^-1": "弯曲 $\\nu_2$",
    "Be_A": "转动常数 $A$", "Be_B": "转动常数 $B$", "Be_C": "转动常数 $C$",
    "re1/ Å": "键长 $r_1$", "re2/ Å": "键长 $r_2$", "angle": "键角 $\\theta$",
    "M": "摩尔质量 $M$", "EleX": "电负性差 $\\Delta\\chi$",
    "number1": "原子序数 $Z_1$", "number2": "原子序数 $Z_2$", "number3": "原子序数 $Z_3$",
    "M1": "原子质量 $m_1$", "M2": "原子质量 $m_2$", "M3": "原子质量 $m_3$",
    "Ele1": "电负性 $\\chi_1$", "Ele2": "电负性 $\\chi_2$", "Ele3": "电负性 $\\chi_3$",
    "theta_v1": "$\\theta_{v1}$", "theta_v2": "$\\theta_{v2}$", "theta_v3": "$\\theta_{v3}$",
    "theta_v1_over_T": "$\\theta_{v1}/T$", "theta_v2_over_T": "$\\theta_{v2}/T$",
    "theta_v3_over_T": "$\\theta_{v3}/T$",
    "theta_rot": "$\\theta_{rot}$", "theta_rot_over_T": "$\\theta_{rot}/T$",
    "n_vib_modes": "振动模数", "is_linear": "线性标记",
    "n_heavy_atoms": "重原子数", "mass_center_ratio": "中心质量占比",
    "re_mean": "平均键长", "re_asymmetry": "键长不对称度",
    "de_in_kj": "$D_e$ / kJ·mol$^{-1}$", "de_over_theta_v1": "$D_e/\\theta_{v1}$",
    "d0_in_kj": "$D_0$ / kJ·mol$^{-1}$", "d0_over_theta_v1": "$D_0/\\theta_{v1}$",
    "zpe_ev": "零点能差 $\\Delta$ZPE", "zpe_over_de": "$\\Delta$ZPE$/D_e$",
    "de_over_d0": "$D_e/D_0$",
    "ele_neg_mean": "平均电负性", "ele_neg_range": "电负性极差",
    "s_trans": "$S_{trans}$", "s_rot": "$S_{rot}$", "s_vib": "$S_{vib}$",
    "cp_trans": "$C_{p,trans}$", "cp_rot": "$C_{p,rot}$", "cp_vib": "$C_{p,vib}$",
    "s_harmonic": "$S_{HO-RR}$", "cp_harmonic": "$C_{p,HO-RR}$",
    "hvib_over_RT": "$H_{vib}/RT$", "ln_q_total": "$\\ln Q$",
    "ln_q_el": "$\\ln Q_{el}$", "q_el_excess": "$Q_{el}/g_0-1$",
    "g0": "$g_0$", "has_elec_exc": "电子激发标记",
    "T/K": "温度 $T$", "ln_T": "$\\ln T$",
}

# =====================================================================
# 5. 模型
# =====================================================================
MODEL_ORDER = ["random_forest", "gradient_boosting", "gaussian_process",
               "xgboost", "neural_network"]

MODEL_CN = {
    "random_forest": "随机森林",
    "gradient_boosting": "梯度提升树",
    "gaussian_process": "高斯过程",
    "xgboost": "极端梯度提升",
    "neural_network": "神经网络",
}

MODEL_SHORT = {
    "random_forest": "RF", "gradient_boosting": "GBR",
    "gaussian_process": "GPR", "xgboost": "XGB", "neural_network": "NN",
}

# ---- 逐目标剔除的最弱模型 -------------------------------------------
# 判定口径：主口径（随机 8:2）与分组口径（整分子 5 折）的**并集**，
# 即只要在任一划分下垫底就剔除。复算见 tools/prune_weak_models.py。
#   gaussian_process：主口径 7/7 个目标 R² 最低；分组口径 H-H(Tr)/fH/fG/logKf
#     也垫底，且它是 O(n³) 里最慢的一个。
#   neural_network：与其它模型同口径评估，不再按目标剔除。
#     MLP 用 TransformedTargetRegressor(StandardScaler) 同时标准化 X 与 y，
#     整分子 5 折为 Cp 0.868±0.037、S 0.989±0.009、
#     -[G-H(Tr)]/T 0.958±0.051（seed=42，10127 行）；
#     因此只保留主口径/分组口径都垫底的 GPR。
#     这三个目标仍由验证集决定是否选中 NN，不保证进入 best_models。
# 剔除后这些组合不再进入训练、指标、图表、报告与 joblib；原始数值留在
# outputs/_pruned/<时间戳>/ 的归档副本里，可追溯但不参与任何出图。
PRUNED_MODELS = {
    "Cp": ("gaussian_process",),
    "S": ("gaussian_process",),
    "-[G-H(Tr)]/T": ("gaussian_process",),
    "H-H(Tr)": ("gaussian_process",),
    "fH": ("gaussian_process",),
    "fG": ("gaussian_process",),
    "logKf": ("gaussian_process",),
}

# 剔除理由（写进报告脚注，避免读者以为这些模型「没跑过」）
PRUNED_REASON = {
    "gaussian_process": "主口径 7/7 个目标 $R^2$ 最低，分组口径 4/7 垫底；"
                        "且为 O(n³) 最慢的一个",
}

MODEL_COLOR = {
    "random_forest": "#4E79A7",
    "gradient_boosting": "#59A14F",
    "gaussian_process": "#B07AA1",
    "xgboost": "#E15759",
    "neural_network": "#F28E2B",
}

# GPR 的精确推断是 O(n³)。新表 10127 行（折内训练约 8100 行）直接拟合会到
# 小时量级，因此 GPR 只在**训练行的随机子集**上拟合（上限 GPR_FIT_CAP），
# 预测仍覆盖全部测试行。2500 行时单次约 13 s、Cp 的 R² 从 1200 行的 0.72
# 提到 0.85；再往上时间涨 8 倍而 R² 只多 0.03，不划算。
# 这不是"偷偷降采样"：报告与图注里会把 n_fit 标出来，跨模型比较时以
# R²/RMSE 为准，不把 GPR 的分数与树模型当作同精度产物。
GPR_FIT_CAP = 2500

# =====================================================================
# 6. 划分与评估
# =====================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 行级随机划分的测试比例（插值口径）
N_REPEATS = 5             # 重复随机划分次数，用于给出均值±SD
N_FOLDS_GROUP = 5         # 分子分组交叉验证折数（对照口径）
TEMP_HOLDOUT = (2000.0, 3000.0)  # 可选复核：区间内测试、两侧训练（宽间隔插值）
TEMP_TRAIN_MAX = 2000.0   # 可选复核：≤ 该温度训练，> 该温度测试（真外推）

# 三段划分（本工程新的主评估口径）
MOLECULE_SPLIT = (0.70, 0.15, 0.15)  # 整分子 train / val / test 比例
TEMP3_TRAIN_MAX = 3000.0             # < 3000 K 训练
TEMP3_VAL_MAX = 5000.0               # [3000, 5000) K 验证；≥ 5000 K 测试
TUNE_MAX_TRIALS = 30                 # 每个 (模型, 目标) 的随机搜索候选组数（对齐 M9：≥30 组）
TUNE_SCORE = "rmse"                 # 验证集选参指标：rmse 越小越好
GROUP_SHUFFLE = True      # 分组前是否按种子打乱分子顺序（见 data_splitter 注释）

# 评估指标里 MAPE 只在真值不过零时有意义
ZERO_CROSSING_TARGETS = {t for t, m in TARGETS.items() if m["crosses_zero"]}

# 温度曲线图挑选的展示分子（覆盖线性/非线性、轻/重、有机/无机）
TEMP_CURVE_MOLECULES = ["CO2", "H2O", "SO2", "OCS"]

# =====================================================================
# 7. 下游一等评估（"离线指标 ≠ 下游表现"）
# =====================================================================
# 逐点 R²/RMSE 只衡量"每个温度点单独准不准"。A 论文 Table 2 的教训是：
# 力/应力 MAE 更低，MD 密度却差 15 倍。热力学的下游表现是**整条曲线**
# 及其导数/积分关系，所以下面这些量与 R² 并列，同为一级指标。
LOW_T_MAX = 600.0            # 低温陡升/振动解冻段上限 / K
HIGH_T_MIN = 3000.0          # 高温段下限 / K（电子激发、非谐显著）
CURVE_MIN_POINTS = 8         # 一条曲线至少这么多点才算可评估
INFLECTION_METHOD = "max_slope"   # 低温拐点 = dCp/dT 最大处
# Cp 单调性容差：相邻温度点下降超过它就判为违反（J/(mol·K)）
MONOTONIC_TOL = 0.05
# 热力学闭合的容差（用于 verdict，不是删除数据）
CONSISTENCY_TOL = 1.0        # J·mol⁻¹·K⁻¹ / kJ·mol⁻¹ 量级

# =====================================================================
# 8. 按物理机制分层的评估子集
# =====================================================================
# Shomate 拟合中低温陡升段误差最大的一批（OAlH 以 HAlO 名称出现）。
# 同时提供"按数据自动挑 Top-N"的口径，见 strata.low_temp_steep_set。
STEEP_MOLECULES = ("HAlO", "CF2", "CHCl", "FeF2", "O3")
STEEP_TOP_N = 12
# 金属元素集合（按元素符号判定；B / Si 视为类金属，不计入）
METAL_ELEMENTS = frozenset({
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn",
    "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Cs", "Ba", "La", "Ce",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
})
# 适用域留出：按元素组成留一族分子。这些元素在数据里出现频次适中，
# 单独留出能检验"没见过该元素的分子时模型会不会崩"（MACE-OFF/Si 的类比）。
ELEMENT_HOLDOUT_ELEMENTS = ("Al", "Fe", "Cl", "F", "S", "Si", "N", "O")

# =====================================================================
# 9. 安全区加权损失
# =====================================================================
# B 论文用 WMAE 给结焦关键段加权。这里平移到 Cp(T)：中温平坦段点数多、
# 均匀 MSE 被它主导，低温解冻区与高温段的物理信息被稀释。
# 代价是整体 MAE 会变差 —— 所以关键段必须回**原始量纲**单独报（见
# downstream_eval 的 low/high 分段 RMSE），不能只看归一化总指标。
WEIGHT_BASE = 1.0
WEIGHT_LOW_T = 2.5           # T ≤ LOW_T_MAX 的权重
WEIGHT_HIGH_T = 2.0          # T ≥ HIGH_T_MIN 的权重
WEIGHT_ELEC_EXC = 3.0        # q_el_excess 显著（真有电子激发打开）的行
WEIGHT_ELEC_EXC_MIN = 1e-3   # "显著"的阈值

# =====================================================================
# 10. 四模型对照实验（L0 当仿真器）
# =====================================================================
# 把 L0 解析式当低保真仿真器生成 cp_l0(T)，四条知识注入路线同台：
#   direct    直接回归        y = f(X)                 逐点
#   residual  减基线          y = cp_l0 + g(X)         逐点（标签层，路径 A）
#   lnq_head  可微 lnQ 层     预测 lnQ 基函数系数 → 解析求导得 Cp（输出层，路径 C）
#   both      两者全加        以 lnQ 层输出为新基线，再学逐点 delta
# 统一树模型、统一 GroupKFold、统一报曲线/低温段/高温段 RMSE + dCp/dT 违反比例。
ABLATION_MODES = ("direct", "residual", "lnq_head", "both")
ABLATION_ESTIMATOR = "random_forest"   # 统一超参（model_zoo.make）
ABLATION_FOLDS = 5
# 可微 lnQ 层：u = ln(T/T0)，φ_k(u)=u^k，K 阶修正。
# 全部热力学量对系数 a_k **线性且解析闭合**：
#   Cp 修正 = R Σ a_k [k u^{k-1} + k(k-1) u^{k-2}]
#   S  修正 = R Σ a_k [u^k + k u^{k-1}]
#   H  修正 = R T Σ k a_k u^{k-1}
#   G = H − TS 自动闭合 → 热力学恒等式硬编码在输出层
LNQ_BASIS_K = 4
LNQ_T0 = 1000.0              # 基函数居中温度 / K
LNQ_RIDGE = 1e-3             # 逐分子最小二乘的岭正则（防病态）
# lnq_head 的 per-molecule 系数回归器默认只用光谱常数/物理派生常数，
# **不含 g0**。这是一个刻意保留的局限：a_0（S 的常数偏移）恰好对应
# R·ln g0，模型看不到 g0 就学不到它 → S 会留系统性偏差。打开开关即可
# 做「引入电子态本体量是否修复 S」的消融，正好用上电子态列（若主表提供）。
ABLATION_LNQ_INCLUDE_G0 = False
# 两阶段预训练默认**不启用**：只在需要正面写"预训练是否带来增量"对照时开。
ABLATION_ENABLE_PRETRAIN = False
# 交叉拟合折数：M4（both）训练 delta 时需要 OOF 的 lnQ 基线，
# 直接用 in-sample 系数会把标签泄漏进基线。
ABLATION_CROSSFIT_FOLDS = 3

# =====================================================================
# 11. 因果模块（不变性证据 + 物理 SCM 反事实）
# =====================================================================
# 产物单独落 ``outputs_split3/causal/``：只读已落盘的划分索引、最优模型与
# SHAP 长表，**不重训、不覆盖任何已有 CSV/图/指标**（见 tools/causal_baseline_hashes.py）。
#
# 措辞纪律（写论文时照抄这里的口径）：
#   * 任务 A 只产出「不变性证据 / 非不变性证据」，不产出「已识别的因果效应」；
#     在整分子留出/整温区留出下稳定的条件关系，是**预测可迁移**的证据，不是
#     干预效应。invariant_driver 里的 driver 指"不变条件关系中的自变量"，
#     不等于"已识别的因"。
#   * 任务 B 在**声明的识别假设**下给出结构干预反事实（do 效应），假设三条
#     写在报告的固定段落里，任何引用该数字的句子都必须带上假设边界。
CAUSAL_DIR = OUT_SPLIT3 / "causal"
CAUSAL_MANIFEST_DIR = CAUSAL_DIR / "_manifest"

# ---- 11a. 任务 A：不变特征选择 -----------------------------------------
# 度量：单变量线性条件模型 y = α + β·x 分别在训练段/测试段各估一次，
#       Δβ = |β_test − β_train| / max(|β_train|, ε)。
#       不变 ⇔ 分子聚类 bootstrap 的 90% 区间上限 < CAUSAL_THRESHOLD。
CAUSAL_THRESHOLD = 0.25          # 不变性阈值（可改；改后整条流水线自动跟随）
CAUSAL_BOOT = 1000               # 分子聚类 bootstrap 次数
CAUSAL_CI_LEVEL = 90.0           # 区间置信水平（百分位法，双侧各 5%）
CAUSAL_SEED = RANDOM_STATE       # 统一种子；每个 (target,feature) 派生子种子
CAUSAL_EPS = 1e-8                # Δβ 分母保护 / "标准差为 0"判据
CAUSAL_MIN_SAMPLES = 30          # 单段最少样本数，低于则 role=weak
CAUSAL_WEAK_R2 = 0.02            # 两段 R² 都低于此值 → 线性条件模型没有解释力
# 偏相关（"代理 vs 驱动"判别用）：控制 T 与 M，特征自身从控制集中剔除，
# 因为"控制自己"会让偏相关退化为 0/0。
CAUSAL_PARTIAL_CONTROLS = ("T/K", "M")
CAUSAL_PARTIAL_MIN_ABS = 0.05    # |r_test| 低于此值不算"符号反转"，只算关联消失
CAUSAL_PARTIAL_HALVE = 0.5       # |r_test| < 该比例 × |r_train| 视为关联衰减
# 偏相关的温度带版本（回应"高温段是否翻转"这一问法）。左闭右开。
CAUSAL_BAND_LOW = (0.0, 1000.0)          # 低温带 / K
CAUSAL_BAND_HIGH = (4000.0, 1e9)         # 高温带 / K
# 吸收检验的控制集：T、M 之外的**物理常数**。若控制住它们后偏相关大幅衰减，
# 说明该描述符的信息可以被物理常数解释 —— 它是代理，不是独立通道。
# 注意这是条件化（post-treatment conditioning），只作描述性证据。
CAUSAL_ABSORB_CONTROLS = ("De/eV", "D0/eV", "Ves/cm^-1", "Vea/cm^-1",
                          "Veb/cm^-1", "Be_A", "Be_B", "Be_C",
                          "re1/ Å", "re2/ Å", "angle")
CAUSAL_HEAT_VMAX = 1.0           # 热图色阶上限；Δβ 超过上限的格子按上限着色并加点
CAUSAL_ROLES = ("invariant_driver", "stable_proxy_non_causal",
                "unstable_proxy", "weak")

# ---- 11b. 任务 B：物理 SCM 反事实 ---------------------------------------
# SCM 定义：y = b(x) + g(x)，b 为 statistical_thermo 的 RRHO 解析基线
# （cp_harmonic），g 为已落盘最优模型学到的残差（joblib 读取，不重训）。
# 干预：x_cf 只把 ν₁ 改为 ν₁·(1+δ)，其余变量不变。
CAUSAL_CF_TARGET = "Cp"
CAUSAL_CF_DELTAS = (-0.10, 0.10)        # 主表 ±10%（384 行 = 3 分子 × 64 T × 2 δ）
CAUSAL_CF_DELTAS_EXTRA = (-0.05, 0.05)  # 稳健性 ±5%，只出曲线，不进主表
CAUSAL_CF_MOLECULES = ("BaBr2", "MoBr2", "BO2")   # 建议分子；缺 SHAP 行则顺位替补
CAUSAL_CF_INTERVENE = "Ves/cm^-1"       # ν₁ 列名
CAUSAL_CF_ADD_TOL = 1e-6                # 加性校验容差 |Δb+Δg−CE|
CAUSAL_CF_RANK_FEATURES = list(FEATURE_COLUMNS)   # rank_cf 在 23 个特征上排名
CAUSAL_SHAP_FEATURE = "Ves/cm^-1"       # 与 SHAP 并列对照的特征

# ======================================================================
# 稳健性审计（P0/P1，stage=causal_robustness）
# ======================================================================
# 只读上面已落盘的 causal 产物与模型，写到 ``outputs_split3/causal/robustness/``；
# 不改动任何既有 CSV/图/指标。
CAUSAL_ROBUST_DIR = CAUSAL_DIR / "robustness"
CAUSAL_ROBUST_TARGET = "Cp"      # 反事实类审计的目标

# ---- 2.1 干预分型 -----------------------------------------------------
# 离散/序数列：只允许"换元素/换同位素"式的 do，★不做百分比缩放★。
CAUSAL_CF_DISCRETE = ("Ele1", "Ele2", "Ele3", "EleX",
                      "number1", "number2", "number3", "M1", "M2", "M3")
# 结构活跃（连续且进入 RRHO 结构 b 的自变量）的白名单，用于合法排名；
# 由 causal_robustness 的数值探针复核，不一致会在 report 里告警。
CAUSAL_CF_VALID_TARGETS = {
    "Cp": ("Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "T/K"),
    "S": ("Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "Be_A", "Be_B", "Be_C", "M", "T/K"),
    "-[G-H(Tr)]/T": ("Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "Be_A", "Be_B", "Be_C", "M", "T/K"),
    "H-H(Tr)": ("Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "T/K"),
}
CAUSAL_PROBE_REL = 1e-2          # 数值探针：连续列 ×(1+1%)
CAUSAL_STRUCT_TOL = 1e-12        # |Δb| 相对容差，超过才算"结构活跃"

# ---- 2.2 梯度归因（补 SHAP 稀疏） ------------------------------------
CAUSAL_GRAD_EPS = 1e-3           # 中心差分相对步长
CAUSAL_GRAD_FLAT_TOL = 1e-6      # |∂ŷ/∂x_j|·σ_j 小于此值 → 视为模型平坦区
CAUSAL_GRAD_MIN_PAIRS = 8        # SHAP↔梯度配对的最少点数

# ---- 2.3 δ 扫描 / 支撑域 ---------------------------------------------
CAUSAL_CF_DELTA_SCAN = (-0.20, -0.15, -0.10, -0.05, -0.02,
                        0.02, 0.05, 0.10, 0.15, 0.20)
CAUSAL_DELTA_LINEAR_R2 = 0.98    # 线性度门槛：R² ≥ 该值才允许"比例外推"
CAUSAL_SUPPORT_Q = (5.0, 95.0)   # ν₁ 观测支撑域分位

# ---- 2.4 阈值校准 -----------------------------------------------------
CAUSAL_THRESHOLD_GRID = (0.05, 0.10, 0.15, 0.20, 0.25,
                         0.30, 0.35, 0.40, 0.50)
CAUSAL_TOST_ALPHA = 0.10         # 90% 区间 ↔ 单侧 5%，明写为 TOST

# ---- 3.1 wild cluster bootstrap-t（Webb 6 点权重） -------------------
CAUSAL_WILD_B = 2000
CAUSAL_POWER_K = (12, 24, 40, 65, 100)
CAUSAL_POWER_REPS = 200
CAUSAL_POWER_ALT = 0.15          # 备择假设下的真实 Δβ
CAUSAL_POWER_LEVEL = 0.80

# ---- 3.2 Δg 不确定性 / 平坦残差 / 模型集合 ---------------------------
CAUSAL_DG_GRID = (0.5, 1.0, 2.0)      # Δg 灵敏度倍数 k
CAUSAL_FLAT_TOL = 1e-9                # sd_T(ĝ) ≤ 该值 → flat_residual
CAUSAL_ENSEMBLE_MODELS = ("random_forest", "gradient_boosting", "xgboost")

# ---- 3.3 混杂敏感性（E-value 类比） ----------------------------------
CAUSAL_ECONF_FACTOR_MIN = 2.0    # R=阈值/CI上限 低于该值视为"容易被推翻"

__all__ = [n for n in dir() if n.isupper()] + ["TARGETS", "TARGET_ORDER",
                                               "MODEL_CN", "MODEL_SHORT",
                                               "MODEL_COLOR", "FEATURE_CN",
                                               "FEATURE_LAYER"]
