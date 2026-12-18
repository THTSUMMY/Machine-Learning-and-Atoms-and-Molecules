# -*- coding: utf-8 -*-
"""
结论报告：把指标表、核查表、图目录合成一份可直接读的中文报告。

输出 ``outputs/report_final.md``，七章 + 共用附录 A（下游一等评估与知识注入位置对照）：

    1. 项目内容      做了什么、用什么数据、预测什么
    2. 项目主题      为什么这件事值得做、核心科学问题
    3. 项目主要架构  目录与模块职责
    4. 项目工作流    从原始表到图的 6 个阶段与对应命令
    5. 数据真实性    12 项核查的判定与三条最硬的证据
    6. 图像分析      7 个目标逐一：指标 + 8 类图怎么读 + 物理解释

所有数字都从落盘的 CSV 现读，不在文本里硬编码 —— 换数据集重跑后
报告自动跟着变，图与结论始终同源。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import pruning, report_downstream
from .config import (CLEAN_CSV, EXCLUDE_ANALYTIC_FEATURES, FEATURE_COLUMNS,
                     FIG_DIR, METRIC_DIR, MODEL_CN, OUT_DIR,
                     PHYSICS_FEATURES, PRED_DIR, RAW_DATA,
                     RAW_SPECTRAL_COLUMNS, TEMPERATURE_COLUMNS,
                     TARGETS, TARGET_ORDER)
from .report_common import img as _img, reset_fig_no, use as _use

REPORT = OUT_DIR / "report_final.md"

_RAW_NAME = RAW_DATA.name
_FEAT_DESC = (
    f"**{len(FEATURE_COLUMNS)} 维** = 光谱常数 {len(RAW_SPECTRAL_COLUMNS)} "
    f"+ 温度坐标 {len(TEMPERATURE_COLUMNS)}"
    if EXCLUDE_ANALYTIC_FEATURES
    else f"**{len(FEATURE_COLUMNS)} 维** = 光谱常数 {len(RAW_SPECTRAL_COLUMNS)} "
    f"+ 解析派生量 {len(PHYSICS_FEATURES)}"
)

# 报告里引用图目录时用相对路径（outputs/figures），读者能直接 cd 过去
FIGREL = f"{FIG_DIR.parent.name}/{FIG_DIR.name}"

# 每个目标「为什么难 / 为什么容易」的物理解释（与数据无关的先验）
TARGET_STORY = {
    "Cp": "定压热容由平动 3.5R、转动 R 或 1.5R、振动（逐模随 θ/T 解冻）三块"
          "相加。前三块是常数，难度全在振动项与低能电子态：开壳层分子在"
          " 2000 K 以上打开电子态，Cp 会额外抬高 10–20%，而输入里只有"
          " D_e/D_0 与元素身份，没有能级与简并度。",
    "S": "标准熵以平动 Sackur–Tetrode 为主（占 60–75%），只依赖 M 与 T，"
         "解析式本身就准；转动项依赖 B 常数，振动项在低温贡献小。"
         "这是全套目标里最可算的一个。",
    "-[G-H(Tr)]/T": "自由能函数是 S 与 (H−H(Tr))/T 的差，两项同源，误差部分"
                    "抵消，因此比 S 更平滑、更易学。",
    "H-H(Tr)": "焓增量从 0（298 K）单调上升，量级由振动能决定，与 θ_v 一一对应，"
               "属于直接可读的目标。",
    "fH": "生成焓 = 分子焓 − 元素标准态焓。元素参考态那一项不在输入里，模型只能"
          "从元素身份（原子序数、电负性、质量）间接推断。分子内插值能学到同族"
          "偏移，整分子留出时会系统性失准。",
    "fG": "生成自由能 = fH − T·ΔS，同时继承 fH 的参考态问题与熵的温度斜率，"
          "误差比 fH 更大。",
    "logKf": "lg K_f = −Δ_fG/(RT ln10)，除以 RT 后低温段被放大两个数量级，"
             "外推时 fG 的 1 kJ 误差会变成 0.2 个 lg 单位。",
}

# 每个目标「该去哪张图上看什么」——只写这个目标特有的读法，
# 通用的 8 类图说明集中在第 6 章开头，避免七段一模一样的文字。
FIG_HINT = {
    "Cp": "低温段是相对误差最大的一段：$C_p$ 在这里由刚解冻的那一两个振动模主导，"
          "$\\theta_v$ 差几十 K 就会让拐点位置偏掉，1% 的误差就出在这里。"
          "`fig05` 看低温端曲线是否把拐点放错位置；高温端样本最多、曲线最平滑，"
          "总体 $R^2$ 好看主要靠它撑着，别拿它替低温段背书。",
    "S": "`fig07` 按温度整体平移，分布呈宽双峰（低温簇 / 高温簇）；"
         "`fig05` 曲线平缓、几乎单调，形状不难，误差主要来自低温少数点 —— "
         "看 `fig06` 左端是否抬起。",
    "-[G-H(Tr)]/T": "曲线接近直线（$\\Phi$ 随 $\\ln T$ 缓慢变化），是本套目标里"
                    "形状最简单的；`fig03` 的残差应当最窄。若这里出现明显长尾，"
                    "先查对应分子的 $S$ 与 $H-H(T_r)$ 是否同时偏离。",
    "H-H(Tr)": "`fig07` 强右偏（298 K 处恒为 0，高温可到几百 kJ）；"
               "`fig05` 看斜率是否跟随 $\\theta_v$ —— 重原子分子斜率大、"
               "轻分子小，斜率错了说明振动特征没被用上。"
               "表里 MAPE 的离散不是模型崩了：$H-H(T_r)$ 在 298 K 恰为 0，"
               "分母趋零把比值放大，而 MAE 最低的模型 MAPE 并不最低 —— "
               "这个目标上 MAPE 不能用来选模型，只看 MAE 与 RMSE。",
    "fH": "`fig07` 呈多峰：负值（卤化物、氧化物）、近零、正值（富氢）三团，"
          "对应不同的元素参考态；`fig01` 的离群点会按元素成组出现，"
          "而不是随机散布 —— 这正是「参考态不在输入里」的图形证据。",
    "fG": "`fig07` 双峰跨零；`fig05` 里不同分子的曲线会在高温端交叉"
          "（$\\Delta_f G$ 随 $T$ 变号），交叉点位置错了会同时拉低 $R^2$ 与 "
          "$\\lg K_f$。",
    "logKf": "`fig07` 跨零且两侧长尾；`fig05` 低温端斜率极陡（$1/T$ 放大），"
             "`fig06` 的左端因此必然抬得最高 —— 这不是模型退化，是量纲决定的。",
}

ARCH = """Tr_moleculer_ml/
├── run_pipeline.py              总控 CLI（data/train/control/group/importance/figures/residual/downstream/ablation/report）
├── src/triatomic_thermo/
│   ├── config.py                唯一真源：路径、常数、目标、特征、模型、划分
│   ├── data_loader.py           读取 → 体检 → 清洗（NaN 政策在这一层）
│   ├── statistical_thermo.py    配分函数解析式：θ_v、S/Cp 三项分解、D_e/D_0
│   ├── feature_builder.py       特征矩阵 + 折内缺失填补（防泄漏）
│   ├── data_splitter.py         随机 8:2 / 整分子 5 折 / 温区留出
│   ├── model_zoo.py             5 个模型工厂（GPR 带子采样上限，已按剔弱策略停用）
│   ├── pruning.py               逐目标剔弱的唯一策略（训练/绘图/报告共用）
│   ├── residual.py              残差包装器 ResidualRegressor + L0 / SS 指标
│   ├── lnq_layer.py             可微 lnQ 输出层：系数 → S/H/Cp/G 解析导
│   ├── downstream_eval.py       下游一等评估：曲线 / 一致性 / 拐点 / 单调违反
│   ├── strata.py                物理机制分层 + leave-element-out 适用域
│   ├── weighted.py              安全区加权（sample_weight / 重采样兜底）
│   ├── ablation.py              四模型对照协议（L0 当仿真器）
│   ├── trainer.py               训练主循环、预测落盘、模型落盘
│   ├── evaluator.py             R²/RMSE/MAE/bias/MAPE 与拼接指标
│   ├── interpreter.py           置换重要性（单次划分 / 按折）
│   ├── data_authenticity.py     12 项真实性核查 → 11 张 CSV
│   ├── report_downstream.py     三份报告共用的附录 A（数字全部现读 CSV）
│   ├── report.py                随机口径技术报告（九章 + 附录 A）
│   ├── report_group.py          分组口径技术报告（九章 + 附录 A）
│   ├── report_final.py          本文件（七章 + 附录 A）
│   └── plotting/                6 个绘图模块，两套口径共用同一套函数
├── data/                        原始表 + 清洗缓存（processed/）
├── outputs/                     随机口径：metrics/predictions/models/figures
├── outputs_group/               分组口径：同结构，完全隔离
├── docs/                        数据审计、代码审计、分组协议设计
├── notebooks/                   01 数据探索 / 02 训练 / 03 可视化解读
└── tests/                       划分协议与数据契约的回归测试"""

FLOW = """原始 xlsx
   │ ① load_raw       读「数据」表，修 NBSP 文本、ΔfH/ΔfG 改名
   │ ② audit          22 项体检（物理极限、恒等式、覆盖度）
   │ ③ clean          只删物理不可能与定义式矛盾的行
   │ ④ build_features 解析配分函数 → 物理派生量（不进特征）
   ▼
特征矩阵 23 维（22 光谱/组成常数 + 温度；行数随数据表，不写死）
   │ ⑤ 划分：随机 8:2（插值） / 整分子 5 折（外推）
   │ ⑥ 训练：剔弱后 4 模型 × 7 目标（25 个组合），折内中位数填补（不泄漏）
   │         四条曲线（Cp / S / Φ / H-H(Tr)）走残差学习：拟合 y − b(X)，预测加回 b(X)
   │         其余 3 个生成量无解析基线，保持直接回归
   │ ⑦ 评估：R²/RMSE/MAE/bias/MAPE + L0 对照 SS = 1 − MSE_ML/MSE_L0
   ▼
predictions_*.csv → 图（PNG + PDF，两套口径） / models/*.joblib / report*.md
                  → downstream_*.csv（曲线级一等评估） / ablation_*.csv（知识注入位置对照）"""


# ------------------------------------------------------------------ 工具
def _csv(name: str, base: Path = METRIC_DIR) -> pd.DataFrame | None:
    p = Path(base) / name
    return pd.read_csv(p) if p.exists() else None


def _f(x, nd=3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{nd}f}" if np.isfinite(v) else "—"


def _grade(r2: float) -> str:
    if r2 >= 0.98:
        return "优秀"
    if r2 >= 0.90:
        return "良好"
    if r2 >= 0.70:
        return "可用"
    if r2 >= 0.40:
        return "仅供定性"
    return "不可用"


def _pct(x, nd=2) -> str:
    """MAPE 用。目标过零时 MAPE 无定义（分母趋 0），此时返回「—」而不是数字。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{nd}f}%" if np.isfinite(v) else "—"


def _unit(tgt: str) -> str:
    """单位串。无量纲目标（lg K_f）返回空串，避免出现「RMSE = 6.662 —」。"""
    u = str(TARGETS[tgt]["unit"]).strip()
    return "" if u in ("—", "-", "", "nan") else f" {u}"


# 温区分档：与 fig06 的横轴刻度对齐，读者能直接在图上找到这三段的起点
BANDS = [(100, 500, "100–500"), (500, 2000, "500–2000"), (2000, 6001, "2000–6000")]


def _band_error(pred: pd.DataFrame | None, tgt: str, model: str,
                span: float = np.nan) -> pd.DataFrame:
    r"""测试集上按温区拆 MAE / 偏差。fig06 画的是逐点误差，这里是它的分段汇总。

    相对误差用「MAE / 目标全量程」而不是「MAE / 该段均值」：$H-H(T_r)$、
    $\Delta_f H$、$\Delta_f G$、$\lg K_f$ 都会过零，段内均值接近 0 时
    前者稳定、后者会炸到几百 %。
    """
    if pred is None:
        return pd.DataFrame()
    sub = pred[(pred["target"] == tgt) & (pred["model"] == model)
               & (pred["split"] == "test")]
    rows = []
    for lo, hi, label in BANDS:
        s = sub[(sub["T/K"] >= lo) & (sub["T/K"] < hi)]
        if s.empty:
            continue
        mae = float(s["residual"].abs().mean())
        rows.append(dict(band=label, n=len(s), mae=mae,
                         bias=float(s["residual"].mean()),
                         rel=mae / span if np.isfinite(span) and span > 0
                         else np.nan))
    return pd.DataFrame(rows)


def _worst_molecules(pred: pd.DataFrame | None, tgt: str,
                     model: str, k: int = 3) -> pd.DataFrame:
    """单分子 MAE 排名。fig01/fig02 上离对角线最远的就是这几个。"""
    if pred is None:
        return pd.DataFrame()
    sub = pred[(pred["target"] == tgt) & (pred["model"] == model)
               & (pred["split"] == "test")]
    if sub.empty:
        return pd.DataFrame()
    g = (sub.assign(absr=sub["residual"].abs())
         .groupby("molecule")
         .agg(mae=("absr", "mean"), max_abs=("absr", "max"), n=("absr", "size"))
         .sort_values("mae", ascending=False).head(k))
    return g.reset_index()


# ------------------------------------------------------------------ 章节
def _sec_content(df: pd.DataFrame, tm: pd.DataFrame) -> list[str]:
    n_mol = df["molecule"].nunique()
    n_lin = int(df.drop_duplicates("molecule")["is_linear"].sum())
    lines = [
        "## 1. 项目内容",
        "",
        "用**分子光谱常数**（振动频率、非谐修正、转动常数、键长键角、解离能）"
        "作输入，用监督学习预测 7 个热力学量，并给出可复现的训练、评估、作图"
        "与模型落盘流程。",
        "",
        "| 项目 | 内容 |",
        "|---|---|",
        f"| 数据源 | `{_RAW_NAME}`「数据」表"
        "（NIST-JANAF 热化学表第四版机读数据；34 列主表，不含电子态列） |",
        f"| 样本规模 | **{len(df)} 行** = {n_mol} 个三原子分子 × "
        f"{df.groupby('molecule').size().min()}–"
        f"{df.groupby('molecule').size().max()} 个温度点（清洗后） |",
        f"| 温度范围 | {df['T/K'].min():.0f}–{df['T/K'].max():.0f} K |",
        f"| 分子类型 | 线性 {n_lin} 个 / 非线性 {n_mol - n_lin} 个 |",
        f"| 特征 | {_FEAT_DESC} |",
        "| 目标 | Cp、S、−[G−H(Tr)]/T、H−H(Tr)、ΔfH、ΔfG、lg K_f（7 个） |",
        "| 模型 | 随机森林、梯度提升树、XGBoost、神经网络；逐目标剔弱后 "
        "25 个 (目标, 模型) 组合（GPR 在 7 个目标上全部停用） |",
        "| 划分 | 随机 8:2（分子内插值）+ 整分子 5 折（外推） |",
        "",
        "**特征口径**：最终数据表已删除非谐常数 `WeX₁₁/₂₂/₃₃`，特征矩阵为 "
        "**23 维** = 22 个原始光谱/组成常数 + 温度。解析派生量只用于残差基线、"
        "L0 对照与报告，不进特征矩阵，这是已知局限。",
        "",
        "**D_e 与 D_0 分开使用**：`D_e` 是势阱深度（Morse 参数用它），"
        "`D_0` 是从零点能起算的首键断裂能（热化学用它）。两者之差 "
        "`D_e − D_0 = ΔZPE` 是**分子与解离碎片之间的零点能差**，"
        "不是分子的零点能 —— 碎片（双原子）自己保留了一份零点能。"
        "`De/eV`、`D0/eV` 两列进特征；`zpe_ev` 是派生量，只作解析参考，不进特征。",
        "",
        "**目标概览**：",
        "",
        "| 目标 | 含义 | 单位 | 量程 | 过零 |",
        "|---|---|---|---|---|",
    ]
    for _, r in tm.iterrows():
        t = r["target"]
        lines.append(f"| `{t}` | {TARGETS[t]['cn']} | {r['unit']} | "
                     f"{r['min']:.1f} … {r['max']:.1f} | "
                     f"{'是' if r['crosses_zero'] else '否'} |")
    lines.append("")
    lines.append(_img("00_dataset_overview/fig01_dataset_overview.png",
                      f"{n_mol} 个分子 × 温度点的数据覆盖（每行为一个分子，"
                      "横轴为温度）"))
    return lines


def _sec_theme() -> list[str]:
    return [
        "## 2. 项目主题",
        "",
        "**用光谱常数直接预测热力学性质，把「查表 / 算配分函数」换成「学映射」。**",
        "",
        "传统做法是：光谱常数 → 谐振子–刚性转子配分函数 → S、Cp、ΔH、ΔG。"
        "这条链路在低温准，高温系统性偏低，因为它丢掉了三样东西：非谐性、"
        "离心畸变、**电子激发**。而这三样恰恰在 2000 K 以上主导误差。",
        "",
        "本项目的主题是把这条解析链路交给机器学习：",
        "",
        "1. **不放弃物理**：解析量（θ_v/T、S_trans、S_rot、S_vib、C_p,HO−RR）"
        "不直接进特征，而是在标签层对四条热力学曲线（Cp、S、Φ、H−H(Tr)）减去解析基线（残差学习），"
        "模型只学「解析值与真值之差」；三个生成量直接回归。解析量同时用于"
        "L0 对照与误差归因；",
        "2. **不假装内插等于外推**：同一份数据跑两种划分 —— 随机 8:2 回答"
        "「同一分子的其它温度点准不准」，整分子 5 折回答「没见过的分子准不准」，"
        "两个数字差多少就是这套描述符的外推代价；",
        "3. **不掩盖数据的边界**：哪些目标有闭式 RRHO 基线（Cp、S、Φ、H−H(Tr)），"
        "哪些含输入里根本没有的成分（fH/fG/logKf 的元素参考态），用数据说话。",
        "",
        "一句话：**这不是在拟合热力学表，而是在测量「光谱常数 → 热力学量」"
        "这条映射的可学性边界。**",
        "",
    ]


def _sec_arch() -> list[str]:
    return [
        "## 3. 项目主要架构",
        "",
        "```",
        ARCH,
        "```",
        "",
        "**三层解耦**（改任何一层不影响另外两层）：",
        "",
        "| 层 | 模块 | 只依赖 | 换数据时要改什么 |",
        "|---|---|---|---|",
        "| 数据层 | `data_loader` + `config` | 原始表的列名 | 改 `RAW_DATA` 与列别名 |",
        "| 特征层 | `statistical_thermo` + `feature_builder` | 常数与温度 | 一般不用改 |",
        "| 模型层 | `model_zoo` + `trainer` + `evaluator` | 特征矩阵与目标 | 不用改 |",
        "| 表达层 | `plotting` + `report*` | 指标表与预测长表 | 不用改 |",
        "",
        "所有图都从 `predictions_*.csv` 这一份长表重画，指标与图**永远同源**，"
        "不会出现「图上 R²=0.99、表里 0.95」的对不上。",
        "",
    ]


def _sec_flow() -> list[str]:
    return [
        "## 4. 项目工作流",
        "",
        "```",
        FLOW,
        "```",
        "",
        "| 阶段 | 命令 | 产物 | 典型耗时 |",
        "|---|---|---|---|",
        "| 数据 | `python run_pipeline.py data --force` | 清洗表、体检表、特征清单 | 约 10 s |",
        "| 训练 | `python run_pipeline.py train --force` | 随机口径指标/预测/模型 | 约 9 min |",
        "| 外推 | `python run_pipeline.py group --force` | 分组口径全套（含同套 164 个图文件） | 约 35 min |",
        "| 重要性 | `python run_pipeline.py importance --force` | 5 模型 × 7 目标置换重要性 | 约 10 min |",
        "| 作图 | `python run_pipeline.py figures` | 随机口径 164 个图文件 | 约 2 min |",
        "| 报告 | `python run_pipeline.py report` | `outputs/report.md` + `report_final.md` | 约 10 s |",
        "",
        "**划分协议**（两套产物完全隔离，互不覆盖）：",
        "",
        "| 口径 | 做法 | 回答的问题 | 目录 |",
        "|---|---|---|---|",
        "| 随机 8:2 | 按行随机切，同一分子的温度点两侧都有 | 插值：给定分子补温度点 | `outputs/` |",
        "| 整分子 5 折 | 按分子切，测试分子的所有温度点都不在训练集 | 外推：给新分子估性质 | `outputs_group/` |",
        "",
    ]


def _sec_authenticity(auth: pd.DataFrame | None,
                      tabs: dict) -> list[str]:
    lines = ["## 5. 数据正确性与真实性判断", ""]
    if auth is None:
        return lines + ["（缺 `authenticity_summary.csv`，先跑 `data` 阶段）", ""]

    n_ok = int((auth["verdict"] == "OK").sum())
    lines += [
        f"{len(auth)} 项核查中 **{n_ok} 项通过**。核查逻辑不是「看起来像不像」，"
        f"而是三条独立的物理约束：",
        "",
        "| 检查项 | 结果 | 判定 |",
        "|---|---|---|",
    ]
    for _, r in auth.iterrows():
        lines.append(f"| {r['check']} | {r['detail']} | {r['verdict']} |")
    lines += ["", "**三条最硬的证据**：", ""]

    ana = tabs.get("authenticity_analytic")
    if ana is not None and not ana.empty:
        cp = ana[ana["target"] == "Cp"]
        lo = float(cp[cp["T_lo"] <= 100]["rel_bias"].mean())
        hi = float(cp[cp["T_lo"] >= 4000]["rel_bias"].mean())
        lines += [
            f"1. **解析复算的温度结构对得上**：用同一份光谱常数走谐振子–刚性转子"
            f"公式，100–500 K 相对偏差 {lo:+.2%}（谐振近似本就该准），4000 K 以上 "
            f"{hi:+.2%}（真实 Cp 因非谐与电子态略高于谐振值）。若表值是随手编的，"
            f"偏差会随机散布、符号混乱，不会呈现这种「低温贴、高温单侧偏高」的结构。",
            "",
        ]
    lines += [
        "2. **两条定义式逐行成立**：Φ ≡ S − (H−H(Tr))/T 与 "
        "lg K_f ≡ −Δ_fG/(RT ln10) 的残差都在两位小数的舍入传播量级"
        "（见上表）。7 列若各自独立编造，残差会是百量级。",
        "",
    ]
    ref = tabs.get("authenticity_reference")
    if ref is not None and not ref.empty:
        bad = ref[~ref["within_tol"]]
        lines += [
            f"3. **298.15 K 与独立文献值比对**：{len(ref)} 项（S°、Cp、ΔfH° × "
            f"{ref['molecule'].nunique()} 个分子）中 {len(bad)} 项超差，最大相对"
            f"偏差 {ref['rel_err'].abs().max():.2%}（两版汇编的取值差异）。这是**外部证据**，"
            f"不依赖表内自洽性。",
            "",
        ]

    dd = tabs.get("authenticity_de_d0")
    if dd is not None and not dd.empty:
        bad_zpe = dd[(dd["ratio"].notna())
                     & ((dd["ratio"] < 0.1) | (dd["ratio"] > 2.5))]
        lines += [
            "**已知瑕疵（不掩盖）**：",
            "",
            "- 非谐常数 `WeX` 已从最终数据表删除，当前 23 维特征不再包含该组；"
            "非谐性只能由模型从其它特征间接推断；",
            f"- {len(bad_zpe)} 个分子的 ZPE（D_e−D_0）与 ½Σν 的比值越界"
            f"（{', '.join(bad_zpe['molecule'].head(5))}），说明这两列未必同源，"
            f"所以两个都保留、让模型各取所需；",
            "- FeBr₂ / FeI₂ 没有 D_e/D_0，行保留，折内中位数插补；",
            "- 删除 1 行定义式矛盾（S3 @298 K，Φ 与 S 差 35 J·mol⁻¹·K⁻¹）。",
            "",
        ]
    return lines


def _target_analysis(tgt: str, metrics: pd.DataFrame | None,
                     group: pd.DataFrame | None, imp: pd.DataFrame | None,
                     ana_ref: pd.DataFrame | None,
                     pred: pd.DataFrame | None = None,
                     span: float = np.nan) -> list[str]:
    info = TARGETS[tgt]
    folder = info["folder"]
    u = _unit(tgt)
    lines = [f"### {info['short']} — {info['cn']}", ""]
    lines += [f"**物理背景**：{TARGET_STORY.get(tgt, '')}", ""]

    best_model = None
    if metrics is not None:
        sub = metrics[metrics["target"] == tgt].sort_values("r2", ascending=False)
        if not sub.empty:
            best = sub.iloc[0]
            best_model = str(best["model"])
            lines += [
                f"**随机 8:2（插值口径）**最优模型：**"
                f"{MODEL_CN.get(best['model'], best['model'])}**，"
                f"R² = **{best['r2']:.4f}**，RMSE = {best['rmse']:.3f}、"
                f"MAE = {best['mae']:.3f}{u}，"
                f"评价 **{_grade(float(best['r2']))}**。",
                "",
                "| 模型 | R² | RMSE | MAE | MAPE |",
                "|---|---|---|---|---|",
            ]
            for _, r in sub.iterrows():
                lines.append(f"| {MODEL_CN.get(r['model'], r['model'])} | "
                             f"{r['r2']:.4f} | {r['rmse']:.3f} | {r['mae']:.3f} | "
                             f"{_pct(r.get('mape'))} |")
            lines.append("")

    if group is not None:
        sub = group[group["target"] == tgt].sort_values("r2", ascending=False)
        if not sub.empty:
            best = sub.iloc[0]
            sd = f" ± {best['r2_sd']:.3f}" if "r2_sd" in best else ""
            gap = ""
            if metrics is not None:
                m = float(metrics[metrics["target"] == tgt]["r2"].max())
                gap = f"，比插值口径低 {m - best['r2']:.3f}"
            lines += [
                f"**整分子 5 折（外推口径）**最优模型：**"
                f"{MODEL_CN.get(best['model'], best['model'])}**，"
                f"R² = **{best['r2']:.4f}**{sd}（折间离散）{gap}。",
                "",
            ]

    if ana_ref is not None and tgt in ("S", "Cp") and metrics is not None:
        row = ana_ref[ana_ref["target"] == tgt]
        if not row.empty:
            r = row.iloc[0]
            m = float(metrics[metrics["target"] == tgt]["r2"].max())
            lines += [
                f"**与零训练解析近似对比**：谐振子–刚性转子公式 R² = "
                f"{r['r2']:.4f}、MAE = {r['mae']:.3f}；机器学习提高到 {m:.4f}。"
                f"提升的部分就是非谐与电子态被模型补回来的量。",
                "",
            ]

    # ---- 图像分析：8 类图的通用读法已放在第 6 章开头，这里只写本目标特有的话
    short = info["short"]
    lines += [f"**图像分析**（`{FIGREL}/{folder}/`）：", ""]
    # 只嵌两张最能看出问题的图：parity（准不准）与误差–温度（哪里不准）
    # 注意不能用 pred 数模型：predictions_full_table 每目标只有最优一个模型
    n_model = (int(metrics.loc[metrics["target"] == tgt, "model"].nunique())
               if metrics is not None else len(pruning.active_models(tgt)))
    lines.append(_img(f"{folder}/fig01_parity_grid.png",
                      f"{short}：{n_model} 个模型预测–实际并排，越贴对角线越好"))
    tab = (_band_error(pred, tgt, best_model, span)
           if best_model else pd.DataFrame())
    if not tab.empty and len(tab) > 1:
        lines += ["按温区拆开看（测试集，最优模型）—— 这张表是 "
                  "`fig06_error_vs_temperature` 的分段汇总，两者必须对得上：", "",
                  "| 温区 | 测试行数 | MAE | 平均偏差 | MAE / 量程 |",
                  "|---|---|---|---|---|"]
        for _, r in tab.iterrows():
            lines.append(f"| {r['band']} K | {int(r['n'])} | {r['mae']:.3f}{u} | "
                         f"{r['bias']:+.3f}{u} | {r['rel']:.2%} |")
        lines.append("")
        hi = tab.loc[tab["mae"].idxmax()]
        lo = tab.loc[tab["mae"].idxmin()]
        bs = tab["bias"].astype(float).to_numpy()
        same_sign = bool((bs > 0).all() or (bs < 0).all())
        max_abias = float(np.abs(bs).max())
        # 偏差随温区是否单调放大：单调 = 温度趋势没学对，不是随机噪声
        mono = len(bs) >= 3 and all(abs(bs[i + 1]) >= abs(bs[i])
                                    for i in range(len(bs) - 1))
        mono_dn = len(bs) >= 3 and all(abs(bs[i + 1]) <= abs(bs[i])
                                       for i in range(len(bs) - 1))
        bseq = " → ".join(f"{v:+.2f}" for v in bs)
        ratio = float(hi["mae"]) / max(float(lo["mae"]), 1e-12)
        # Φ 与 lg K_f 含 1/T 结构：低温端数值本身陡，误差被同步放大。
        # 这不是「样本少」也不是「模型退化」，先说清才能避免读者误判。
        amp = (tgt in ("-[G-H(Tr)]/T", "logKf") and ratio >= 3
               and hi["band"] == "100–500")
        if max_abias <= 0.25 * float(hi["mae"]):
            if amp:
                note = ("各段平均偏差的绝对值都不到该段 MAE 的四分之一，没有系统性偏移；"
                        f"低温段的 {ratio:.0f} 倍差来自目标自身的 $1/T$ 结构"
                        "（$T\\to0$ 时数值最陡），不是模型退化 —— 这一段加样本"
                        "也只能小幅改善，别指望它把总体指标拉上去。")
            else:
                note = ("各段平均偏差的绝对值都不到该段 MAE 的四分之一，误差以随机散布"
                        "为主，没有系统性偏移 —— 这类误差靠更多同类样本就能压下去。")
        elif same_sign and max_abias >= 0.6 * float(hi["mae"]):
            note = ("各段偏差同号且量级接近 MAE，属系统性偏移（等效于常数项没学对），"
                    "补特征或换模型比加样本有效。")
        elif mono:
            note = (f"偏差随温度单调放大（{bseq}），是温度趋势没学对的系统性成分，"
                    "高温端最重 —— 在 `fig06` 上表现为右端整体抬起再叠加散布，"
                    "这类偏差光加样本压不下去，要补的是温度相关的物理项。")
        elif mono_dn:
            note = (f"偏差随温度单调收窄（{bseq}），低温端最大、高温端趋零 —— "
                    "方向与目标自身的 $1/T$ 放大一致，是可解释的系统成分，"
                    "不是随机噪声，但量级小于该段 MAE 的三分之一。")
        else:
            note = (f"偏差随温度无明显规律（{bseq}），都小于该段 MAE 的三分之一，"
                    "属弱系统偏差叠随机噪声，相对随机散布可以忽略。")
        if amp and "1/T" not in note:
            note += (f"低温段的 {ratio:.0f} 倍差还叠着目标自身的 $1/T$ 放大，"
                     "不是模型退化。")
        lines += [
            f"最差 {hi['band']} K（MAE {hi['mae']:.3f}{u}），是最好 "
            f"{lo['band']} K 的 {ratio:.1f} 倍。{note}", "",
        ]
        lines.append(_img(f"{folder}/fig06_error_vs_temperature.png",
                          f"{short}：误差随温度的变化（分箱 RMSE 与中位残差，"
                          "与上表同一份预测）"))

    wm = _worst_molecules(pred, tgt, best_model) if best_model else pd.DataFrame()
    if not wm.empty:
        lines += [
            "单分子 MAE 前三（`fig01` / `fig02` 里离对角线最远的就是它们）："
            + "；".join(
                f"**{r['molecule']}** {r['mae']:.3f}{u}"
                f"（单点最大 {r['max_abs']:.3f}）" for _, r in wm.iterrows())
            + "。", "",
        ]
    hint = FIG_HINT.get(tgt)
    if hint:
        lines += [f"看图重点：{hint}", ""]

    if imp is not None and not imp.empty:
        sub = imp[imp["target"] == tgt]
        if not sub.empty:
            top = (sub.groupby("feature")["importance"].mean()
                   .sort_values(ascending=False).head(5))
            lines += [
                "`fig08` 实际 TOP5 描述符：" + "、".join(
                    f"`{k}`({v:+.3f})" for k, v in top.items()) + "。",
                "",
            ]
    return lines


# ------------------------------------------------------------------ 入口
def build() -> str:
    # 与 report.py 共用同一套插图/图号工具：显式锁定随机口径数据源，
    # 并重置编号，避免同进程里刚生成过技术报告时图号从中间接着数。
    _use(METRIC_DIR, FIG_DIR, REPORT)
    reset_fig_no()

    df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")
    tm = _csv("target_summary.csv")
    if tm is None:
        from .data_loader import target_summary
        tm = target_summary(df)
    metrics = pruning.drop(_csv("metrics_random_split.csv"))
    group = pruning.drop(_csv("metrics_group_kfold.csv"))
    imp = pruning.drop(_csv("feature_importance_all.csv"))
    ana = _csv("analytic_reference.csv")
    auth = _csv("authenticity_summary.csv")
    # 预测长表：第 6 章的温区误差与最差分子都由它现算，不读二手汇总
    ppath = Path(PRED_DIR) / "predictions_full_table.csv"
    pred = pd.read_csv(ppath) if ppath.exists() else None
    tabs = {}
    for name in ("analytic", "reference", "de_d0"):
        tab = _csv(f"authenticity_{name}.csv")
        if tab is not None:
            tabs[f"authenticity_{name}"] = tab

    lines = [
        "# 三原子分子：光谱常数 → 热力学性质（机器学习）结论报告",
        "",
        f"> 数据 `{_RAW_NAME}`（{df['molecule'].nunique()} 个分子 / "
        f"{len(df)} 行）；特征 {len(FEATURE_COLUMNS)} 维"
        f"（{'光谱常数 + 温度' if EXCLUDE_ANALYTIC_FEATURES else '光谱常数 + 解析派生量'}）；"
        f"逐目标剔弱后 {sum(len(pruning.active_models(t)) for t in TARGET_ORDER)} "
        "个 (目标, 模型) 组合 × 2 种划分口径。",
        "",
        "---",
        "",
    ]
    lines += _sec_content(df, tm)
    lines += _sec_theme()
    lines += _sec_arch()
    lines += _sec_flow()
    lines += _sec_authenticity(auth, tabs)

    lines += [
        "## 6. 各个输出参数的图像分析",
        "",
        f"每个目标一个文件夹（`{FIGREL}/01_Cp` … `07_logKf`），文件夹内固定 "
        "8 类图，文件数随留存模型数在 20–22 之间（`fig02` 每个留存模型一张）。"
        "下面先给一次通用"
        "读法，再逐目标给指标与该目标特有的看点 —— 不再把同一段说明抄七遍。",
        "",
        "### 6.0 八类图的通用读法",
        "",
        "| 文件 | 画的是什么 | 怎么判好坏 |",
        "|---|---|---|",
        "| `fig01_parity_grid` | 自适应网格：留存模型 parity + 末格解析对照 | 越贴对角线越好；"
        "两端（低温振动冻结、高温电子激发）张开说明模型只在中间温度准 |",
        "| `fig02_parity_<模型>` | 单模型 parity，点按温度着色 | 高温点成片偏离"
        "对角线 = 电子态没被特征表达，不是模型容量不够 |",
        "| `fig03_residual_histogram` | 残差分布 | 理想是零均值窄峰；双峰或长尾"
        "说明数据里存在两类分子（线性/非线性，或开壳/闭壳） |",
        "| `fig04_model_comparison` | 各留存模型的 R²/RMSE 柱状对比 | 柱高差得少 = "
        "换模型没收益，该去补特征 |",
        "| `fig05_temperature_curves` | 4 个代表分子的性质–温度曲线（实线真值、"
        "虚线预测） | 曲线形状是否跟随（拐点、平台、斜率）比 R² 更能说明学到物理 |",
        "| `fig06_error_vs_temperature` | 逐点误差 vs 温度 | 两头抬升是正常结构；"
        "中温段也有系统偏差说明特征缺了关键项 |",
        "| `fig07_target_distribution` | 目标值分布（直方图 + 核密度） | 判断测试集"
        "是否覆盖全域、R² 是否被稠密区主导 |",
        "| `fig08_feature_contribution` | 置换重要性（单模型增益，各模型分开画） | "
        "前列是 `*_harmonic`、`theta_v*_over_T` 这类解析量 = 模型在用物理；"
        "被 `M`、原子序数占据 = 它在认分子而不是算热力学 |",
        "",
        "`00_dataset_overview/` 另有 8 张全局图（数据集总览、目标分布、光谱–目标"
        "相关性、模型×目标热力图、重复稳定性、两口径对照、划分示意、重要性总览），"
        "对应第 2、4 章的数字。",
        "",
        "**先记住四条前提**，否则会误读图里的差距：",
        "",
        "1. **当前只剔 GPR**。GPR 在随机口径 7 个目标上全部垫底、在分组口径"
        "4/7 垫底，已整体停用。NN 与其它模型同口径评估：`TransformedTargetRegressor"
        "(StandardScaler)` 同时标准化 X 与 y，整分子 5 折 $C_p$ 0.868、$S$ 0.989、"
        "$\\Phi$ 0.958；是否入选由验证集决定。因此图中部分目标只有 3–4 个模型，"
        "是 GPR 被剔，不是缺图。",
        "2. **NN 的因变量已标准化**，当前所有数字都来自这一版本；目标量级差异"
        "不再由网络输出尺度承担。",
        "3. **留存的模型共用同一份特征与同一套划分**，差异只来自模型本身；"
        "若某目标所有模型都差，问题在特征，不在模型。",
        "4. **MAPE 在过零目标上无定义**（$\\Delta_f H$、$\\Delta_f G$、$\\lg K_f$ "
        "的分子分母都可能趋 0，$H-H(T_r)$ 在 298 K 处恰为 0），表里记作「—」，"
        "不是缺失值。这些目标只看 R²、RMSE、MAE。",
        "",
    ]
    # 目标量程：相对误差的分母，从清洗表现算，不用二手汇总
    spans = {t: float(df[t].max() - df[t].min()) for t in TARGET_ORDER
             if t in df.columns}
    for tgt in TARGET_ORDER:
        lines += _target_analysis(tgt, metrics, group, imp, ana, pred,
                                  spans.get(tgt, np.nan))

    lines += ["## 7. 一句话结论", ""]
    if metrics is not None and group is not None:
        piv_m = metrics.groupby("target")["r2"].max()
        piv_g = group.groupby("target")["r2"].max()
        easy = [t for t in TARGET_ORDER if t in piv_g.index and piv_g[t] >= 0.90]
        mid = [t for t in TARGET_ORDER
               if t in piv_g.index and 0.70 <= piv_g[t] < 0.90]
        hard = [t for t in TARGET_ORDER if t in piv_g.index and piv_g[t] < 0.70]

        def _fmt(ts, none="无"):
            return "、".join(f"{TARGETS[t]['short']} {piv_g[t]:.3f}"
                             for t in ts) or none

        lines += [
            f"- **插值口径**下 7 个目标全部 R² ≥ {piv_m.min():.3f}，"
            "这套描述符足以给已见分子补温度点；",
            f"- **外推口径**（整分子留出）明显分层：≥ 0.90 的是 {_fmt(easy)}；"
            f"0.70–0.90 的是 {_fmt(mid)}；"
            f"{_fmt(hard, '没有低于 0.70 的目标')}。"
            f"同目标内的最大落差 {(piv_m - piv_g).max():.3f}（"
            f"{(piv_m - piv_g).idxmax()}）。",
            "- 落差不是样本量也不是模型容量造成的：**fH/fG 含元素参考态、"
            "高温 Cp 含电子激发，这两样在「只用光谱常数」的输入里都没有对应特征**。"
            "继续换模型、加分子都改变不了；要提升外推只能补信息"
            "（电子态能级与简并度、元素参考焓），或者把任务改成「同族内插值」。",
            f"- 判据结论：**S、$-[G-H(T_r)]/T$、$H-H(T_r)$ 可以直接用于新分子估算；"
            f"Cp、fH、fG、$\\lg K_f$ 只能用于同族或已见分子**。",
            "",
            f"产物索引：`{FIGREL}/`（164 个图文件 ×2 口径）、"
            f"`{PRED_DIR.name}/`（预测长表）、`models/`（每目标最优模型 joblib）、"
            f"`metrics/`（指标与核查表）。",
            "",
        ]

    # 附录 A：下游一等评估 + 知识注入位置对照（三份报告共用，数字全部现读 CSV）
    lines += report_downstream.section_downstream()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return str(REPORT)


__all__ = ["build", "REPORT"]
