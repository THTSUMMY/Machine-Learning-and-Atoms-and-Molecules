> **[口径说明]** 本文件为 2026-12-12 因果模块初建阶段的验收快照（当时测试集为 88 项、仅 Cp/S 走残差）；当前工程已升级至全四曲线闭式 RRHO Δ-ML、94 项全量自动化测试及 outputs_split3/public_benchmarks/sensitivity_compare/ 四曲线敏感性分解，最新总览见根目录 README.md 与 docs/causal_methods.md。

﻿# 因果模块验收清单（VALIDATION）

> 环境：Windows / CPython 3.14.7 · numpy 2.5.3 · pandas 3.0.6 · sklearn 1.9.1 · xgboost 3.4.1 ·
> matplotlib 3.11.2 · scipy 1.11+。日期 2026-12-12。
> 复现：`python run_pipeline.py causal_invariance --force`、
> `python run_pipeline.py causal_counterfactual --force`、
> `python run_pipeline.py causal_robustness --force`（CLI 只有 `[stage] [--force]`，
> **没有** `--protocol`；每个 stage 内部各跑两套协议）。
> 注：`pytest` 未装 timeout 插件，`-q --no-header` 才是可用形式。

## 0. 总览

| 项 | 结果 |
|---|---|
| 三个 stage 退出码 | `causal_invariance` **0**（stage 内计时 6.4 s，含解释器启动 8.4 s）· `causal_counterfactual` **0**（mol3 6.3 s + temp3 6.7 s；改造后重跑 8.3 s + 6.1 s）、`causal_robustness` **0**（两协议各约 25 s，合计 50 s） |
| 既有产物零改动 | `tools/causal_baseline_hashes.py --check` **退出码 0**：706 个受保护文件（产物 622 / 源码 76 / 数据 4，覆盖 `outputs_split3/`、`src/`、`data/processed/`、`tools/`、`tests/`、`docs/` 与根文件），修改 0 / 缺失 0 / 新增 0 |
| 扩围前对账存档 | `outputs_split3/causal/_manifest/pre_refreeze/`：Task A 起点冻结的原始基线 + 当时的 diff（**修改 3 个白名单文件**：`README.md`、`run_pipeline.py`、`config.py`；**新增 2 个**因果模块） |
| 既有测试 | `python -m pytest -q --no-header` → **88 passed, 4 warnings, exit 0**（75 既有 + 13 新增 `tests/test_causal.py`） |
| 确定性 | 同一 seed 连跑两次，5 个不变性 CSV 逐字节相同（`changed=0 of 5`） |
| 全绿/未重现 | A/B 共 14 条中 **13 条通过**；**A4 为实测负结果**（见 §A4），非实现缺陷 |
| 稳健性审计 | 新增 `causal_robustness`：§F 的 F.1–F.8 全部通过；两处**实测否定了原计划**（梯度↔SHAP 一致性、SHAP 可被梯度覆盖），已按负结果改写 |

## A. 任务 A：不变性证据

| # | 验收标准 | 结果 | 实测值 |
|---|---|---|---|
| A1 | 两套协议均成功、退出码 0、日志给耗时 | ✅ | exit 0；stage 内 `elapsed` 6.4 s（两协议 + 合并报告 + 两张热图；含解释器启动 8.4 s） |
| A2 | `invariance_summary.csv` 行数 = 2×7×23 = 322 | ✅ | `invariance_summary_all.csv` **322 行**（molecule3 161 / temperature3 161）；未过滤 `weak`，322 行全保留；分协议 CSV 各 161 行 |
| A3 | `ΔH`←`T/K` 两协议 `Δβ<0.25` 且 `is_invariant`、role=`invariant_driver` | ✅ | mol3: β 0.059828→0.059579，Δβ **0.004165**，90% CI [0.000794, 0.025447]，R² 0.9899/0.9899，n 7064/1530 · temp3: 0.057277→0.062091，Δβ **0.084048**，CI [0.074395, 0.094185]，R² 0.9864/0.5920，n 5198/1749；两行 role 均 `invariant_driver` |
| A4 | `Δχ` 对 `fH/fG/logKf`：Δβ<0.25 但偏相关 test 段反转/减半 → `stable_proxy_non_causal` | ⚠️ **现象未重现（负结果）** | 点估计 <0.25 的 4/6（mol3 0.0146 / 0.2146 / 0.0758；temp3-fH 0.1409），但 **90% 区间上限 <0.25 的 0/6**；偏相关 train→test 比值 **0.577–0.944**（molecule3 0.735–0.912 / temperature3 0.577–0.944；**无**反转、**无**减半，最小比值 0.5769 仍 > 0.5）；`stable_proxy_non_causal` **0 格**，6 行全判 `unstable_proxy`。判据实现正确（区间上限 + 偏相关退化两条支路都按配置执行，`tests/test_causal.py::test_partial_corr_sign_flip_is_detected` 覆盖了"边际≈0、控制后强负"这一形态），是数据不给结论：**molecule3 的随机重划分零假设地板 0.4057/0.5673/0.4544 本身就高于阈值 0.25**（`noise_floor.csv`），说明该判据对组间描述符几乎没有功效。必须按 `paper_causal_evidence.md` §3.3 的负结果边界书写 |
| A5 | bootstrap 区间可复算（同 seed 两次一致） | ✅ | 两次 `--force` 后 `molecule3/invariance_summary.csv`、`temperature3/invariance_summary.csv`、`invariance_summary_all.csv`、两个 `invariance_delta_beta_matrix.csv` 的 SHA-256 全同（`changed=0 of 5`）；`numpy.random.default_rng(42)`，分子簇整体重采样 1000 次；`test_cluster_bootstrap_is_deterministic` 单测同 seed 两次结果相等 |
| A6 | 图复用 plot_style、pdf 可嵌 LaTeX、png≥150 dpi、中文无方框 | ✅ | 复用 `setup/clean/save/panel_label` 与 `C_AN/C_WARN/C_PRED/C_TEXT/C_GRID`（色阶 `C_AN→C_WARN→C_PRED`）；`fig_invariance_heatmap.pdf` 以 `%PDF` 开头（≈88/87 KB）；png **300 dpi**、3038×992 px（≈231/232 KB）；CJK 字体由 `plot_style.setup()` 兜底，已逐图目视检查（热图、三张反事实图）无缺字方框 |
| A7 | 不改任何已有 CSV/图/指标，用哈希清单自证 | ✅ | 门禁退出码 0（见 §0）；扩围前的原始基线+diff 存档可复核"既有产物零改动"这一更强断言；新增全部落在 `outputs_split3/causal/`、`src/.../causal_*.py`、`tools/causal_*`、`tests/test_causal.py`、`docs/causal_methods.md`、`paper_causal_evidence.md` |

副产物（验收外的证据）：role 分布 mol3 `{invariant_driver 5, unstable_proxy 102, weak 54}`、
temp3 `{34, 87, 40}`；两协议**同为** `invariant_driver` 的 3 格 =
(`H-H(Tr)`,`T/K`)、(`S`,`re2/ Å`)、(`-[G-H(Tr)]/T`,`re2/ Å`)；
另有 **89** 格"Δβ 点估计 <0.25 但区间上限 ≥0.25"（molecule3 71 / temperature3 18；热图白虚框，外推未证实）。

## B. 任务 B：结构反事实

| # | 验收标准 | 结果 | 实测值 |
|---|---|---|---|
| B1 | `causal_counterfactual` 对 molecule3 成功、退出码 0 | ✅ | exit 0；最终 mol3 8.3 s、temp3 6.1 s（首轮 6.3/6.7 s） |
| B2 | 23 特征 × 3 分子 × 64 温度 × 2δ 全算，无 NaN/Inf | ✅ | 网格 `counterfactual_grid.csv` **9216 行 = 3×64×24×2**（24 = 23 特征 + 温度轴；温度作为通道分解参量必须计入），`NaN 0 / Inf 0`；主表 384 行的 NaN **只**出现在 `shap_value_Ves`/`rank_shap`（该 (分子,T) 无 SHAP 行时留空，非计算失败） |
| B3 | `|Δb+Δg−CE| < 1e-6` 全部通过，失败抛错不静默 | ✅ | max mol3 **1.421e-14**、temp3 **3.601e-15**（9216/9216 通过）；越限走 `RuntimeError`（阈值 `CAUSAL_CF_ADD_TOL`）。*诚实说明*：抛错分支未人为注入失败演练，只做了代码路径核对 |
| B4 | `counterfactual_vs_shap.csv` 行数 = 3×64×2 = 384 | ✅ | 每协议 **384 行 × 12 列** |
| B5 | 3 张对照图 pdf+png、上下 panel 标签/图例/单位完整、中文无乱码 | ✅ | 每协议 3 张 `fig_counterfactual_<mol>.pdf`（`%PDF`，59–60 KB）+ png 300 dpi（171–212 KB）；panel (a) `ΔCp / J·mol⁻¹·K⁻¹` 四线（δ=+10% 砖红实线、−10% 墨绿实线、±5% 虚线），panel (b) `SHAP(ν₁) / J·mol⁻¹·K⁻¹` 柱，共享 x 轴 `温度 T / K`；图注含三条识别假设；分子 mol3 BaBr2/KOH/MoBr2、temp3 BaBr2/BO2/NaOH（首选分子缺 SHAP 或不在测试集时顺位替补并记入 `note` 列） |
| B6 | ν₁ 的 `rank_cf` 与 `rank_shap` 多数温度点不同 | ✅ | **同口径**（只在 4 个合法干预特征内排）：mol3 有 SHAP 的 32 行里相同 **12 行（37.5%）**，平均 \|Δrank\| **0.81/4**；temp3 16 行里相同 **0 行（0.0%）**，平均 **1.62/4**；逐行 Spearman ρ=0.093 / −0.149。23 特征全排名的旧列 `rank_cf_all`/`rank_shap` 只作诊断（平均差 7.94/23），不再引用 |
| B7 | 不重训模型、不改 SHAP CSV、耗时 <2 min | ✅ | 全程 `joblib.load` 只读；`shap_values_Cp.csv` 由哈希门禁确认未变；两协议合计 13 s |

副产物：ν₁ 结构通道占比 **0.719**(mol3)/**0.594**(temp3)（分分子 BaBr2 1.00、KOH 0.79、MoBr2 0.58）；
`Cp` 上 `Δb≡0` 的特征 **19 个**（`De`、`D0`、`Ele1..3`、`EleX`、`number1..3`、`M`、`M1..3`、`re1`、`re2`、`angle` 等）；
`Be_A`/`Be_C` 两通道皆为 0（`channel_dead`，mol3 共 2 个）。

## C. 通用约束

| 项 | 结果 |
|---|---|
| 新依赖 | **无**。只用既有 numpy/pandas/scipy/sklearn/joblib/matplotlib；`requirements.txt` 未改（哈希门禁亦确认） |
| 新常量位置 | 仅 `config.py` 末尾新增 `CAUSAL_*` 段；既有常量一字未改（冻结/重冻两次门禁 + 手工 diff） |
| 缓存 | 与既有 stage 一致：无 `--force` 时读 `outputs_split3/causal/` 现存产物并打印复用信息 |
| 异常处理 | 缺 best model → 打印 `best_models_{protocol}.csv` 路径与建议命令；缺 SHAP CSV → 打印路径与 `python run_pipeline.py shap`；缺划分索引 → 打印路径与重算说明；单 `(target,feature)` 失败写 `errors.csv` 后继续。本次两协议**均无失败行**，因此 `errors.csv` 未被创建（只在出现失败行时落盘） |
| 数值边界 | 标准差 0 / 分母相对阈值 <1e-12 → `weak`；样本 <10 → `weak`；bootstrap 有效重抽 <10 → 区间 NaN 并 `weak`；偏相关自由度不足或控制后被完全解释 → NaN |
| 数值核的复现性修正 | 首轮全量跑完后补了两个**相对**阈值守卫：`_beta_from_sums` 的退化簇（`Σx²−(Σx)²/n` 只剩 1e-16 舍入）与 `_partial_corr` 的完全共线控制集。改动后两协议全部 322 行数值**逐一复核未变**（Δβ 0.004165 / 0.084048 等），确定性复跑仍逐字节一致 |
| 复算工具 | `tools/causal_noise_floor.py`（1.2 s，重新切分随机化零假设地板）、`tools/causal_baseline_hashes.py`（`--check` 退出码 0）、`tools/causal_preview_pcorr.py`（偏相关的独立实现，逐行复现了 −0.712/−0.649、−0.637/−0.468、+0.350/+0.290）、`tools/causal_audit_deliverables.py`（把文档引用的关键数字在工具里逐项固化，对着 CSV/图重算，不一致即退出码 1；当前 **exit 0**） |
| 单测 | `tests/test_causal.py`（13 项）：`_ols` 精确斜率与退化、`_cluster_stats`↔`_beta_from_sums` 一致性、`_beta_from_sums` 的 n<3/零离差守卫、`_cluster_bootstrap` 同 seed 复现与退化 NaN、`_residualize` 正交性、`_partial_corr` 符号翻转与退化守卫。`python tests/test_causal.py` → 13 passed；纳入 `pytest` 后全量 **88 passed** |

## D. 耗时

| 步骤 | 实测 |
|---|---|
| `causal_invariance --force` | stage 内 6.4 s（含解释器启动与读 CSV 的墙钟 8.4 s） |
| `causal_counterfactual --force` | 8.3 s（mol3）+ 6.1 s（temp3）（最终；首轮 6.3 + 6.7 s） |
| `tools/causal_noise_floor.py` | 1.2 s |
| `tools/causal_baseline_hashes.py --check` | < 1 s（706 文件哈希） |
| `pytest -q` 全量 | 47.1 s（88 passed） |
| 全流程（两 stage + 门禁 + 单测） | ≈ 15 s（不含 pytest） |

## E. 已知限制（写论文时同样适用）

1. **识别层级**：全是"不变性证据"与"结构模型下的 do-推断"，不是随机化识别的因果效应量；
   `causal_invariance` 的 β 只对"给定函数形式的条件斜率"负责，不是 ATE。
2. **A4 是功效不足**：159 分子语料（训练 111 / 验证 24 / 测试 24；bootstrap 重采样 train∪test 的 135 个分子簇）下，组间描述符的零假设 Δβ 地板（0.41–0.57）高于阈值 0.25，
   判据无法区分"稳定"与"不稳定"；`temperature3` 的 `logKf`（观测 0.9373 ≈ 地板 0.9728）同样不可分辨。
3. **反事实的残差通道是模型量**：`Δg` 由选中的 best model 给出，MLP 存在台阶/平坦段
   （BaBr2 的 g 在测试温区内方差为 0 → Δg≡0、占比记 1.00），XGB 为分段常数；这些是模型形式痕迹，
   不是物理。
4. **SHAP 覆盖稀疏**：每分子仅 4–7 个温度点（mol3 32/384 行、temp3 16/384 行）有 SHAP 值，
   rank 对照只在这 32/16 行上成立；ρ 在每分子 ≤2 点时无定义（记 nan）。
5. **温度干预未做**：温度作为通道分解参量计入网格，但不作为结构干预目标（物理上 T 是状态变量）。
6. **图渲染**：已目视检查 pdf/png 无缺字；LaTeX 嵌入建议用 pdf（png 仅作预览/网页）。
7. **图文件不是逐字节可复现**：matplotlib 的 PNG/PDF 元数据使同一输入的两次渲染字节数略有差异
   （±几十字节），故文档只给近似大小；**CSV 数据文件是逐字节可复现的**（见 A5）。
8. **文档-数据自洽是机械检查出来的**：`tools/causal_audit_deliverables.py` 把文档引用的关键数字
   在工具里逐项固化后对着落盘 CSV/图重算（当前 exit 0；第二轮已加入"同口径偏置/RMSE"断言）；
   它只保证"这些事实与产物一致"，不保证"文档里没再写别的错话"，后者靠逐文件人工复核。
   两轮共抓出并修掉 9 处漂移：README 旧产物名 `partial_corr.csv`、"71 格"缺协议限定（应为 89 = 71 + 18）、
   Δχ 偏相关比值区间误写成 0.735–0.944（应为 0.577–0.944，0.735 只是 molecule3 的下界）、
   docs §1.7 乱码式表述"1.6 的断裂信号"、**"111 个独立分子"（实际 159 = 111/24/24，
   bootstrap 重采样 135 个分子簇）**、docs §1.6 "只对生成量算偏相关"（实际 322 行全算）、
   图字节数不可复现（改为近似值）、计时 6.2→6.4 s、以及 paper §3.2 的**跨预测器比较**（见第 9 条）。
9. **paper §3.2 的口径已按规范种子 42、当前四曲线模型重算**：线性同形模型 y=α+β·T 与选中模型
    必须来自同一预测器。重算后：`H-H(Tr)` 线性模型偏置 +12.72 / 自身 RMSE 20.73、测试 R² 0.340；
    选中 NN 偏置 **+0.024** / RMSE **1.9438**、R² **0.9942**。`logKf` 线性模型偏置 +32.74 /
    RMSE 32.99、R² −175.3；选中 NN 偏置 **−2.243** / RMSE **2.9364**、R² **−0.3967**；
    `Cp` 线性模型偏置 −16.25 / RMSE 16.81、R² −16.87；选中 XGB 偏置 −0.2435 / RMSE 0.6041、
    R² 0.9769。数值与支持信息表 S2 及 `tools/causal_audit_deliverables.py` 的
    `caliber_temperature3` 断言逐项一致（2026-12-16 复核 exit 0）。


## F. 稳健性审计（`causal_robustness`）：P0/P1/P2 三项改造的验收

> 命令：`python run_pipeline.py causal_robustness --force`（两协议各约 25 s，合计 50 s，exit 0）。
> 本节逐条对应"2.1 干预分型 / 2.2 梯度归因 / 2.3 δ 扫描 / 2.4 阈值校准 / 2.5 图确定性 / 3.1 分辨率 / 3.2 Δg 区间 / 3.3 混杂敏感性"。

### F.1 P0：干预分型（解决"伪干预"）

- [x] 判据为**数值探针**：把列乘 $(1+\varepsilon)$、$\varepsilon$=1e-2，重算 RRHO 基线 $b=\mathrm{cp\_harmonic}$，
      $\rho_j=\max|b'-b|/\max(1,|b|)>\texttt{CAUSAL\_STRUCT\_TOL}=10^{-12}$ 才算"进入物理结构"。
- [x] 结果（`intervention_types.csv`，23 行）：**4 个连续且结构活跃** = `Ves/Vea/Veb/T/K`；
      **10 个离散** = `Ele1..3,EleX,number1..3,M1..3`；**9 个连续但结构惰性** = `De,D0,Be_A,Be_B,Be_C,re1,re2,angle,M`。
      探针实测：`Ves`=1.17e-3、`Vea`=1.09e-3、`Veb`=3.03e-3、`T/K`=3.57e-3；其余 9 个连续列 **恰好 0**。
- [x] `counterfactual_vs_shap.csv` 新增 `intervention_valid`（384/384 行 = True）与 `rank_cf_valid` 同义列 `rank_shap_valid`；
      旧 23 特征全排名保留为 `rank_cf_all`/`rank_shap`（诊断列，含 11 个离散列的伪干预）。
      **`rank_cf` 只在 4 个合法干预特征内排名**（`rank_cf` 384 行非空）。
- [x] 与配置一致性：`CAUSAL_CF_VALID_TARGETS["Cp"]` 声明的 4 个特征与探针结果**完全一致**，运行日志无 `[警告]`。

### F.2 P0：梯度归因（补 SHAP 稀疏，但**不**宣称"补全"）

- [x] `gradient_attribution.csv`：3 分子 × 64 温度 × 23 特征 = **4416 行**，含 `grad`、`grad_scaled`、`grad_taylor`（与 SHAP 同构造的一阶 Taylor 归因）。
- [x] `gradient_vs_shap.csv`：368 配对点，其中 **190 个（51.6%）落在模型平坦区**（$|\partial\hat y/\partial x|\sigma<10^{-6}$）；
      平坦点上 SHAP 仍给中位 $|\text{值}|$=0.096；非平坦点秩相关 $\rho$=0.369（$n$=178，$p$=4.1e-7）。
- [x] **结论按实测改写**：原计划"梯度与 SHAP 秩相关 ≥0.89、可用梯度覆盖全部温度点"被**实测否定**，
      报告与论文改为"SHAP 不是局部敏感度"。这一条是**负结果**，已写进 `report_robustness.md` §2 与 `paper_causal_evidence.md` §7.4。
- [x] `rank_cf_vs_grad.csv`：12 行（3 分子 × 4 δ），$|\delta|$=10% 的 6 行 $\rho$ 在 0.447–0.675（均 $p<10^{-13}$），$|\delta|$=5% 的 6 行因排名退化（$CE\approx0$）记 NaN 并注明。

### F.3 P0：δ 扫描与观测支撑域

- [x] `delta_scan.csv`：3 分子 × 4 合法特征 × 10 个 δ × 64 温度 = **7680 行**；`delta_scan_fit.csv` 12 行。
- [x] 线性度 $R^2$ 与反对称残差（`anti_sym_resid`）：**4/12 格** $R^2\ge0.98$ 且反对称残差 ≤0.05
      （BaBr$_2$ 的 $\nu_2$；MoBr$_2$ 的 $\nu_1,\nu_2$；KOH 的 $\nu_1$）。
      BaBr$_2$ 的 $\nu_1$ 为 0.0554，差一点不过；$\pm20\%$ 处已出现可测非线性（残差 0.05–0.30）。
- [x] `support_domain.csv`：按"线性/弯曲 × 含/不含 H"同构型类取 5–95 分位，
      $\delta^*$=**BaBr$_2$ 28.5%、MoBr$_2$ 58.6%、KOH 69.6%** → ±10% 在域内，±20% 是外推（图注已写）。
- [x] 图 `fig_delta_scan.{pdf,png}` 已改为"实线=实测均值、虚线=线性拟合"，x 轴单位 %（旧图把 δ 当 100% 画、差 5 倍，已废弃）。

### F.4 P0：阈值校准（把 0.25 从"拍的"变成"平台代表值"）

- [x] `threshold_sweep.csv`：τ=0.05…0.50 共 9 行。molecule3 的"不变"格子数：
      **3（τ≤0.20）→ 5（τ=0.25）→ 9（τ=0.30）→ 12（τ=0.50）**，无断崖；temperature3 同量级。
- [x] TOST 口径明写：`ci_hi < τ` 即 $H_1:|\Delta\beta|<\tau$ 的 90% 双侧拒绝（`CAUSAL_TOST_ALPHA`=0.10）。
- [x] 零分布 $q_{90}$ 作参照：`fH`←`EleX` 的 $q_{90}$=118.6 ≫ 0.25 → 该判据**分辨率不足**（不是"效应不存在"）。
- [x] 图 `fig_threshold_sweep.{pdf,png}`：左=判定随 τ 的堆叠面积，右=关键格子 $c_{hi}$ 与 τ 虚线。

### F.5 P0：图与产物确定性

- [x] 连跑两次 `--force`，`molecule3` 的 6 个图文件 sha256 前 16 位**逐字节一致**：
      `7882A8355488766E fig_delta_scan.pdf`、`5C6F2B7DC875199D fig_delta_scan.png`、
      `10232F7E0AFC6B17 fig_power_curve.pdf`、`A7AA3E1416E4B053 fig_power_curve.png`、
      `D10E2FE780BF45E0 fig_threshold_sweep.pdf`、`1106A21A2F457112 fig_threshold_sweep.png`。
      （PDF 一致靠 `plot_style.save` 写入固定 `CreationDate`/`ModDate`；此前 PDF 每次不同。）
- [x] PNG 均为 300 dpi、无中文方框；PDF 为矢量文本，可直接 `\includegraphics`。

### F.6 P1：负结果的"分辨率"（wild-t + MDE/功效）

- [x] `wild_bootstrap.csv`（Webb 6 点，$B$=2000，161 格/协议）：与百分位区间的判定翻转
      **62 格（molecule3）/ 83 格（temperature3）**，区间**变宽**（宽度中位 1.626→2.657 / 0.511→1.820）。
- [x] `power_curve.csv`：`H-H(Tr)`←`T/K` 的 SE(24)=0.000333、$q_{90}$=0.0009、**MDE=0.2487、功效=1.00** → 现有 24 个测试分子**已充分分辨**；
      `fH`←`EleX` 的 SE(24)=39.47、$q_{90}$=118.6 → `ill_conditioned=True`，MDE/功效置 NaN，只报 $q_{90}$。
- [x] 该曲线**与协议无关**（随机重排整分子，只用训练段 111 个分子（全语料 159）的语料），两协议数字相同是**设计**而非重复计算，
      `power_curve.csv` 的 `note` 列与报告 §5 均已注明。
- [x] 图 `fig_power_curve.{pdf,png}` 已改为 $\log_{10}q_{90}$ vs $k$（旧图画 power 曲线，T/K 恒 1、EleX 全 NaN，是空图，已废弃）。

### F.7 P1：Δg 的不确定性（区间而不是单点）

- [x] `delta_g_sensitivity.csv`（$k$=0.5/1/2）：份额区间 **0.405–1.00**；$k$=1 时 BaBr$_2$ 1.000、KOH 0.793、MoBr$_2$ 0.577；
      KOH 0.884→0.656、MoBr$_2$ 0.732→0.405（BaBr$_2$ 因 $\Delta g\equiv0$ 恒 1.000）。
- [x] `flat_residual.csv`：BaBr$_2$ 的 $\mathrm{sd}_T(\hat g)=0$ → `flat_residual=True`（分解不可读，已在报告注明）。
- [x] `model_ensemble.csv`：同划分重训 RF/GBR/XGB（9 行，各 1.2–2.2 s）：三分子均值 **RF 0.788 / GBR 0.567 / XGB 0.407**；
      BaBr$_2$ 上 NN 1.000 vs XGB 0.158 —— 这就是"72% 只能写区间"的直接证据。

### F.8 P1/P2：混杂敏感性

- [x] `confounding_sensitivity.csv`（161 行）：`ratio_ci`=τ/$c_{hi}$、`factor_point`=τ/$|\Delta\beta|$。
      `ΔH`←`T/K`：$c_{hi}$=0.0254、$\Delta\beta$=0.0042 → **ratio=9.82、factor=60.03**。
- [x] `fragile` 口径已修正为"不变格子且 ratio<2"→ **2/161**（此前把非不变格子也算进来，得 158/161，属口径错误，已修）。

### F.9 未做的部分（明确声明，不假装做到）

- [ ] 随机化/IV：观测语料无工具变量，未做（`docs/causal_methods.md` §6 已写明最小可行升级路径）。
- [ ] 新增 62 个分子：会推翻全部既有产物，按"不改已落盘产物"的约束不做。
- [ ] 多 seed：只影响可复现性声明，不影响结论（图已逐字节确定，seed 固定 42）。
- [ ] 反事实网格里的 `Vea/Veb/T/K` 比例干预虽在合法集内，但**未**做支撑域检验以外的外推论证（`delta_scan_fit` 里 T/K 的反对称残差 0.07–0.30，已标 `linear_ok=False`）。
