# 面向小样本热化学数据的机器学习评估框架

一套面向小样本气相热化学表格数据、融合**泄漏隔离外推协议**、**闭式物理知识注入**与**失效边界定量诊断**的可复现机器学习评估框架。本文将可解析统计热力学系统定位于**受控模型系统**（Model System，提供 11 位有效数字精确已知的 RRHO 物理公式基线 $b(\mathbf{x})$）：以 NIST-JANAF 第四版 159 个气相三原子分子（100–6000 K，10127 行，23 维输入，7 项热力学目标）作为主训练集，在同源整理的 183 个气相双原子分子表（11652 行，16 维输入）上复核协议可执行性，并基于独立维护的 **Goos–Ruscic–Burcat 第三千年热化学数据库 + NIST CCCBDB** 构建 **40 个严格非 JANAF 气相三原子分子（2470 行，化学计量 0/40 重叠）**完成零重拟合跨库外部验证与物理完备度突破对照。

| 协议 | 划分与隔离机制 | 检验的核心问题 | 主要产物目录 |
|---|---|---|---|
| **$5\times5$ 重复分组嵌套交叉验证（跨分子主基准）** | 5 轮随机种子 × 5 折整分子留出；内层 **3 折分组 × 30 组不截断随机搜索** | 消除单次划分偶然性与选模泄漏，输出 159 分子聚类 95% CI、94 光谱定值主分层与分子块置换检验 | `outputs_split3/nested_cv/` |
| **分子外推三段划分** | 整分子 70 / 15 / 15（111 / 24 / 24 分子，7064 / 1533 / 1530 行，零重叠） | 验证段 30 组搜索选模与同模型保形校准；测试段终评、五模式消融与适用域二维判定 | `outputs_split3/` |
| **温区外推三段划分（双上限，159 分子聚类 CI）** | $<3000$ / $3000\le T<5000$ / $\ge5000$ K（5198 / 3180 / 1749 行） | 同步报告**严格 $<3000$ K（5198 行，无重拟合）**与**重拟合 $<5000$ K（8378 行）**在 159 分子聚类 CI 下的精度落差 | `outputs_split3/`、`nested_cv/temperature_dual/` |
| **随机 8:2 划分（5 轮插值上界）** | 行级随机划分（非泄漏隔离插值上界，5 轮均值 ± SD） | 与 $5\times5$ 嵌套（5 轮均值 ± SD）同口径量化误差放大倍数与跨协议排秩 $\rho$ | `outputs_split3/nested_cv/four_protocols/` |
| **Burcat-40 跨独立数据库外部验证（按配方分层 + 21D 无泄漏）** | 在 JANAF-159 全集拟合，锁定预选模型（†）并零重拟合推理（0/40 重叠） | 按配方（G3B3 / 近纯 RRHO / 非 RRHO）分层解析“跨库归零”，以 21 维去 $\{D_0,D_e\}$ 主评估生成量 | `outputs_split3/external_validation/` |
| **物理完备度与电子壳层突破对照（A–E）** | 在 JANAF-159 5 折分组 CV 与 Burcat-40 上递增引入官方 $g_0^{\mathrm{true}}$ 与 4 项零成本周期表壳层计数 | 定量剥离可迁移基线修正、壳层盲区（Ge$_3$ 15.51→0.69/0.82）与未观测激发态/相关能上限 | `outputs_split3/external_validation/` |

---

## 1. 数据体系与 23 维特征口径

| 项目 | 当前统一口径 |
|---|---|
| 三原子主表 | `data/processed/JANAF_triatomic_master.xlsx`（NIST-JANAF 第四版机读表整理，159 个气相三原子分子，79 线性 / 80 弯曲，100–6000 K 含 298 K 参考点） |
| 清洗缓存表 | `data/processed/triatomic_thermo_clean_janaf159_v5.csv`（**10127 行 × 23 维特征 × 7 项目标**，附 4 条闭式 RRHO 基线与奇偶电子诊断列；SHA-256：`95C7347C3E42F4A17A3F1960A335EA32D8A6656BB26F81867EAC8EA31743C0CB`） |
| 清洗操作 | 修复 `De/eV` 中 384 处非标准空白字符；移除 1 条 298 K 处的 S₃ 异常记录（298 K 逐分子评估涵盖 158 分子）；全表 0 缺失值 |
| 物性审计分层 | 含金属 86、含氢 30；奇数电子开壳层自由基 43（$g_0 \ge 2$）/ 偶数电子 116；光谱定值 94 / 估算常数 65；298 K RRHO 高偏差审计物种 16；CN₂ 重复输入构型异构体对（CNN / NCN）2 |
| 双原子复核表 | `data/processed/JANAF_diatomic_183.xlsx`（同源 NIST-JANAF 整理，183 分子、11652 行、16 维输入，配双原子闭式 RRHO 基线；旧名 `JANAF_doulb_moleculer_183.xlsx` 已保留只读兼容回退） |
| 官方基态简并度溯源表 | `data/processed/janaf159_g0_provenance.csv`（NIST-JANAF 4th Ed. 159/159 分子完整 `g0_true`、激态数与首激发能，检出 19 个偶电子高自旋物种） |
| **Burcat-40 外部验证表** | `data/processed/burcat_external.csv` 与 `burcat_external_provenance.csv`（Goos–Ruscic–Burcat + NIST CCCBDB，**40 个非 JANAF 气相三原子分子、2470 行 × 23 维 × 7 目标，0/40 化学计量重叠**；37 同元素 + 3 未见 Ge；SHA-256：`AE14088E58EC1DC9E323FDB890E68C1BA19F6E75579D15EA4B8B2FCA33C34EF0`） |
| 随文数据副本 | `release/` 目录保存上述三原子主表、Burcat-40 外部表及划分索引的只读副本（Git 中仅提供清单与源路径，详见 [release/README_release.md](release/README_release.md)） |

### 23 维输入特征与七项热力学目标

- **23 维输入特征与 21 维无泄漏生成量口径** = 22 项光谱与组成常数 + 温度 $T$：`De/eV, D0/eV, Ves, Vea, Veb, Be_A, Be_B, Be_C, re1, re2, angle, M, EleX, number1–3, M1–3, Ele1–3, T/K`。由于 Burcat-40 中 $\{D_0,D_e\}$ 由 NASA-7 298 K 绝对焓 $h_{298}$ 经热化学循环推出，三项生成量跨库主评价统一采用剔除 $\{D_0,D_e\}$ 的 **21 维无泄漏特征集**（四条解析曲线使用全 23 维无泄漏）。线性分子 `Be_A = Be_C = 0` 为结构零值。
- **物理基线与特征严格隔离**：所有统计热力学解析配分函数派生量（`cp_harmonic`、`s_harmonic`、`phi_rrho`、`H_rrho` 及奇偶电子简并度修正/一阶非谐扰动基线）**一律保留在特征矩阵之外**，专用于四条解析曲线的闭式 RRHO $\Delta$-ML 残差学习、物理对照与敏感性分解。
- **七项预测目标与恒等式耦合**：
  - 四条可解析曲线（统一启用闭式 RRHO $\Delta$-ML，$\hat{y}=b+g$）：定压摩尔热容 $C_p$（`Cp`）、标准摩尔熵 $S^\circ$（`S`）、自由能函数 $\Phi=-[G-H(T_r)]/T$（`-[G-H(Tr)]/T`，三者单位均为 J·mol⁻¹·K⁻¹）及相对焓增量 $\Delta H=H(T)-H(T_r)$（`H-H(Tr)`，kJ·mol⁻¹）。
  - 三项生成量（直接回归，对照元素锚与原子化能线性基线）：标准生成焓 $\Delta_f H$（`fH`，kJ·mol⁻¹）、标准生成吉布斯自由能 $\Delta_f G$（`fG`，kJ·mol⁻¹）、生成平衡常数对数 $\lg K_f$（`logKf`，无量纲）。
  - 两条热力学恒等式在 10127 行上严格闭合：$S^\circ = \Phi + 1000\,\Delta H/T$（最大残差 0.005 J·mol⁻¹·K⁻¹），$\lg K_f = -1000\,\Delta_f G/(RT\ln 10)$（最大残差 0.069），故七项目标实际约有 5 个独立自由度。

详细审计与公式推导见 [docs/data_audit.md](docs/data_audit.md)、[docs/feature_derivation.md](docs/feature_derivation.md) 与 [docs/feature_redundancy_audit.md](docs/feature_redundancy_audit.md)。

---

## 2. 快速复现命令

```powershell
# 在克隆后的仓库根目录执行
$env:PYTHONPATH = "src"

# 1. 数据清洗、闭式 RRHO 基线与逐分子物性审计（约 15 s）
python run_pipeline.py data --force

# 2. 两套三段划分（四曲线统一 RRHO Δ-ML，每模型 30 组确定性随机超参数搜索）
python run_pipeline.py split3 --force
python run_pipeline.py baselines --force
python run_pipeline.py diagnostics --force
python run_pipeline.py uq --force

# 3. 5×5 重复分组嵌套交叉验证、统一四协议、学习曲线、LOFO/LOEO、双上限温区与嵌套 CV+
python run_pipeline.py nested_cv --force

# 4. 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、奇偶 g0 消融、特征关联核查、五模式注入消融与四曲线敏感性分解
python run_pipeline.py public_benchmarks --force

# 5. 跨段条件斜率稳定性、结构通道分解与稳健性审计
python run_pipeline.py causal_invariance --force
python run_pipeline.py causal_counterfactual --force
python run_pipeline.py causal_robustness --force

# 6. 多任务神经网络原型（分子外推 3 种子，需 PyTorch）
python run_pipeline.py mtl --force
python run_pipeline.py benchmark --force

# 7. 双原子 183 分子跨体系协议复核（主协议：30 组搜索、5 seeds、训练集内中位数填补、train+val 重拟合）
#    与出版级矢量图表生成（含正文 6 主图与全套 SI 补充图）
python tools/revision_diatomic_main.py

# 8. Burcat-40 独立外部验证、配方分层 (★1)、21D 无 D0/De 主结果 (★2)、A–E 破局对照、159 分子 CI 与全文数值核对
#    正文表 5/图 5 由 revision_burcat_tuned_allmodels.py、revision_n2_n3_external.py 与 generate_round3_figures.py 生成；
#    revision_breakthrough_control.py 生成支持信息表 S18 的 A–E 突破对照。
python tools/build_burcat_external_dataset.py
python tools/revision_burcat_tuned.py
python tools/revision_burcat_tuned_allmodels.py
python tools/revision_breakthrough_control.py
python tools/revision_n2_n3_external.py
python tools/revision_n5_n8_n10.py
python tools/round2_recompute.py
python tools/revision_table7_ci.py
python run_pipeline.py integrate --force
python tools/generate_revision_figures.py
python tools/generate_round3_figures.py
python tools/plot_external_burcat40_comparison.py
# 可选，论文源文件未随 Git 仓库发布。路径应指向含 main.tex 和 si.tex 的目录。
python tools/verify_manuscript_numbers.py --paper-dir "../../科研论文产出/Paper/20261212"
```

Git 仓库未包含大体积折外预测、模型和图片。重新计算置信区间前须先运行相应的预测阶段。以下为历史运行耗时，硬件和搜索预算会影响总时间。

全部实验可在单机多核 CPU 环境（8 核 16 线程，16 GB 内存，无 GPU）独立复现：单次三段主流程与诊断约 23.8 min，含 $5\times5$ 嵌套交叉验证与 17+1 行方法对标（3 轮 × 5 折）的完整复现约 116 min（核心脚本亦支持 `--device cuda` / `.venv-gpu` 加速）。

---

## 3. 核心实证结果（第三轮修订 RQ1–RQ3 统一口径）

### 3.1 RQ1：划分协议主导误差量级（1.67–21.84×），模型族差异在分子块置换下不显著

| 目标（单位） | 随机 8:2（5 轮） | $5\times5$ 嵌套（5 轮） | 放大倍数 [95% CI] | 温区逐种子选模次数 | 温区严格 [159 分子 CI] | 温区重拟合 [159 分子 CI] |
|---|---:|---:|---:|---|---:|---:|
| $C_p$ (J·mol⁻¹·K⁻¹) | 0.226 ± 0.016 | 2.298 ± 0.076 | 10.18× [9.46, 10.89] | XGB:5 | 2.376 [1.873, 2.869] | 0.603 [0.458, 0.737] |
| $S^\circ$ (J·mol⁻¹·K⁻¹) | 0.299 ± 0.069 | 6.520 ± 0.197 | 21.84× [17.39, 26.30] | XGB:5 | 1.847 [1.478, 2.232] | 0.480 [0.380, 0.582] |
| $\Phi$ (J·mol⁻¹·K⁻¹) | 0.311 ± 0.059 | 6.057 ± 0.325 | 19.50× [16.15, 22.86] | XGB:5 | 0.910 [0.721, 1.095] | 0.245 [0.195, 0.291] |
| $\Delta H$ (kJ·mol⁻¹) | 0.426 ± 0.043 | 4.537 ± 0.267 | 10.64× [9.54, 11.73] | NN:5 | 6.361 [5.237, 7.534] | 1.987 [1.636, 2.371] |
| $\Delta_f H$ (kJ·mol⁻¹) | 22.75 ± 3.00 | 149.18 ± 4.47 | 6.56× [5.78, 7.33] | NN:5 | 228.11 [197.29, 257.18] | 135.67 [105.94, 166.16] |
| $\Delta_f G$ (kJ·mol⁻¹) | 10.29 ± 0.39 | 130.45 ± 1.51 | 12.68× [12.24, 13.12] | NN:5 | 142.75 [126.20, 158.89] | 36.81 [30.72, 43.96] |
| $\lg K_f$ (无量纲) | 7.047 ± 1.124 | 11.787 ± 0.533 | 1.67× [1.43, 1.92] | XGB:3; NN:2 | 2.312 [1.948, 2.691] | 1.806 [1.573, 2.065] |

随机与嵌套列给出 5 轮 RMSE 的均值和样本标准差。放大倍数为两列未舍入均值之比，95% 区间采用两组独立的一阶正态近似。温区选模次数记录各种子分别选模的结果。温区两列 RMSE 则固定种子 42 选出的模型族（logKf 为 NN），先平均五个种子的预测，再按分子抽样估计区间。排秩相关按 5 轮或 5 种子的平均 RMSE 计算，28 个名次之间存在依赖，常规 p 值仅作描述。

- **协议主导误差量级与部分排秩保留**：嵌套外推（内层 3 折分组 × 30 组不截断搜索）使误差放大 **1.67–21.84×**；随机 vs 嵌套跨分子排秩保留中等正相关 $\rho = +0.514\;[+0.314, +0.686]\;(p=0.0051)$，而随机/嵌套 vs 温区严格相关降至 $-0.029$ / $-0.057$（$p=0.885$ / $0.773$）。159 分子块置换检验（`molecule_block_permutation.csv`）确认四类学习器总体差异不显著（$Q=0.0128, p_{\mathrm{perm}}=0.2614$；平均秩 RF `2.443`、HGB `2.445`、XGB `2.545`、NN `2.567`，两两 Holm $p=0.727\text{–}1.000$）。
- **94 光谱定值主结果与 298 K 化学精度**（`nested_cv_provenance_stratified.csv`）：全库 159 嵌套池化 RMSE 为 $C_p 2.299, S^\circ 6.523, \Phi 6.063, \Delta H 4.543$；94 个光谱定值主子集四曲线均优于 $L_0$（增益 $+11.0\%$ 至 $+20.6\%$），298 K 达标率 $C_p$ **94.3%**、$S^\circ$ **72.2%**、$\Phi$ **71.5%**，而生成量化学精度仅 **2.5%–3.8%**。

### 3.2 RQ2：零泄漏奇偶 $g_0^{\mathrm{par}}$、3×5 2×2 析因与五模式伪偏移退化

- **零泄漏 $g_0^{\mathrm{par}}=2$ 增益**：43 个开壳层自由基在五折分组外推下 $S^\circ$ RMSE 降 **31.8%**（5.267→3.591），$\Phi$ 降 **23.4%**（4.893→3.748），全库 MAE 降 22.5%–24.0%。
- **3 轮 × 5 折公开方法与 2×2 析因对标**（`public_methods_summary.csv`）：岭回归 23D 取得最低 $C_p$（2.186），34D（附带 RRHO 描述符）使岭回归 $S^\circ$ 降至 6.790、$\Delta$-ML XGB 在 $S^\circ/\Phi/\Delta H$ 达 **6.089 / 5.598 / 4.275**；21D 无 $\{D_0,D_e\}$ XGB 生成量为 `163.7 / 149.3 / 11.93`；MT-TCNN 将闭合 MAE 较 XGB 降低 **41.6%**（0.595→0.348）。
- **五模式注入消融（RF 与 NN 双基座共同验证）**：无论 RF 还是 NN，模式 IV 双层叠加均因构造性伪偏移占残差信号 **63%–72%**（分子）与 **80%–90%**（温区，负相关 $-0.78$ 至 $-0.98$）而全面退化。

### 3.3 RQ3：Burcat-40 分层跨库验证、21D 无泄漏主结果与 A–E 物理破局

详见 `outputs_split3/external_validation/report_external_burcat40.md` 与 `burcat40_source_stratified.csv`、`burcat40_formation_no_d0de.csv`、`breakthrough_control_*.csv`。

- **23D 曲线预选外推与配方分层（★1）**：锁定预选家族（`Cp→RF†`, `S/Φ→HGB†`, `ΔH→XGB†`）外部/嵌套比为 **0.99–2.83×**（`Cp 6.116`, `S° 7.337`, `Φ 5.997`, `ΔH 12.875`）。按分子全温区热容 RRHO 误差分层后（阈值 0.25，使用观测目标，仅供事后诊断，G3B3 来源分组可与之重叠）：G3B3（10）与近纯 RRHO（23）因 $L_0$ 误差仅 `0.068–0.072` 而遭残差学习惩罚（$C_p$ `-2096.6%` / `-2919.9%`），而**非 RRHO 含修正子集（17）实现温和正迁移**（$C_p +4.3\%, S^\circ +11.6\%, \Phi +11.3\%$；37 同元素 $S^\circ/\Phi +14.4\%/+14.2\%$）。
- **21 维无泄漏生成量主结果（★2）**：剔除由 NASA-7 $h_{298}$ 推出的 $\{D_0,D_e\}$ 后，Burcat-40 XGB$^\dagger$ 主结果为 $\Delta_f H = \mathbf{217.0}\;[174.1, 258.2]\;\mathrm{kJ\cdot mol^{-1}}$（$R^2=0.634$）、$\Delta_f G = \mathbf{211.2}\;[150.3, 268.1]$、$\lg K_f = \mathbf{16.28}\;[11.53, 20.64]$。
- **跨库 $g_0^{\mathrm{par}}$ 迁移与 A–E 壳层破局**：零泄漏 $g_0^{\mathrm{par}}=2$ 使 Burcat 解析 $L_0$ $S^\circ/\Phi$ 分别降 **20.1% / 36.2%**（至 `6.199 / 3.768`），官方 $g_0^{\mathrm{true}}$ 进一步降至 `5.678 / 3.005`（$\mathrm{C}_2\mathrm{O}$ 由 `11.16/9.76` 降至 `2.55/0.90`）；4 项周期表壳层计数将未见元素 Ge$_3$ 树模型过修正峰值从 `14.07–15.51` 消除至 **0.82–1.74**（D 档）与 **0.69–1.31**（E 档），而高激发 5 物种 $C_p$ 仍受限于未观测激发态（`16.93–17.33`）。

### 3.4 失效边界、保形不确定度、CN₂ 5 轮去重与双原子复核

- **5 轮 $\mathrm{CN}_2$ 去重与特征消融**：5 轮重复消除了单分划方差假象，去重使 $\Delta_f H$ 单调微降（`158.2 → 157.9 → 154.5`）；保形校准在分子三段的实测覆盖率为 `0.866–0.922`（CV+ `0.892–0.899`），但在严格温区偏移下跌至 `0.578–0.823`；`z_5NN>1.5` 单一拒答捕获熵目标覆盖率低于 50% 的分子 `0/3`；183 双原子复核与斜率稳定性功效边界见 SI 表~S21 及补充诊断节。

---

## 4. 代码与目录结构

```text
run_pipeline.py                      # 统一 CLI（data/split3/baselines/diagnostics/uq/
                                     #   nested_cv/public_benchmarks/mtl/integrate/
                                     #   causal_invariance/causal_counterfactual/causal_robustness）
src/triatomic_thermo/
  config.py                          # 路径、23 维特征、七项目标、四曲线残差配置
  data_loader.py / data_authenticity.py  # 数据读取、清洗、闭合核查与逐分子审计表
  feature_builder.py                 # 23 维基础特征、折内中位数填补与可选周期表电子壳层衍生描述符
  statistical_thermo.py              # 闭式 RRHO（含 Stirling 修正）、奇偶 g0 与一阶 Morse 非谐
  data_splitter.py                   # 随机 8:2、整分子分组、分子/温区三段切分
  model_zoo.py / tuning.py           # RF/HGB/XGB/NN 与 30 组确定性随机超参数搜索
  residual.py / trainer.py           # 四曲线统一闭式 RRHO Δ-ML 与评估落盘
  nested_cv.py                       # 5×5 重复分组嵌套交叉验证、Wilcoxon/Friedman、LOFO/LOEO、双上限温区与 CV+
  public_benchmarks.py               # 17+1 行公开方法 2×2 析因对标、特征关联消融、五模式注入消融与四曲线敏感性分解
  baselines.py / uplift.py           # RRHO / 元素锚 / NASA-7 物理基线与增益统计
  diagnostics.py / uq.py             # 误差分解、同模型分裂保形校准、分布外距离与风险—覆盖曲线
  mtl.py / lnq_layer.py              # 3 种子多任务原型与输出层配分函数参数化
  causal_invariance.py / causal_counterfactual.py / causal_robustness.py
  integrated.py / benchmark.py       # 综合报告与目录索引生成
  plotting/                          # 模块化绘图工具集
tools/
  build_burcat_external_dataset.py   # 构建 Goos–Ruscic–Burcat 40 分子独立外部表与溯源审计表
  diatomic_extended.py               # 历史入口（单种子/dropna 旧协议），仅保留作对照
  diatomic_portability.py            # 历史入口（单种子/4 组网格，16 维双原子特征），仅保留作对照
  revision_diatomic_main.py          # 183 个双原子分子主协议复核（30 组搜索/5 seeds/train+val 重拟合）
  external_validation_template.py    # 独立外部数据库（Burcat-40 / ATcT）默认超参基线入口；主结果见 revision_burcat_tuned_allmodels.py
  revision_burcat_tuned.py           # Burcat-40 预选模型族对照（分离 pooled-best 与 mode 变体）
  revision_burcat_tuned_allmodels.py # Burcat-40 调优超参 + 全 4 模型 + g0_par 对照
  revision_breakthrough_control.py   # A–E 物理完备度（g0_true）与周期表电子壳层突破性对照
  generate_revision_figures.py       # 生成出版级矢量图表（含正文与 SI 图件，并调用二轮升级图）
  round2_recompute.py                # M1 5轮匹配四协议、M2 159分子块置换、M3 全4模型无选模泄漏外部表
  generate_round2_figures.py         # 二轮出版级图件（数据全景图、分子块置换、5轮斜率图、Burcat全4模型）
  revision_n2_n3_external.py         # 三轮修订 N2/N3：Burcat 21D 无 D0/De 主口径、配方分层 (★1) 与 JANAF 94/65 分层
  revision_n5_n8_n10.py              # 三轮修订 N5/N8/N10：温区 159 分子聚类 CI 与四协议排名相关性区间
  generate_round3_figures.py         # 生成正文最终 6 张核心图（fig01_workflow_panorama..fig06_deployment_diagnostics）
  plot_external_burcat40_comparison.py # 跨独立数据库 Burcat-40 对照图（含 21D 无泄漏主口径与 g0_par）
  verify_manuscript_numbers.py       # 四协议表逐列核对，其余正文与 SI 数字按参考数值集合筛查
docs/                                # data_audit.md / feature_derivation.md / feature_redundancy_audit.md / causal_methods.md
release/                             # 随文只读数据副本（MIT 代码 / CC BY 4.0 衍生整理表）与 SHA-256 校验说明
tests/                               # 自动化测试与报告一致性检查
```

---

## 5. 适用条件与测试验证

### 适用条件与统计解读口径

1. 三段划分中验证集兼用于选模与校准，且同分子的温度行相关。分子外推与温区外推的覆盖率均为实测诊断值，不能据此承诺新分子的有限样本覆盖率。
2. SHAP 归因、跨段条件斜率稳定性与物理基线敏感性分解刻画模型的关联结构及解析/残差通道贡献（未进入 RRHO 解析式的特征满足 $w_f \equiv 0$）。
3. 输出层配分函数参数化覆盖四条解析曲线并通过解析求导实现构造性恒等式闭合；多任务神经网络原型在 3 个随机种子上提供多输出结构参照。
4. 主训练与交叉验证基于 NIST-JANAF 第四版三原子（159 分子）与双原子（183 分子）表，跨独立数据库泛化边界已通过 Goos–Ruscic–Burcat 40 分子（0/40 重叠）零重拟合测试直接定量验证。
5. 跨段条件斜率稳定性判据输出可判与不可判两类区域，其分辨力对应 159 个独立分子的统计自由度。

### 自动化验证测试

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q tests
```

测试覆盖划分零重叠、热力学恒等式闭合、闭式 RRHO 微分自洽（$<10^{-10}$）、对称数判定、同模型保形对齐、JANAF-159 官方 `g0_true` 完整溯源（$g_0^{\mathrm{true}} \ge g_0^{\mathrm{par}}$）及周期表电子壳层特征完备性。
