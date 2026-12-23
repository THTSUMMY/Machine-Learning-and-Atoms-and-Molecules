# 面向小样本热化学数据的机器学习评估协议、物理知识注入与失效边界研究

气相三原子分子的闭式 RRHO 曲线为检验评估协议、物理基线与跨库误差提供共同参照。内部数据为 NIST-JANAF 159 个分子，外部为 Burcat 40 个分子。结果见[综合报告](outputs_split3/report_integrated.md)和[逐折、逐种子与外部分组数据](outputs_split3/controlled_review/)。

| 协议 | 划分与隔离机制 | 检验的核心问题 | 主要产物目录 |
|---|---|---|---|
| **$5\times5$ 重复分组嵌套交叉验证（跨分子主基准）** | 5 轮随机种子 × 5 折整分子留出；内层 **3 折分组 × 30 组随机搜索** | 消除单次划分偶然性与选模泄漏，输出 159 分子聚类 95% CI、94 光谱定值主分层与分子块置换检验 | `outputs_split3/nested_cv/` |
| **分子外推三段划分** | 整分子 70 / 15 / 15（111 / 24 / 24 分子，7064 / 1533 / 1530 行，零重叠） | 验证段 30 组搜索选模与同模型保形校准；测试段终评、五模式消融与实测覆盖率 | `outputs_split3/` |
| **温区外推三段划分（双上限，159 分子聚类 CI）** | $<3000$ / $3000\le T<5000$ / $\ge5000$ K（5198 / 3180 / 1749 行） | 同步报告**严格 $<3000$ K（5198 行，无重拟合）**与**重拟合 $<5000$ K（8378 行）**在 159 分子聚类 CI 下的精度落差 | `outputs_split3/`、`nested_cv/temperature_dual/` |
| 同预算随机行与整分子 | 5 轮 5 折，逐折匹配行数和种子，每族固定同一组参数 | 表 2 与图 3 的同族误差比 | `outputs_split3/controlled_review/` |
| Burcat-40 | 锁定 JANAF 模型族和超参数，全目标去除两项解离能 | 按文献标记、元素和几何来源分层，与解析、线性和直接回归对照 | `outputs_split3/controlled_review/` |
| A–E 扩展实验 | 从含解离能的 23 维出发，A–C 为 23 维，D 为 27 维，E 为 28 维 | 表 S18 和正文图 6，生成量仅用于敏感性分析 | `outputs_split3/external_validation/` |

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

- **23 维输入特征与 21 维外部输入** = 22 项光谱与组成常数 + 温度 $T$：`De/eV, D0/eV, Ves, Vea, Veb, Be_A, Be_B, Be_C, re1, re2, angle, M, EleX, number1–3, M1–3, Ele1–3, T/K`。JANAF 中 $D_0$ 来源于 NIST-JANAF 数据表；由于 Burcat-40 中 $D_0$ 由 NASA-7 298 K 绝对焓 $h_{298}$ 经热化学循环推出，表 5 与图 5 的外部主分析对七项目标均使用删除 $D_0, D_e$ 两列的 21 维输入。
- **物理基线与特征严格隔离**：所有统计热力学解析配分函数派生量（`cp_harmonic`、`s_harmonic`、`phi_rrho`、`H_rrho` 及奇偶电子简并度修正/一阶非谐扰动基线）**一律保留在特征矩阵之外**，专用于四条解析曲线的闭式 RRHO $\Delta$-ML 残差学习、物理对照与敏感性分解。
- **七项预测目标与恒等式耦合**：
  - 四条可解析曲线（统一启用闭式 RRHO $\Delta$-ML，$\hat{y}=b+g$）：定压摩尔热容 $C_p$（`Cp`）、标准摩尔熵 $S^\circ$（`S`）、自由能函数 $\Phi=-[G-H(T_r)]/T$（`-[G-H(Tr)]/T`，三者单位均为 J·mol⁻¹·K⁻¹）及相对焓增量 $\Delta H=H(T)-H(T_r)$（`H-H(Tr)`，kJ·mol⁻¹）。
  - 三项生成量（直接回归，外部主分析对照标准化岭回归）：标准生成焓 $\Delta_f H$（`fH`，kJ·mol⁻¹）、标准生成吉布斯自由能 $\Delta_f G$（`fG`，kJ·mol⁻¹）、生成平衡常数对数 $\lg K_f$（`logKf`，无量纲）。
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

# 3. 5×5 重复分组嵌套交叉验证、统一四协议、学习曲线、LOFO/LOEO、双上限温区与 5×5 折外留一折校准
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

# 8. Burcat 来源、扩展特征、内部对标与分层统计


python tools/build_burcat_external_dataset.py
python tools/revision_burcat_tuned.py
python tools/revision_burcat_tuned_allmodels.py
python tools/revision_breakthrough_control.py
python tools/revision_n2_n3_external.py
python tools/revision_n5_n8_n10.py
python tools/round2_recompute.py
python tools/revision_table7_ci.py

python tools/generate_revision_figures.py
python tools/review_budget.py --jobs 8
python tools/ablation_injection_multibase_split3.py
python tools/review_replacement.py
python tools/review_external.py
python run_pipeline.py integrate --force
python tools/generate_round3_figures.py --examples
python tools/plot_external_burcat40_comparison.py
# 可选，论文源文件未随 Git 仓库发布。路径应指向含 main.tex 和 si.tex 的目录。
python tools/verify_manuscript_numbers.py --paper-dir "path/to/paper"
```

Git 仓库未包含大体积折外预测、模型和图片。重新计算置信区间前须先运行相应的预测阶段。以下为历史运行耗时，硬件和搜索预算会影响总时间。

表 5 的 XGB 固定使用 CPU 单线程。表 S19 中的 CUDA 对照需要支持 CUDA 的 XGBoost。运行扩展实验脚本前，在独立 PowerShell 会话中设置 `$env:TRIATOMIC_XGB_GPU="1"` 可请求 CUDA。核对已发布的后端差异可单独运行 `python tools/review_external.py --audit-xgb`，结果写入 [xgb_backend_audit.csv](outputs_split3/controlled_review/xgb_backend_audit.csv)，不改写主表。

---

## 3. 主要结果

**划分协议**　固定每族首组候选配置，随机行与整分子每轮都有 10127 个折外预测。28 组同族误差比为 1.70–19.77，按 159 个分子配对重采样 2000 次。温区测试集相同，逐种子计分后平均。另做嵌套调参。五个核心目标的分子块置换 p 为 0.2614，加入 Φ 与 lg Kf 后为 0.0001。

**物理知识注入**　图 4a、b 比较单位简并度与电子奇偶修正。表 4、图 4c、d 和表 S15 统一使用 [RF 与 NN 五模式实验](outputs_split3/ablation_injection_multibase/summary.md)。模式 II 的平均 RMSE 在 24 组中均低于直接回归，模式 IV 在 23 组中高于 II。例外是严格温区 RF 焓增量，II → IV 为 7.930 → 3.521 kJ/mol。表 S16 的[独立交叉替换](outputs_split3/controlled_review/replacement_summary.csv)为 BB → FF 7.929 → 3.520，训练扣除项固定时复用二阶段预测。两次独立拟合分别汇总。

**基线差值**　表 S17 在每个种子计算 RMS(B−F_OOF)/RMS(y−B) 再取均值，训练折外 24 组为 44%–97%。[种子 42 的 RF 测试诊断](outputs_split3/ablation_injection/summary.md)使用重拟合的 F，分子与严格温区分别为 62.7%–71.5% 和 80.1%–90.4%。两项可以相关，该比值不代表方差贡献。

**外部基线**　表 5 与图 5 只取 [review_external.py](tools/review_external.py) 生成的 [external_summary.csv](outputs_split3/controlled_review/external_summary.csv)。四条曲线相对奇偶 RRHO 的 RMSE 差依次为 +0.007、+1.340、+1.850 和 +0.179，只有 Φ 的逐项配对区间不含零。文献含 G3B3 标记的 10 个分子都在热容误差低于 0.25 的 23 个分子中，详见[交叉计数](docs/data_audit.md)。

生成量按 ΔfH、ΔfG、lg Kf 排列。21 维直接 XGB 使用 JANAF 各族 25 个外折最优配置的众数、种子 42、CPU 单线程，得到 **239.001 / 211.109 / 16.895**。同参数 CUDA 得到 **216.970 / 211.240 / 16.280**，列入表 S19。23 维含解离能的 CUDA 扩展结果为 238.657 / 197.332 / 17.014。详见[后端复核及分层说明](outputs_split3/external_validation/report_external_burcat40.md)。

**失效边界**　名义 90% 区间在整分子与严格温区的实测覆盖率分别为 0.866–0.922 和 0.578–0.823（正文图 7）。正文图 6 展示 MoBr₂、C₂O、GeCl₂ 和 BrOBr 的热容或熵曲线。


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
  nested_cv.py                       # 5×5 重复分组嵌套交叉验证、Wilcoxon/Friedman、LOFO/LOEO、双上限温区与折外留一折校准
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
  external_validation_template.py    # 独立外部数据库（Burcat-40 / ATcT）默认超参基线入口；主结果见 review_external.py
  revision_burcat_tuned.py           # Burcat-40 预选模型族对照（分离 pooled-best 与 mode 变体）
  revision_burcat_tuned_allmodels.py # Burcat-40 调优超参 + 全 4 模型 + g0_par 对照
  revision_breakthrough_control.py   # A–E 物理完备度（g0_true）与周期表电子壳层补充对照
  generate_revision_figures.py       # 生成出版级矢量图表（含正文与 SI 图件，并调用二轮升级图）
  round2_recompute.py                # M1 5轮匹配四协议、M2 159分子块置换、M3 全4模型无选模泄漏外部表
  generate_round2_figures.py         # 二轮出版级图件（数据全景图、分子块置换、5轮斜率图、Burcat全4模型）
  revision_n2_n3_external.py         # Burcat 扩展对照与事后分层 与 JANAF 94/65 分层
  revision_n5_n8_n10.py              # 三轮修订 N5/N8/N10：温区 159 分子聚类 CI 与四协议排名相关性区间
  generate_round3_figures.py         # 生成正文最终 6 张核心图（fig01_workflow_panorama..fig06_empirical_coverage）
  plot_external_burcat40_comparison.py # 跨独立数据库 Burcat-40 对照图（含 21D 生成量与 g0_par）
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
3. 输出层配分函数参数化覆盖四条解析曲线，通过积分和恒等式构造焓增量及自由能函数；多任务神经网络原型在 3 个随机种子上提供多输出结构参照。
4. 主训练与交叉验证基于 NIST-JANAF 第四版三原子（159 分子）与双原子（183 分子）表，跨独立数据库泛化边界已通过 Goos–Ruscic–Burcat 40 分子（0/40 重叠）零重拟合测试直接定量验证。
5. 跨段条件斜率稳定性判据输出可判与不可判两类区域，其分辨力对应 159 个独立分子的统计自由度。

### 自动化验证测试

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q tests
```

测试覆盖划分零重叠、热力学恒等式闭合、闭式 RRHO 微分自洽（$<10^{-10}$）、对称数判定、同模型保形对齐、JANAF-159 官方 `g0_true` 完整溯源（$g_0^{\mathrm{true}} \ge g_0^{\mathrm{par}}$）及周期表电子壳层特征完备性。
