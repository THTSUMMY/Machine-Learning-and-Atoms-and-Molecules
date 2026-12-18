# 机制诊断模块：跨段条件斜率稳定性与物理基线敏感性分解

本文档说明三项机制诊断阶段——`causal_invariance`（跨段条件斜率稳定性）、`causal_counterfactual`（结构扰动与残差通道分解）以及 `public_benchmarks.run_sensitivity_comparison()`（全四曲线物理基线敏感性分解及与置换重要性/偏依赖/近似一阶 Sobol 指数的排序对照）——的公式、统计假设、阈值含义、适用范围与复现命令。历史阶段验收记录见 `outputs_split3/causal/VALIDATION.md`，特征与闭式 RRHO 基线定义见 [feature_derivation.md](feature_derivation.md)。

## 0. 一句话适用范围

上述工具提供两类**可量化、可复算的机制诊断证据**：（A）单变量条件斜率在训练段与测试段之间的跨段稳定性（输出 161 格“可判稳健 / 漂移 / 统计不可判”地图，与多环境不变因果预测 ICP 相区分）；（B）在显式闭式 RRHO 物理基线 $\hat{y}=b(\mathbf{x})+g(\mathbf{x})$ 下，对光谱常数施加局部扰动后的解析基线通道占比 $w_f$ 与学习残差通道分解。三者刻画模型关联结构与局部敏感度特征，不作随机化意义下的物理因果断言。

## 1. 任务 A：不变性证据（`causal_invariance`）

### 1.1 为什么用不变性而不是因果发现

独立分子只有 159 个（训练 111 / 验证 24 / 测试 24）、目标间由热力学恒等式耦合（约 5 个独立自由度），
在这个规模上跑全图因果发现（PC/GES 等）没有可辨识性保证。因此采用"最小假设"路线：
**只检验条件关系的跨段稳定性**，不声称方向、不声称无混杂。

### 1.2 单变量条件模型

对每个 `(protocol, target, feature)`，在训练段与测试段**各拟合一次同一函数形式**

$$
y = \alpha + \beta_f\,x_f + \varepsilon ,\qquad \hat\beta_f=\frac{\sum_i (x_{fi}-\bar x_f)(y_i-\bar y)}{\sum_i (x_{fi}-\bar x_f)^2}
$$

（`sklearn.LinearRegression`，`fit_intercept=True`；标准化只用于矩阵构造，β 与 R² 都在原始尺度上解释）。
同一函数形式在两段各估一次，是"同一模型、不同数据段"的最小对照：
若条件关系稳定，两段的 β 应当一致；不一致即说明该关系依赖于所处的温区/分子集合。

### 1.3 不变性度量

$$
\Delta\beta=\frac{|\beta_{\rm te}-\beta_{\rm tr}|}{\max(|\beta_{\rm tr}|,\varepsilon)},\qquad \varepsilon=10^{-8}
$$

同时记录两段 $R^2$ 与样本数。分母取 `max(|β_tr|, ε)` 而不用 `|β_tr|`，是为了避免
"训练段 β≈0、测试段 β 明显非零"被除爆成 inf —— 这种情形会得到很大的 Δβ（被正确判为不稳定），
而不是 NaN。

### 1.4 分子聚类 bootstrap（1000 次，固定种子）

同一分子的行共享光谱常数，是强相关样本，逐行重采样会低估不确定性。因此：

- 以 `molecule` 为簇（整分子重采样），`B = C.CAUSAL_BOOTSTRAP`（默认 1000），种子 `C.RANDOM_STATE`；
- 每次同时重采训练段与测试段分子，各自重估 β，得到 1000 个 Δβ\*，取 **5%–95% 分位** 作为 90% 区间；
- 区间只覆盖"分子抽样"这一层不确定性（不含模型选择、不含温度点抽样），报告中如实标注。

### 1.5 阈值 0.25 的含义：它是预设容忍度，不是显著性水平

`C.CAUSAL_THRESHOLD = 0.25` 是**预设的相对漂移容忍度**（可改）。它是否"够严"取决于
零假设下 Δβ 的分布，而这一点可以直接算：`tools/causal_noise_floor.py` 保持真实的
训练/测试行数，把**整块单元**随机重划分（molecule3 按分子、temperature3 按 `T/K` 值），
200 次、seed=42，重估 Δβ，取 90% 分位作为"零假设地板"。实测：

| 协议 | 单元 | 观测 Δβ | 重划分 90% 分位（地板） | 读数 |
|---|---|---|---|---|
| molecule3 | `ΔH` ← `T/K` | 0.0042 | 0.0198 | 观测 ≪ 地板 → 判据有功效 |
| molecule3 | `fH` ← `Δχ` | 0.0146 | 0.4057 | 地板 ≫ 阈值 → 判据无功效 |
| molecule3 | `fG` ← `Δχ` | 0.2146 | 0.5673 | 同上 |
| molecule3 | `logKf` ← `Δχ` | 0.0758 | 0.4544 | 同上 |
| temperature3 | `ΔH` ← `T/K` | 0.0840 | 0.0121 | 观测 > 地板，但远小于阈值 |
| temperature3 | `fG` ← `Δχ` | 0.4465 | 0.1315 | 观测 ≫ 地板 → 真不稳定 |
| temperature3 | `logKf` ← `Δχ` | 0.9373 | 0.9728 | 观测 ≈ 地板 → 不可分辨 |

两种协议的差别本身就说明问题：分子协议把整分子搬到测试段，跨分子斜率差异大，
Δβ 的抽样波动因此很大（0.40–0.57）；温区协议整片搬迁，共享分子，地板小得多（0.05–0.13）。
**读法**：对温度这类分子内变异型变量，0.25 足够严；对 Δχ 这类组间描述符，
molecule3 的地板已超过阈值本身 —— 此时 `Δβ<0.25` **不能**当作稳定性证据。
Δβ 是比率统计量，`boot_median`（CSV 里的重采样中位数）含真实段间差异，
**不是**零假设分布，报告表格里只作为"该格的量级参照"。

### 1.6 偏相关与"稳定代理"判别

对**每一行**都计算控制变量集 `C.CAUSAL_PARTIAL_CONTROLS`（默认 `["T/K","M"]`）后的偏相关
（落在 `pcorr_train`/`pcorr_test`/`pcorr_ratio` 列；角色判定只在生成量 `fH`/`fG`/`logKf` 上使用它）：

$$
r_{f\cdot c}=\frac{\mathrm{corr}(\hat e_f,\hat e_y)}{1}\quad\text{其中}\ \hat e_f,\hat e_y\ \text{为}\ f,y\ \text{对}\ c\ \text{回归的残差}
$$

并在 train / test 两段分别计算（`scipy.stats.pearsonr` 给 p 值）。
判定"稳定代理、非不变驱动"的信号是：β 稳定（Δβ 小）但偏相关在测试段**符号反转**，
或 $|r_{\rm te}|\le \frac12|r_{\rm tr}|$。

### 1.7 role 判定顺序（与代码一致）

1. `std(x_f) < 1e-12` 或任一段 `n < 30`（`CAUSAL_MIN_N`）→ `weak`（数值边界，不参与推断）；
2. 两段 $R^2$ 都 `< 0.02`（`CAUSAL_MIN_R2`）→ `weak`（条件均值几乎不随该特征变化）；
3. 点估计 $\Delta\beta\le0.25$ **且** 区间上限 $\le0.25$ → `invariant_driver`；
4. 偏相关出现断裂信号（测试段符号反转，或 $|r_{\rm te}|\le 0.5\,|r_{\rm tr}|$）→ `stable_proxy_non_causal`；
5. 其余 → `unstable_proxy`。

第 3 步要求"点估计与区间上限双过"，因此会出现大量"点稳定但区间未过"的单元格
（两协议合计 89 格：molecule3 71 + temperature3 18）：这些单元格**不能**写成"不变"，这正是独立分子只有 159 个（测试段仅 24 个分子）的代价。

### 1.8 本次实测（可直接引用）

| 协议 | 单元 | Δβ | 90% 区间 | role |
|---|---|---|---|---|
| molecule3 | `ΔH` ← `T/K` | **0.0042** | [0.0008, 0.0254] | `invariant_driver` |
| temperature3 | `ΔH` ← `T/K` | **0.0840** | [0.0744, 0.0942] | `invariant_driver` |
| molecule3 | `fH` ← `Δχ` | 0.0146 | [0.0220, 0.6102] | `unstable_proxy` |
| molecule3 | `fG` ← `Δχ` | 0.2146 | [0.0257, 0.8052] | `unstable_proxy` |
| molecule3 | `logKf` ← `Δχ` | 0.0758 | [0.0220, 0.5735] | `unstable_proxy` |

两协议同时判为 `invariant_driver` 的只有 3 格：`ΔH`←`T/K`、`S`←`re2/ Å`、
`-[G-H(Tr)]/T`←`re2/ Å`。**没有任何一格拿到 `stable_proxy_non_causal`**：
Δχ 的 Δβ 点估计虽小，但 bootstrap 区间上限在 6/6 情形都超过 0.25，
且偏相关在测试段 6/6 都没有反转（比值 0.58–0.94）。这是**负结果**，按 1.5 的噪声地板解释
（Δχ 与生成量的关系本就接近抽样波动），论文里应写成"稳定性未被证实"，
而不是"已证明 Δχ 是代理"。

### 1.9 限制

- 只检验**边际**条件关系 $y=\alpha+\beta x_f$，不控制其他特征；多变量不变性需要更大的样本才能做。
- 两段样本不独立（同一批分子的不同温度行），bootstrap 已按分子聚类，但仍假设分子间独立。
- Δβ 对"尺度"敏感：特征单位换了 β 变、Δβ 不变（比值），但 |β| 的解释要带单位。
- 阈值 0.25 是预设值，`fG` 类弱关系的噪声地板高于它（见 1.5）。

## 2. 任务 B：结构因果模型的反事实（`causal_counterfactual`）

### 2.1 SCM 定义

把"物理结构 + 学习残差"写成显式结构方程

$$
y = b(x) + g(x),\qquad
b(x)=\text{RRHO 结构项},\quad g(x)=\text{最优模型的残差通道}
$$

- $b$：`statistical_thermo.build_physics_features()` 给出的闭式 RRHO 解析基线，当前统一覆盖全部四条解析曲线（`Cp` 用 `cp_harmonic`、`S` 用 `s_harmonic`、`-[G-H(Tr)]/T` 用 `phi_rrho`、`H-H(Tr)` 用 `H_rrho`，见 `residual.RESIDUAL_BASELINE`）。四条曲线的全 23 维 $\pm 10\%$ 物理基线通道占比 $w_f = \mathbb{E}[|\Delta b_f|]/(\mathbb{E}[|\Delta b_f|]+\mathbb{E}[|\Delta g_f|])$ 及与置换重要性、偏依赖（PDP/ICE）、近似一阶 Sobol 指数的排序对照落盘于 `outputs_split3/public_benchmarks/sensitivity_compare/`。
- $g$：从 `best_models_{protocol}.csv` 找到该目标的 `path`，`joblib.load` 读出
  `ResidualRegressor`（内含 `TransformedTargetRegressor` + 标准化管线），
  **不重训**，直接预测。

### 2.2 do 算子与反事实效应

对 ν₁（`Ves/cm^-1`）做结构干预：

$$
x_{\rm cf}=x\ \text{（其余特征不动）},\quad (x_{\rm cf})_{\nu_1}=\nu_1(1+\delta),\quad
\delta\in\{-0.10,-0.05,+0.05,+0.10\}
$$

$$
{\rm CE}_{\nu_1\to y}(T)=\underbrace{b(x_{\rm cf})-b(x)}_{\Delta b}+\underbrace{g(x_{\rm cf})-g(x)}_{\Delta g}
$$

加性校验 `|Δb+Δg−CE| < 1e-6` 对每个 (分子, T, δ) 都执行，失败**抛错**而不是静默跳过。
本次实测 144 次校验，最大偏差 1.44e-14（molecule3）/ 3.61e-15（temperature3）。

`rank_cf` / `rank_shap` 是为了把"结构视角"与"相关视角"放到同一把尺子上：
在同一 (分子, T, δ) 行内，对全部 23 个特征各跑一次单特征干预（避免双重干预的交互混淆），
按 $|{\rm CE}|$ 排名得 `rank_cf`（1 = 结构效应最大）；按 SHAP CSV 的 $|{\rm shap\_value}|$
排名得 `rank_shap`。两者差异即"因果视角 vs 相关视角"的量化。

### 2.3 识别假设（必须与结果同时声明）

1. **可干预性**：光谱常数 $\nu_1$ 可被外部干预，且干预不改变其余变量（分子、温度、其余光谱常数）；
   现实中对应"换一个同位素/同系物"这类受限干预，不是实验室自由旋钮。
2. **残差结构不变性**：$g$ 在干预下保持不变，即 $g(x_{\rm cf})$ 用的是同一个学到的映射。
   这是把 $g$ 当结构项的关键假设，无法从观测数据检验。
3. **无未观测混杂**：不存在同时影响 $\nu_1$ 与 $Cp$、且未被 $x$ 记录的变量。
4. **结构项正确**：RRHO 的谐振近似对高温弯曲模式有已知偏差，$b$ 的误差会整体进入 CE。

任何一条不成立，CE 就只能读作"在该模型结构下的推断"，不能读作实验可复现的物理效应。

### 2.4 本次实测（直接引用）

- 主表 384 行 = 3 分子 × 64 温度点 × 2 δ；网格 9216 行 = 3 × 64 × 24 × 2（24 = 23 特征 + ν₁ 的 ±5%）。
- ν₁ 的物理通道占比 $\overline{|\Delta b|/(|\Delta b|+|\Delta g|)}=0.826$（molecule3）、0.798（temperature3）；
  分分子 BaBr2 0.88 / KOH 0.79 / MoBr2 0.86。
- **对 `Cp`，19 个特征的 Δb 恒为 0**（`De`、`D0`、`Ele1..3`、`EleX`、`number1..3`、`M`、`M1..3`、
  `re1/ Å`、`re2/ Å`、`angle`、`Be_A`、`Be_C` 中的非零项）：RRHO 的 Cp 不依赖旋转常数与核间距，
  所以这些特征的 |CE| **100% 来自学习残差通道**；`Be_A`/`Be_C` 两个通道都为零（对 `Cp` 完全无效应）。
  这是"SHAP 上的组成组重要性在物理结构里没有任何对应通道"的直接量化。
- `rank_cf` 与 `rank_shap_valid`（同口径：只在 4 个合法干预特征内排名）相同的行 12/32（37.5%），平均 |Δrank| 0.84（满量程 4）；temperature3 为 1/16，平均 |Δrank| 1.31。23 特征全排名的旧列 `rank_cf_all`/`rank_shap` 平均差 7.94，**只作诊断**（含 11 个离散列的伪干预），不再引用。
- SHAP 抽样覆盖有限（molecule3 每目标 80 个 (分子,T) 组合、temperature3 每目标 240 个），
  与 3 个反事实分子相交的 (分子,T) 组合在 molecule3 为 4–7 个/分子（32 行，含 ±δ）、
  temperature3 为 1–5 个/分子（16 行，含 ±δ）；rank 对照只能在这些行上做，
  **不能**外推成"所有温度点都不同"。

### 2.5 限制

- 最优残差模型是 MLP（molecule3）/ XGBoost（temperature3），$\Delta g(T)$ 因此呈**台阶状**
  （分段常数/分段线性），CE 曲线在台阶处不光滑 —— 这是模型形式，不是物理。
- BaBr2 的 $g$ 在 300–6000 K 恒为常数（该区域激活饱和），于是 $\Delta g\equiv0$、纯结构预测，
  这类"平台分子"适合展示结构通道，但不代表所有分子。
- 单特征干预把其余特征钉死，忽略了 $g$ 的特征交互；`rank_cf` 是"单变量 do 效应"的排名。
- SHAP CSV 为长表（每 (分子,T,特征) 一行）：molecule3 每目标 80×23=1840 行，
  temperature3 每目标 240×23=5520 行；rank 对照只用到其中与 3 个分子相交的
  (分子,T)（32/16 行含 ±δ），分辨率受此限制。

## 3. 复现

```bash
python run_pipeline.py causal_invariance --force          # 两协议，约 6.5 s
python run_pipeline.py causal_invariance --protocol molecule3
python run_pipeline.py causal_counterfactual --force      # 两协议，约 13 s（单协议 6–7 s）
python run_pipeline.py causal_counterfactual --protocol molecule3
python tools/causal_baseline_hashes.py --check            # 只允许新增 + 白名单内 3 处改动
```

Python API：

```python
from triatomic_thermo import causal_invariance as CI, causal_counterfactual as CC

CI.run_invariance("molecule3", targets=["Cp"], features=["T/K"], logger=print)
CI.run_all(force=True, logger=print)
CC.run_counterfactual("molecule3", target="Cp", molecules=["KOH"],
                      deltas=(-0.10, -0.05, 0.05, 0.10))
```

缓存策略与其它 stage 一致：不加 `--force` 时若 `outputs_split3/causal/{protocol}/` 下的
主表已存在则直接复用（打印路径），不重算。

## 4. 措辞模板

**可以写**

- "在整分子 70/15/15 划分下，温度对 ΔH 的条件斜率在两段间的相对漂移为 0.4%，
  90% 分子聚类 bootstrap 区间 [0.08%, 2.5%]，远低于预设容忍度 0.25。"
- "电负性差 Δχ 对生成量的斜率点估计虽小，但区间上限达 0.57，且偏相关在测试段无反转；
  因此只能报告'稳定性未获证实'。"
- "对 ν₁ 的 ±10% 结构干预，molecule3 下 Cp 的变化约 83% 来自 RRHO 结构通道、
  17% 来自学习残差（temperature3 下为 80%/20%）；而组成类特征（Δχ、Ele1..3 等）
  的结构通道恒为 0。"

**不能写**

- "我们识别了 ν₁ 对 Cp 的因果效应"（需要随机化干预）。
- "SHAP 值高所以该特征因果重要"（SHAP 是相关归因）。
- "Δχ 是生成量的稳定代理"（本次数据下 CI 未过、偏相关未断裂，属负结果）。

## 5. 配置项（`config.py` 的 `CAUSAL_*` 段，均为新增，未改动任何既有常量）

| 键 | 默认 | 含义 |
|---|---|---|
| `CAUSAL_DIR` | `outputs_split3/causal` | 产物根目录 |
| `CAUSAL_THRESHOLD` | 0.25 | Δβ 不变性阈值 |
| `CAUSAL_BOOT` | 1000 | 分子聚类 bootstrap 次数 |
| `CAUSAL_CI_LEVEL` | 90.0 | 区间置信水平（百分数） |
| `CAUSAL_SEED` | `RANDOM_STATE` | bootstrap / 重划分种子 |
| `CAUSAL_EPS` | 1e-8 | Δβ 分母下限 |
| `CAUSAL_MIN_SAMPLES` / `CAUSAL_WEAK_R2` | 30 / 0.02 | `weak` 判定的样本与 R² 边界（标准差为 0 另行判 `weak`） |
| `CAUSAL_PARTIAL_CONTROLS` | `("T/K","M")` | 偏相关控制集 |
| `CAUSAL_PARTIAL_MIN_ABS` / `CAUSAL_PARTIAL_HALVE` | 0.05 / 0.5 | 代理断裂信号（反转或衰减过半） |
| `CAUSAL_BAND_LOW` / `CAUSAL_BAND_HIGH` | (0,1000) / (4000,1e9) | 温区协议的温带定义 |
| `CAUSAL_ABSORB_CONTROLS` | 11 个光谱常数 | 温区控制（无分子标签时的替代切分） |
| `CAUSAL_HEAT_VMAX` | 1.0 | 热图色阶上限（超限用 ▲ 标记） |
| `CAUSAL_ROLES` | 4 个 role | 判定输出集合 |
| `CAUSAL_CF_TARGET` | `Cp` | 反事实的目标 |
| `CAUSAL_CF_DELTAS` / `CAUSAL_CF_DELTAS_EXTRA` | (±0.10) / (±0.05) | 主表 δ 与额外 δ（用于 rank 的 24 特征） |
| `CAUSAL_CF_MOLECULES` | `("BaBr2","MoBr2","BO2")` | 三代表分子（缺失时按测试集顺位替补） |
| `CAUSAL_CF_INTERVENE` / `CAUSAL_SHAP_FEATURE` | `Ves/cm^-1` | 干预变量 / SHAP 对照变量 |
| `CAUSAL_CF_ADD_TOL` | 1e-6 | 加性校验容差（失败抛错） |
| `CAUSAL_CF_RANK_FEATURES` | 全部 23 维 | `rank_cf` 的排名特征集 |


## 6. 稳健性审计（`causal_robustness`）：把结论钉在可复查的判据上

第 1、2 节的两个结论各自有一个最容易被审稿人打掉的薄弱点：不变性阈值 0.25 是"拍"的吗？结构反事实的结构份额（0.41–1.00）是否可信？SHAP 稀疏能不能用梯度补？第 6 节把这三问变成可复算的数字。**全部只读既有产物**（`invariance_summary.csv`、`counterfactual_grid.csv`、`shap_values_Cp.csv`、best model），不重训任何已落盘模型；唯一的新拟合是 §6.7 的"换模型"实验，它写在 `robustness/` 子目录、不触碰 `models/`。

### 6.1 干预分型：哪些特征允许做比例 do

对每个特征 $x_j$ 做数值探针：把该列乘 $(1+\varepsilon)$（$\varepsilon$=`CAUSAL_PROBE_REL`=1%），重算 `build_physics_features` 的 $b=\mathrm{cp\_harmonic}$，记

$$
\rho_j=\frac{\max_i|b_i(x_j(1+\varepsilon))-b_i(x_j)|}{\max_i|b_i(x_j)|}.
$$

$\rho_j>\texttt{CAUSAL\_STRUCT\_TOL}=10^{-12}$ 且该列是连续量 → **连续且结构活跃**；离散/序数量 → **离散**（只能做换元素式 do，禁止 ×1.10）；连续但 $\rho_j\le10^{-12}$ → **结构惰性**（保留在网格里，但只作"模型在非自变量方向上的外推"诊断，不进因果排名）。

$\mathrm{Cp}$ 上合法排名集只有 4 个：`Ves/ν₁`、`Vea/ν₂`、`Veb/ν₃`、`T/K`（`CAUSAL_CF_VALID_TARGETS`）。这同时解释了为什么任务 B 里"19 个特征 $\Delta b\equiv0$"是**模型结构**而非物理：它们根本不进 RRHO 自变量。

### 6.2 梯度归因：SHAP 是不是局部敏感度

中心差分（相对步长 $\varepsilon$=`CAUSAL_GRAD_EPS`=1e-3，含 $b$ 与 $g$ 两部分）：

$$
A_j(x)=\frac{\hat y(x+\varepsilon |x_j| e_j)-\hat y(x-\varepsilon |x_j| e_j)}{2\varepsilon |x_j|},
\qquad
\mathrm{Taylor}_j = A_j\,(x_j-\bar x_j),
$$

其中 $\bar x_j$ 是训练段均值。$\mathrm{Taylor}_j$ 与 SHAP 的构造一致（都是"相对基线的一阶分配"），故可直接比。**平坦区判据**：$|A_j|\sigma_j<\texttt{CAUSAL\_GRAD\_FLAT\_TOL}=10^{-6}$，只在此之外的配对点上计算秩相关。

实测结论（molecule3，$\mathrm{Cp}$，冠军 NN）：368 个配对点里 **190 个（51.6%）在平坦区**，而 SHAP 在这些点仍给中位 $|\text{值}|$=0.096；非平坦点的秩相关 $\rho$=0.369（n=178）。所以 **SHAP 不是局部敏感度**——它衡量的是"相对训练段背景的分配"，模型在 ReLU 饱和区对 $x_j$ 的导数恒为 0 时它照样非零。这条决定了论文里 SHAP 的措辞上限：可以写"归因"，不能写"效应"或"敏感度"。

### 6.3 干预幅度：线性度、反对称性与观测支撑域

δ 扫描 $\{-20,-15,-10,-5,-2,2,5,10,15,20\}$%（`CAUSAL_CF_DELTA_SCAN`），对每个 (分子, 特征) 拟合

$$
\overline{CE}(\delta)=\beta_{\delta}\,\delta,\qquad
R^2 \text{（线性度）},\qquad
\mathrm{anti}=\frac{|\overline{CE}(-\delta)+\overline{CE}(+\delta)|}{\max_\delta|\overline{CE}(\delta)|}.
$$

判定 $\texttt{linear\_ok}=(R^2\ge0.98)\wedge(\mathrm{anti}\le0.05)$。观测支撑域用同构型类（线性/弯曲 × 含/不含 H）分子间 $\nu_1$ 的 5–95 分位：

$$
\delta^*=\min\left(\left|\frac{q_{05}}{\nu_1}-1\right|,\left|\frac{q_{95}}{\nu_1}-1\right|\right).
$$

实测：$\delta^*$=BaBr$_2$ 28.5%、MoBr$_2$ 58.6%、KOH 69.6% → **±10% 在观测支撑域内，±20% 只是外推**；$R^2\ge0.98$ 且反对称残差 ≤0.05 的只有 4/12 格（BaBr$_2$ 的 $\nu_2$、MoBr$_2$ 的 $\nu_1,\nu_2$、KOH 的 $\nu_1$；其余格子的 $R^2$ 多在 0.91–0.99，但反对称残差 0.05–0.30，即 ±20% 已出现可测非线性）。

### 6.4 阈值校准：0.25 不是拍出来的

把 τ 从 0.05 扫到 0.50（`CAUSAL_THRESHOLD_GRID`），对 161 个格子重算判定与角色计数。等价检验（TOST）视角：$H_0:|\Delta\beta|\ge\tau$ vs $H_1:|\Delta\beta|<\tau$，现有的 $c_{hi}<\tau$ 已经是它的 90% 双侧版本（`CAUSAL_TOST_ALPHA`=0.10 明写）。实测平台：τ=0.10–0.25 之间"不变"格子只有 3–5 个，τ=0.30 才升到 9 个；用零假设 $q_{90}$（0.41–0.62）当阈值会推到"什么都判不稳"。故 0.25 是**偏宽松**的代表值，负结果必须按"分辨率不足"写。

### 6.5 wild cluster bootstrap-t：让负结果可辩护

24 个测试分子时百分位 bootstrap 的覆盖不足。改用受约束 wild cluster bootstrap-t（Webb 6 点权重 $\{-1.732,-1,-0.707,0.707,1,1.732\}$，$B$=`CAUSAL_WILD_B`=2000）：

$$
\hat\beta^{*,b}=\hat\beta+\sum_{g}\omega_g^{(b)}\,\hat u_g,\qquad
t^{*,b}=\frac{\hat\beta^{*,b}-\hat\beta}{\widehat{\mathrm{se}}^{*,b}},
$$

$\omega_g^{(b)}$ 独立同分布取 6 点权重（$\mathbb E\omega=0,\ \mathbb E\omega^2=1$），$\hat u_g$ 是簇级残差和。区间由 $t^{*,b}$ 的 5/95 分位反解。实测：62 格（整分子）/ 83 格（整温区）的判定与百分位法翻转，区间宽度中位 1.626→2.657 —— 更宽，故负结果更可辩护。

### 6.6 功效与 MDE：负结果的"分辨率"而不是"不存在"

把 $k$ 个分子整体划成测试段（保留分子内 64 个温度点）重排 `CAUSAL_POWER_REPS`=200 次，得 $\Delta\beta$ 的零分布 $\mathrm{SE}(k)$、$q_{90}(k)$，则

$$
\mathrm{MDE}=\tau-z_{1-\alpha}\,\mathrm{SE},\qquad
\mathrm{power}(\delta_{alt})=\Phi\!\left(\frac{\tau-\delta_{alt}}{\mathrm{SE}}-z_{1-\alpha}\right),
$$

$\alpha=0.05$（单侧）、$\delta_{alt}$=`CAUSAL_POWER_ALT`=0.15、目标功效 0.8。**病态判据**：$\Delta\beta$ 是相对量，$|\hat\beta_{train}|\to0$ 会让分母放大噪声，故 $\mathrm{SE}>1$ 或 $q_{90}>1$ 时标 `ill_conditioned=True`，只报 $q_{90}$、不报 MDE 与样本量需求。

实测：`ΔH`←`T/K` 的 $q_{90}$=0.0009、SE(24)=0.0003、MDE=0.249、功效 1.00（现有 24 个测试分子**已充分分辨**）；`fH`←`Δχ` 的 SE(24)=39.5、$q_{90}$=118.6（**病态**）——"本设计判不出 $\Delta\chi$"的定量表述。

### 6.7 Δg 是模型量：只报区间

三个互补做法：(a) 灵敏度界：把 $\Delta g$ 乘 $k\in\{0.5,1,2\}$（`CAUSAL_DG_GRID`），报份额 $\mathrm{share}=\overline{|\Delta b|}/(\overline{|\Delta b|}+k\,\overline{|\Delta g|})$ 的区间；(b) 平坦残差：$\mathrm{sd}_T(\hat g)\le\texttt{CAUSAL\_FLAT\_TOL}$ 的分子标 `flat_residual`，其分解不可读；(c) 模型集合：同划分、默认超参重训 `random_forest`/`gradient_boosting`/`xgboost`（`CAUSAL_ENSEMBLE_MODELS`），报份额跨模型的变化。

实测：$k$ 从 0.5 到 2 时份额 0.41–1.00（KOH 0.884→0.656，MoBr$_2$ 0.732→0.405，BaBr$_2$ 恒 1.00）；换模型三分子均值 random_forest 0.788、gradient_boosting 0.567、xgboost 0.407（BaBr$_2$ 上 NN 1.00 vs xgboost 0.158）；BaBr$_2$ 的 $\hat g(T)$ 是常数（NN 分段常数外推）→ 分解不可读。**论文只能写区间，不能写单点。**

### 6.8 混杂敏感性：E-value 类比

对每个不变格子定义两个量：

$$
\text{ratio}_{ci}=\frac{\tau}{c_{hi}},\qquad
\text{factor}_{point}=\frac{\tau}{|\Delta\beta|},
$$

即"CI 上限要再胀多少倍 / 点估计要再放大多少倍才越线"。实测 `ΔH`←`T/K`：$c_{hi}$=0.0254、$\Delta\beta$=0.0042 → ratio=9.8、factor=60.0。这是"无未观测混杂"假设的**量化强度**，也是本报告最硬的正面结论。

### 6.9 图的可复现性

`plotting/plot_style.save` 现在给 PNG 与 PDF 都写入常量的时间戳（`CreationDate`/`ModDate`=2024-01-01T00:00:00）。因此在同一环境、同 seed 下重跑，`fig_*.png` 与 `fig_*.pdf` 都逐字节一致（实测 6 个文件全部相同）。修复前 PDF 每次写入当前时间，字节必然不同。

### 6.10 新增配置键（仍全部落在 `CAUSAL_*` 段，未改任何既有常量）

| 键 | 默认 | 含义 |
|---|---|---|
| `CAUSAL_ROBUST_DIR` | `outputs_split3/causal/robustness` | 稳健性产物根目录 |
| `CAUSAL_ROBUST_TARGET` | `Cp` | 审计目标 |
| `CAUSAL_PROBE_REL` / `CAUSAL_STRUCT_TOL` | 0.01 / 1e-12 | 数值探针幅度 / 结构活跃判据 |
| `CAUSAL_CF_VALID_TARGETS` | `{"Cp": (ν₁,ν₂,ν₃,T/K)}` | 合法排名集 |
| `CAUSAL_GRAD_EPS` / `CAUSAL_GRAD_FLAT_TOL` / `CAUSAL_GRAD_MIN_PAIRS` | 1e-3 / 1e-6 / 8 | 差分步长 / 平坦区判据 / 最少配对数 |
| `CAUSAL_CF_DELTA_SCAN` | ±2…±20% | δ 扫描网格 |
| `CAUSAL_DELTA_LINEAR_R2` | 0.98 | 线性度门槛 |
| `CAUSAL_SUPPORT_Q` | (5, 95) | 支撑域分位 |
| `CAUSAL_TOST_ALPHA` / `CAUSAL_THRESHOLD_GRID` | 0.10 / 0.05–0.50 | TOST 显著性 / τ 网格 |
| `CAUSAL_WILD_B` | 2000 | wild-t 次数 |
| `CAUSAL_POWER_K` / `CAUSAL_POWER_REPS` / `CAUSAL_POWER_LEVEL` / `CAUSAL_POWER_ALT` | (12,24,40,65,100) / 200 / 0.8 / 0.15 | 功效曲线的 k 网格 / 重排次数 / 目标功效 / 备择效应 |
| `CAUSAL_DG_GRID` / `CAUSAL_FLAT_TOL` / `CAUSAL_ENSEMBLE_MODELS` | (0.5,1,2) / 1e-9 / (RF,GBR,XGB) | Δg 灵敏度 / 平坦残差判据 / 换模型集合 |
| `CAUSAL_ECONF_FACTOR_MIN` | 2.0 | "脆弱格子"门槛 |

### 6.11 复现

```bash
python run_pipeline.py causal_robustness --force   # 两套协议，约 50 s
```

产物：`outputs_split3/causal/robustness/{molecule3,temperature3}/` 下 `intervention_types.csv`、`gradient_attribution.csv`、`gradient_vs_shap.csv`、`rank_cf_vs_grad.csv`、`delta_scan.csv`、`delta_scan_fit.csv`、`support_domain.csv`、`threshold_sweep.csv`、`wild_bootstrap.csv`、`power_curve.csv`、`delta_g_sensitivity.csv`、`flat_residual.csv`、`model_ensemble.csv`、`confounding_sensitivity.csv`、`errors.csv`（仅表头=无失败），以及 `report_robustness.md` 与 `fig_threshold_sweep`、`fig_delta_scan`、`fig_power_curve` 的 pdf/png。
