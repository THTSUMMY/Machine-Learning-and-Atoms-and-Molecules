# 数据真实性与整理溯源审计（159 分子 / 10127 行）

> 三原子热化学主表：`data/processed/JANAF_triatomic_master.xlsx`
> 清洗缓存：`data/processed/triatomic_thermo_clean_janaf159_v5.csv`（10127 行，含 23 维输入特征、7 项热力学目标、4 条闭式 RRHO 基线列与电子奇偶诊断列；SHA-256：`95C7347C3E42F4A17A3F1960A335EA32D8A6656BB26F81867EAC8EA31743C0CB`）
> 双原子跨体系复核表：`data/processed/JANAF_diatomic_183.xlsx`（183 分子 / 11652 行 / 16 维输入；原文件名 `JANAF_doulb_moleculer_183.xlsx` 保留作向后兼容副本）
> 官方基态简并度溯源表：`data/processed/janaf159_g0_provenance.csv`（159 分子 NIST-JANAF 4th Ed. 基态统计权重 `g0_true` 与页码来源）
> 核查模块：`src/triatomic_thermo/data_authenticity.py` 与 `data_loader.curation_audit_table()`；复现命令：`python run_pipeline.py data --force`

## 1. 核心审计结论

1. **统计热力学数据性质与常数分层**：NIST-JANAF 第四版气相热力学曲线（$C_p$、$S^\circ$、$\Phi$、$\Delta H$）由光谱与结构常数经统计热力学配分函数计算生成，高温段（$\ge 3000$\,K，尤其 $\ge 5000$\,K）属理论计算外推。在 159 个三原子分子中，平衡键角为 $5^\circ$ 整数倍的占 **74.8%**（119/159，含 79 个线性 $180^\circ$ 分子与 40 个弯曲分子），三振动频率全为 $5$\,cm$^{-1}$ 整数倍的占 **27.7%**（44/159）。据此将全表分层为 **94 个光谱定值物种**与 **65 个估算常数物种**，在评估阶段分层检验误差表现。
2. **数值溯源与热力学闭合复核**：主表热力学数值主干取自 NIST-JANAF 第四版官方机读表，经 27 项 298.15\,K 标准参考态核对及两条热力学定义式逐行复核确认。全表 10127 行无缺失值。
3. **$D_e / D_0$ 实际出处与无泄漏特征关联核查**：在 NIST-JANAF 主表中，$D_0$ 为 0\,K 首键断裂能、$D_e = D_0 + \Delta\mathrm{ZPE}$，取自 JANAF 第四版表头汇编的热化学解离常数；在 Burcat-40 外部表中，$D_0$ 系由原子与双原子碎片及目标分子 NASA-7 298\,K 绝对焓（$h_{\mathrm{298}}$ 隐含目标 $\Delta_f H^\circ_{298}$）经热化学循环反推。因此，$\{D_e, D_0\}$ 对四条解析曲线（$C_p/S^\circ/\Phi/\Delta H$）无目标泄漏，但对三项生成量（$\Delta_f H/\Delta_f G/\lg K_f$）在外部集上存在目标耦合；故三项生成量跨库主评估统一采用剔除 $\{D_e, D_0\}$ 的 **21 维无泄漏特征集**（见 `outputs_split3/external_validation/burcat40_formation_no_d0de.csv`）。五折整分子分组交叉验证的 5 折特征消融证实（见 `outputs_split3/public_benchmarks/leakage_curation/leakage_ablation_summary.csv`），剔除 $\{D_e, D_0\}$ 对 $C_p/S^\circ$ 无不利影响，对 $\Delta_f H$ 与 $\Delta_f G$ 仅引起 $+3.17 \pm 12.05$ 与 $+8.44 \pm 8.05$\,kJ\,mol$^{-1}$ 的温和变化。
4. **重复输入异构体对（CNN / NCN）**：主表中存在一对具有相同 22 维常数的 CN$_2$ 构型异构体，分别对应线形不对称异构体 CNN（$\sigma=1$，$S^\circ(298)=231.716$\,J\,mol$^{-1}$\,K$^{-1}$，$\Delta_f H^\circ(298)=584.505$\,kJ\,mol$^{-1}$）与对称异构体 NCN（$\sigma=2$，$S^\circ(298)=226.203$\,J\,mol$^{-1}$\,K$^{-1}$，$\Delta_f H^\circ(298)=472.792$\,kJ\,mol$^{-1}$），二者 298\,K 熵差 5.51\,J\,mol$^{-1}$\,K$^{-1}$ 与对称数比项 $R\ln 2 = 5.76$\,J\,mol$^{-1}$\,K$^{-1}$ 吻合。消除单分划随机性的 **5 轮重复 5 折**去重敏感性测试（`outputs_split3/public_benchmarks/leakage_curation/cn2_dedup_sensitivity.csv`，159 vs 158 vs 157 分子）证实移除该对后 $\Delta_f H$ 单调改善（`158.2 -> 157.9 -> 154.5`\,kJ\,mol$^{-1}$）且不改变模型排序。
5. **电子基态简并度 $g_0$ 诊断与零泄漏奇偶修正**：主表不含显式电子激发态列（默认 $g_0 \equiv 1$）。仅依据总电子数 $Z_1+Z_2+Z_3$ 奇偶性可直接判定 **43 个奇数电子开壳层自由基**（必然满足 $g_0 \ge 2$，基态自旋简并度至少贡献 $R\ln 2 = 5.763$\,J\,mol$^{-1}$\,K$^{-1}$）与 **116 个偶数电子物种**。298\,K 下奇数电子分子的 $S^\circ - S^\circ_{\mathrm{RRHO}}$ 中位数为 **5.784\,J\,mol$^{-1}$\,K$^{-1}$**（偶数电子中位数 0.025\,J\,mol$^{-1}$\,K$^{-1}$），直接证实缺失电子简并度 $R\ln g_0$ 是熵残差的主导物理来源。将零泄漏奇偶修正 $g_0^{\mathrm{par}}=2$ 写入 $\Delta$-ML 基线后，43 个开壳层分子的 $S^\circ$ 五折外推 RMSE 下降 **31.8%**（5.267 $\to$ 3.591\,J\,mol$^{-1}$\,K$^{-1}$）。

## 2. 清洗日志与闭合验证

1. 修复 `De/eV` 中 **384** 处非标准不间断空白字符（`\xa0`）并转换为浮点数。
2. 移除 1 条 298\,K 处的 S$_3$ 异常记录（$\Phi = 304.9$ 与 $S^\circ = 269.5$ 存在 35.4\,J\,mol$^{-1}$\,K$^{-1}$ 的恒等式冲突），保留 **159 分子 / 10127 行**（298\,K 参考点覆盖 158 分子）。
3. 两条热力学恒等式在全部 10127 行上严格闭合：
   - $\max\left|S^\circ - \left(\Phi + 1000\,\Delta H / T\right)\right| = 0.005\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$
   - $\max\left|\lg K_f + 1000\,\Delta_f G / (R T \ln 10)\right| = 0.069$
4. 转动对称数 $\sigma$ 判据：当且仅当两终端原子相同且平衡键长满足 $|r_{e1}-r_{e2}| < 0.01$\,\AA 时取 $\sigma = 2$，其余取 $\sigma = 1$。

## 3. 闭式 RRHO 复算与高偏差物种审计

基于同一套光谱常数通过闭式 RRHO 配分函数计算 4 条纯解析曲线（`cp_harmonic`、`s_harmonic`、`phi_rrho`、`H_rrho`）：
- $C_p$ 低温段（100–500\,K）平均相对偏差为 $+0.07\%$，高温段（$\ge 4000$\,K）单调升至 $+2.72\%$（反映非谐性与电子激发态贡献）。
- 按 298\,K 闭式 RRHO 复算筛选出 **16 个高偏差物性审计物种**（$|S_{298}-S^{\mathrm{RRHO}}_{298}|>10$\,J\,mol$^{-1}$\,K$^{-1}$ 或 $|C_{p,298}-C^{\mathrm{RRHO}}_{p,298}|>4$\,J\,mol$^{-1}$\,K$^{-1}$，多为含过渡金属低位电子激发态物种），完整逐分子审计结果输出至 `outputs/metrics/curation_audit_table.csv`。

## 4. 复现命令

```powershell
cd Tr_moleculer_ml
$env:PYTHONPATH = "src"
python run_pipeline.py data --force
```


## 独立外部验证集审计（Goos–Ruscic–Burcat 40 分子）

- 文件：`data/processed/burcat_external.csv`（2,470 行 × 34 列，40 个气相三原子分子）与 `data/processed/burcat_external_provenance.csv`。
- 零重叠核查：与 NIST-JANAF 159 三原子训练集化学计量重叠为 **0 / 40**；已排除源记录注明引用 JANAF 的物种（如 ZrCl2）、半经验估算条目、亚稳态 $D_0 \le 0$ 物种（BrOO/N2H/COC）及转动惯量笔误条目（C2Br/HOI）。
- 22 维常数溯源层级：NIST CCCBDB 实验三维坐标 8 分子、NIST CCCBDB CCSD(T)/cc-pVTZ 或 aug-cc-pVTZ 计算坐标 10 分子、Burcat 精确转动惯量解析反演（对称 $C_{2v}/D_{\infty h}$）8 分子、文献 CCSD(T)/MRCI 并经 Burcat 转动惯量交叉校核 14 分子。
- 热力学闭合核查（全表 2,470 行）：$\max|S^\circ - (\Phi + 1000\Delta H/T)| = 3.0\times10^{-4}\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$，$\max|\lg K_f + 1000\Delta_f G/(RT\ln 10)| = 5.7\times10^{-5}$。
- 298.15 K RRHO 物理审计：298.15\,K 解析 RRHO $C_p$ 中位绝对偏差仅 `0.09 J/(mol·K)`，38/40 分子处于 `0.002–0.55 J/(mol·K)` 内（仅准线性强非谐 C3 与低激发三重态 CHBr 存在明显物理偏离）；全部 40 分子满足 $D_e > D_0 > 0.70\ \mathrm{eV}$。按热力学曲线生成配方可分层为：`G3B3 计算 (10 分子)` / `近纯 RRHO (<0.25, 23 分子)` vs `非 RRHO 含实际修正 (>=0.25, 17 分子)`（见 `outputs_split3/external_validation/burcat40_source_stratified.csv`）。
- 元素覆盖分层：37 个分子全部由 JANAF 训练集已有元素组成，3 个分子含未见主族元素 Ge（GeCl2、GeBr2、GeS2）。
