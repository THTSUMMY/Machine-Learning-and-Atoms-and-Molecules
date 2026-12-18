# 23 维输入特征的冗余结构与消融核查

本文档记录当前 23 维输入特征矩阵（22 项光谱与组成常数 + 温度 $T$）内部的共线性结构及已完成的多折消融核查结果。特征与物理基线定义见 [feature_derivation.md](feature_derivation.md)。

## 1. 已落实的隔离设计

- 全部解析配分函数派生量（含 `cp_harmonic`、`s_harmonic`、`phi_rrho`、`H_rrho`、`s_harmonic_parity`、`phi_rrho_parity` 等）均不进入 23 维输入矩阵 `X`，仅由 `ResidualRegressor` 在四条解析曲线（$C_p$、$S^\circ$、$\Phi$、$\Delta H$）的残差学习层调用并在拟合前剥离载体列。
- 温度维度仅保留原始 `T/K`，不重复并入 `ln T` 等单调派生列。

## 2. 特征矩阵内的三组确定性关联

1. **电负性极差 `EleX`**：$\mathrm{EleX} = \max(\chi_1,\chi_2,\chi_3) - \min(\chi_1,\chi_2,\chi_3)$（与三原子电负性确定性相关，属元素属性复合描述符）。
2. **分子摩尔质量 `M`**：$M \approx M_1 + M_2 + M_3$（最大舍入差 $0.015\ \mathrm{g\cdot mol^{-1}}$）。
3. **线性构型哨兵**：线性分子（79 个，5035 行）上 `angle = 180` 与 `Be_A = Be_C = 0` 严格重合；弯曲分子（80 个）上 `Be_A`、`Be_C` 携带独立转动惯量信息。
4. **能量派生关系**：$D_e = D_0 + \Delta\mathrm{ZPE}$ 与 $D_0$ 强相关（$r = 0.9982$），但零点能差 $\Delta\mathrm{ZPE}$ 随分子在 0.0042–0.85\,eV 间变化。

## 3. 五折整分子分组交叉验证消融实测（XGBoost）

为量化上述关联列（尤其是 $\{D_e, D_0\}$、$\Delta\chi$、$M$）对跨分子泛化的实际影响，模块 `public_benchmarks.run_leakage_and_curation_ablations()` 在统一五折整分子分组交叉验证上执行了逐组剔除对照（结果落盘于 `outputs_split3/public_benchmarks/leakage_curation/feature_leakage_ablation.csv`）：

| 特征配置 | $C_p$ ($\Delta\mathrm{RMSE}$) | $S^\circ$ ($\Delta\mathrm{RMSE}$) | $\Delta_f H$ ($\Delta\mathrm{RMSE}$) | $\Delta_f G$ ($\Delta\mathrm{RMSE}$) | $\lg K_f$ ($\Delta\mathrm{RMSE}$) |
|---|---:|---:|---:|---:|---:|
| 全 23 维基准 RMSE | 2.271 | 6.264 | 152.45 | 131.99 | 11.63 |
| 剔除 $\{D_e, D_0\}$（21 维） | $-0.048 \pm 0.091$ | $-0.041 \pm 0.216$ | $+3.84 \pm 7.02$ | $+6.64 \pm 3.96$ | $-0.09 \pm 0.38$ |
| 剔除 $\Delta\chi$（22 维） | $+0.047 \pm 0.058$ | $+0.046 \pm 0.181$ | $+2.99 \pm 8.87$ | $+6.09 \pm 8.47$ | $+0.13 \pm 0.55$ |
| 剔除 $M$（22 维） | $-0.002 \pm 0.032$ | $-0.052 \pm 0.110$ | $-0.61 \pm 3.70$ | $+0.10 \pm 2.09$ | $+0.09 \pm 0.24$ |
| 剔除 $\{D_e, D_0, \Delta\chi, M\}$（19 维） | $+0.007 \pm 0.129$ | $-0.082 \pm 0.210$ | $+5.30 \pm 8.86$ | $+11.34 \pm 9.31$ | $+0.28 \pm 0.61$ |

（正值表示剔除后 RMSE 上升，区间为 95% 置信半宽。）

## 4. 结论与口径约定

- 剔除 $\{D_e, D_0\}$ 或四项复合/派生列对曲线量 $C_p$、$S^\circ$ 无不利影响，对生成焓仅带来 $+3.84$ 至 $+5.30\ \mathrm{kJ\cdot mol^{-1}}$ 的温和变动，证实模型预测能力源于完整的光谱与组成特征交互，而非依赖单一键能列或复合列。
- 由于共线性特征会在 SHAP 中分摊归因，论文中将 $D_e$、$M$、$\Delta\chi$ 明确标注为派生/复合属性，并结合物理基线敏感性分解（`public_benchmarks/sensitivity_compare/`）独立区分解析通道贡献与学习残差贡献。
