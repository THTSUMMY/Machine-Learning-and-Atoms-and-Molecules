# 23 维输入特征与闭式 RRHO 物理基线推导

本文档说明当前 23 维统一口径下的模型输入特征、保留在特征矩阵之外的闭式统计热力学基线，以及两条热力学恒等式边界。数据清洗与溯源审计见 [data_audit.md](data_audit.md)。

## 1. 进入模型的 23 维输入特征

`config.FEATURE_COLUMNS = RAW_SPECTRAL_COLUMNS + ["T/K"]`（22 项光谱与组成常数 + 温度 $T$）：

```text
De/eV, D0/eV,
Ves/cm^-1, Vea/cm^-1, Veb/cm^-1,
Be_A, Be_B, Be_C,
re1/ Å, re2/ Å, angle,
M, EleX,
number1, number2, number3,
M1, M2, M3,
Ele1, Ele2, Ele3,
T/K
```

- `molecule` 仅用于整分子隔离划分与聚类自助法，绝不进入特征矩阵。
- `Atom1/2/3` 仅用于元素计数（元素锚基线、留一元素外推与族/元素误差诊断），不进入特征矩阵。
- `Ele1/2/3` 为原子 Pauling 电负性数值，`EleX` 为三原子电负性极差。
- 线性三原子分子的 `Be_A = Be_C = 0` 为结构零值，不按缺失值填补。
- 非谐常数已从最终主表移除，当前口径不存在非谐特征列，亦不存在对应缺失指示列。
- **生成量 $D_0/D_e$ 泄漏与 21 维主口径**：NIST-JANAF 主表 $D_0$ 源自文献/热化学键离解能整理；而在独立外部集 `burcat_external.csv` 中，因原始 NASA-7 条目缺少独立实验离解能，$D_0$ 系由目标分子自身的 298 K 绝对焓 $h_{298}$ 与碎片热化学常数计算所得。因此，跨独立数据库及公开对标中的三项生成量（$\Delta_f H$、$\Delta_f G$、$\lg K_f$）评估以剔除 $\{D_0, D_e\}$ 的 **21 维无泄漏输入**为主口径，四条解析曲线（$C_p$、$S^\circ$、$\Phi$、$\Delta H$）仍使用完整 **23 维输入**。

## 2. 保留在特征矩阵之外的闭式物理基线与派生量

`statistical_thermo.build_physics_features()` 计算全套统计热力学解析量（平动/转动/振动配分函数分解、四条闭式 RRHO 曲线 `cp_harmonic`、`s_harmonic`、`phi_rrho`、`H_rrho`，以及零泄漏奇偶电子简并度修正 `s_harmonic_parity`、`phi_rrho_parity` 与一阶 Morse 非谐扰动基线）。这些派生量**全部保留在 23 维输入特征之外**，专用于：

1. **四条解析曲线统一 $\Delta$-ML 残差基线**（`residual.RESIDUAL_BASELINE`）：
   - `Cp` $\leftarrow$ `cp_harmonic`
   - `S` $\leftarrow$ `s_harmonic`
   - `-[G-H(Tr)]/T` $\leftarrow$ `phi_rrho`
   - `H-H(Tr)` $\leftarrow$ `H_rrho`
2. **三项生成量（$\Delta_f H$、$\Delta_f G$、$\lg K_f$）**：主模型采用直接回归，并以训练集拟合的“RRHO + 298\,K 元素锚 + 元素增量”（$L_{0,\mathrm{elem}}$）与“原子化能线性模型（元素 + $D_0$）”作为热化学对照基准。
3. **物理对照与敏感性分解**：用于 `baselines.py`、`public_benchmarks.py` 的 17+1 行公开/经典方法与 2×2 析因对标（含 3×5 重复分组 CV、23D vs 34D RRHO 描述符及 21D 无 $D_0/D_e$ 核查）、五模式物理注入消融以及四曲线物理基线通道占比 $w_f$ 分解。

## 3. 闭式 RRHO 统计热力学公式

在标准压力 $p^\circ = 1\ \mathrm{bar}$、标准摩尔体积 $V^\circ = N_A k_B T / p^\circ$ 与基态零点能参考下，理想气体单分子配分函数 $q(T,V^\circ) = q_{\mathrm{tr}}\,q_{\mathrm{rot}}\,q_{\mathrm{vib}}\,q_{\mathrm{el}}$ 经 Stirling 近似（$Q = q^{N_A}/N_A!$）给出四条热力学曲线的闭式解析式：

$$
S^\circ(T) = R\ln\frac{q(T,V^\circ)}{N_A} + RT\left(\frac{\partial\ln q}{\partial T}\right)_V + R, \qquad
C_p(T) = R + R\left[\frac{\partial}{\partial T}\left(T^2\frac{\partial\ln q}{\partial T}\right)\right]_V
$$

$$
\Delta H(T)\,\mathrm{[kJ\,mol^{-1}]} = 10^{-3}\int_{T_r}^{T} C_p(T')\,\mathrm{d}T', \qquad
\Phi(T) = -\frac{G^\circ(T) - H^\circ(T_r)}{T} = S^\circ(T) - \frac{1000\,\Delta H(T)}{T}
$$

各自由度配分函数为：

$$
\frac{q_{\mathrm{tr}}(T,V^\circ)}{N_A} = \left(\frac{2\pi m k_B T}{h^2}\right)^{3/2}\frac{k_B T}{p^\circ}, \qquad
q_{\mathrm{vib}}(T) = \prod_{j=1}^{d_{\mathrm{vib}}}\left(1 - e^{-\Theta_{\mathrm{vib},j}/T}\right)^{-1}
$$

$$
q_{\mathrm{rot}}(T) =
\begin{cases}
\dfrac{T}{\sigma\,\Theta_{\mathrm{rot}}}, & \text{线性三原子分子}\ (d_{\mathrm{vib}}=4) \\[6pt]
\dfrac{\sqrt{\pi}}{\sigma}\left(\dfrac{T^3}{\Theta_A\Theta_B\Theta_C}\right)^{1/2}, & \text{非线性三原子分子}\ (d_{\mathrm{vib}}=3)
\end{cases}
$$

其中 $\Theta_{\mathrm{vib},j} = hc\tilde{\nu}_j/k_B$、$\Theta_\alpha = hc B_e^\alpha/k_B$；默认基线取 $q_{\mathrm{el}}=1$，零泄漏奇偶修正基线对 43 个奇数电子自由基取 $g_0^{\mathrm{par}}=2$（$S^\circ$ 与 $\Phi$ 解析叠加 $R\ln 2 = 5.763\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$）。所有解析式与数值微分自洽性（$\mathrm{d}H/\mathrm{d}T = C_p = T\,\mathrm{d}S/\mathrm{d}T$）经单元测试验证误差 $<10^{-10}$。

## 4. 关键边界

- 源表将标准参考态 298.15\,K 标称记作 `298`；0.15\,K 取整带来的焓偏移不超过 $0.011\ \mathrm{kJ\cdot mol^{-1}}$（相对 $\le 3\times10^{-5}$）。
- 七项目标受两条热力学恒等式耦合（最大闭合残差分别为 $0.005\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$ 与 $0.069$），实际独立自由度约为 5，评估中将 $S^\circ/\Phi/\Delta H$、$C_p$ 与三项生成量分层分析。
