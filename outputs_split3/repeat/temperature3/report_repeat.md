> **[口径说明]** 本文件为早期单次 4 组超参预研阶段的 5-seed 记录；当前正式温区外推双上限统计基准以 outputs_split3/nested_cv/temperature_dual/ 与 outputs_split3/report_integrated.md 为准。

# 5-seed 重复划分：`temperature3`

- seeds: 42, 43, 44, 45, 46
- 固定 seed=42 在验证集上选出的模型族/超参数；每个 seed 只重切分
  （temperature3 的切分与 seed 无关，seed 只改变模型初始化/训练顺序）。
- 每个 seed 的测试集只评估一次，不参与拟合、填补或选参。

## 测试集指标（均值 ± 标准差）

| target | model | R² | RMSE | nRMSE |
|---|---|---:|---:|---:|
| -[G-H(Tr)]/T | neural_network | 0.998 ± 0.001 | 1.85 ± 0.403 | 0.041 ± 0.009 |
| Cp | xgboost | 0.975 ± 0.000 | 0.626 ± 0.00225 | 0.157 ± 0.001 |
| H-H(Tr) | neural_network | 0.951 ± 0.006 | 5.62 ± 0.38 | 0.220 ± 0.015 |
| S | neural_network | 1.000 ± 0.000 | 0.504 ± 0.0234 | 0.011 ± 0.001 |
| fG | neural_network | 0.974 ± 0.002 | 42.2 ± 1.32 | 0.162 ± 0.005 |
| fH | neural_network | 0.880 ± 0.020 | 137 ± 11.4 | 0.346 ± 0.029 |
| logKf | neural_network | 0.361 ± 0.217 | 1.96 ± 0.331 | 0.790 ± 0.133 |

## 误差分解的稳定性

每个 seed 的四类分解表在 `metrics/diagnostics_*.csv`；
下面给出每个目标最差温度段的 nRMSE 跨 seed 波动。

- `Cp`: 最差段 6000，nRMSE 0.150 ± 0.000
- `S`: 最差段 6000，nRMSE 0.010 ± 0.001
- `-[G-H(Tr)]/T`: 最差段 6000，nRMSE 0.050 ± 0.009
- `H-H(Tr)`: 最差段 6000，nRMSE 0.074 ± 0.006
- `fH`: 最差段 6000，nRMSE 0.485 ± 0.049
- `fG`: 最差段 6000，nRMSE 0.247 ± 0.009
- `logKf`: 最差段 6000，nRMSE 0.085 ± 0.016

## 限制

- 固定模型选择下的划分稳定性，不是完整嵌套 CV。
- temperature3 的 5 个 seed 不是 5 个独立划分；它只量化模型随机性。
- 测试集没有用于调任何东西；但验证集仍参与了模型选择。
