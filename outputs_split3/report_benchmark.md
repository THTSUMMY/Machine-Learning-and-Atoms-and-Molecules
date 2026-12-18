# 划分口径基准：23 维两套三段外推协议

| 协议 | 选模方式 | 含义 |
|---|---|---|
| molecule3（分子外推三段） | 验证集最小 RMSE（等价最高 val_r2）选中 | 未见分子 + 全温区（100–6000 K） |
| temperature3（温区外推三段） | 验证集最小 RMSE 选中（含验证段重拟合） | 全部 159 分子，测试段 ≥5000 K |

## 测试集 R²

| target | molecule3 | temperature3 |
|---|---:|---:|
| Cp | 0.933 | 0.977 |
| S | 0.995 | 1.000 |
| -[G-H(Tr)]/T | 0.991 | 1.000 |
| H-H(Tr) | 0.999 | 0.994 |
| fH | 0.834 | 0.887 |
| fG | 0.810 | 0.977 |
| logKf | 0.769 | -0.397 |

## 测试集 RMSE（物理单位）

| target | molecule3 | temperature3 |
|---|---:|---:|
| Cp | 1.668 | 0.604 |
| S | 5.250 | 0.480 |
| -[G-H(Tr)]/T | 5.594 | 0.245 |
| H-H(Tr) | 2.843 | 1.944 |
| fH | 137.816 | 132.984 |
| fG | 110.910 | 39.718 |
| logKf | 13.270 | 2.936 |

> 含随机 8:2（插值上界）、5×5 重复分组嵌套交叉验证及温区严格 `<3000 K` / 重拟合 `<5000 K` 双上限的统一四协议对照见 `outputs_split3/nested_cv/four_protocols/unified_four_protocols.csv` 与 `outputs_split3/report_integrated.md`。
