# 随文数据归档（`release/`）

Git 仓库只跟踪本清单。仓库内数据请按下表的工程源路径读取。

本地归档收录论文“数据与软件可得性”对应的规范只读数据副本，内容与工程主产物逐字节一致（源路径见下表）。

| 文件 | 内容 | 规模 | 工程源路径 |
|---|---|---|---|
| `thermo_triatomic_clean.csv` | 清洗后的气相三原子分子热化学主表 | 10127 行 × 23 维特征 × 7 项热力学目标（附 4 条闭式 RRHO 基线与电子奇偶诊断列） | `data/processed/triatomic_thermo_clean_janaf159_v5.csv` |
| `split_molecular_extrapolation.csv` | 分子外推三段划分逐行索引 | 7064 / 1533 / 1530 行；111 / 24 / 24 分子（零重叠） | `outputs_split3/metrics/split_molecule3.csv` |
| `split_temperature_extrapolation.csv` | 温区外推三段划分逐行索引 | 5198 / 3180 / 1749 行；33 / 20 / 11 温度点（$<3000$ / $3000$–$5000$ / $\ge5000$\,K） | `outputs_split3/metrics/split_temperature3.csv` |
| `split_summary_molecular_extrapolation.csv` | 分子外推三段划分汇总 | 行数、分子与温度点重叠校验 | `outputs_split3/metrics/split_summary_molecule3.csv` |
| `split_summary_temperature_extrapolation.csv` | 温区外推三段划分汇总 | 同上 | `outputs_split3/metrics/split_summary_temperature3.csv` |
| `burcat_external.csv` | Goos–Ruscic–Burcat 独立外部验证表 | 40 个严格非 JANAF 气相三原子分子、2470 行 × 23 维特征 × 7 目标（0/40 化学计量重叠） | `data/processed/burcat_external.csv` |
| `burcat_external_provenance.csv` | Burcat-40 逐分子溯源与 298 K 物理审计表 | 40 分子 CAS 号、几何/转动常数来源、D0/De 通道与 298 K RRHO 残差 | `data/processed/burcat_external_provenance.csv` |
| `janaf159_g0_provenance.csv` | JANAF-159 官方基态电子简并度与电子态数溯源表 | 159 分子 NIST-JANAF 4th Ed. 基态 $g_0^{\mathrm{true}}$、第一激发态能量与页码来源 | `data/processed/janaf159_g0_provenance.csv` |
| `JANAF_diatomic_183.xlsx` | 双原子同源跨体系复核整理表 | 183 个气相双原子分子、11652 行、16 维输入 | `data/processed/JANAF_diatomic_183.xlsx` |

## 文件完整性校验

SHA-256 校验和：

```text
95C7347C3E42F4A17A3F1960A335EA32D8A6656BB26F81867EAC8EA31743C0CB  thermo_triatomic_clean.csv
AE14088E58EC1DC9E323FDB890E68C1BA19F6E75579D15EA4B8B2FCA33C34EF0  burcat_external.csv
16FC2F925A9D6AAAC04A6F8CA9BB1AD8D4188286A51D551430AE1E7B75FF3F58  burcat_external_provenance.csv
0F658654BEB2BBBECA56D6C2DFEB502D12696E6B6D32B10F5F572EEE0CBE9C37  janaf159_g0_provenance.csv
6AF55C8A0BC1D256F6AC643842886D87DEF76EF077859DFF05F1AF39E850E0B4  JANAF_diatomic_183.xlsx
```

## 口径说明

- **输入与扩展对照**　标准输入为 23 维（22 项光谱或结构常数与温度 T/K）。JANAF 的 D0 来源于 NIST-JANAF 数据表；Burcat 的 D0 由目标分子和碎片的焓反推。表 5 与图 5 的跨库主分析对七个目标均在训练和外部矩阵删除 D0、De，保留 21 维。表 S18 单独从完整 23 维出发，A–C 档为 23 维，D 档加四项壳层特征得到 27 维，E 档再加查表简并度的对数得到 28 维。含解离能的外部生成量用于敏感性分析。
- **统计基准**　表 2 按模型族固定配置，按分子配对重采样 2000 次。表 3 采用五轮五折分组嵌套验证。表 5 使用 controlled_review/external_summary.csv，直接 XGB 固定 CPU 单线程，CUDA 复核见表 S19。
- **数据来源与许可**：派生整理表与划分索引在遵循 NIST-JANAF（第四版 Monograph 9）与 Goos–Ruscic–Burcat 第三千年数据库原始发布条款的前提下，采用 **CC BY 4.0** 许可公开（完整软件源码采用 MIT 许可）。
- **对齐方式**：两份划分文件的行序与 `thermo_triatomic_clean.csv` 完全一致，可直接按行号对齐；`janaf159_g0_provenance.csv` 按 `molecule` 主键与主表精确 159/159 对齐。
