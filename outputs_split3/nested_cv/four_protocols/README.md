# 口径说明（`four_protocols/`）

- **正式论文口径（正文表 2、表 3 与图 3）**：统一取自 `four_protocols_matched_5rep.csv`（对应 `nested_cv` 内层 3 折分组 × 30 组不截断随机搜索重算口径）。
  - 随机 8:2（5 轮均值 ± SD）与 $5\times5$ 嵌套分子外推（5 轮均值 ± SD 及 159 分子聚类 bootstrap 95% CI）用于量化跨协议误差放大倍数（`1.67–21.84×`）。
  - 固定双上限温区外推（严格 `<3000 K` 与重拟合 `<5000 K`）由于温区划分固定，5 个随机种子（42–46）的 `±SD` 仅反映模型初始化方差（伪重复），**正文表 2 统一报告测试段（$\ge5000\ \mathrm{K}$）159 分子聚类 bootstrap 95% CI**（源自 `temp_159mol_bootstrap_ci.csv`，固定种子 42 选定的模型族，先对 5 个种子的逐行预测取平均。选模次数分布另按各种子分别计算。区间已同步合入 `four_protocols_matched_5rep.csv` 的 `temp_*_cluster_*` 列）。
  - 跨协议排秩相关性与 1000 次自助法（随机按轮抽样，其余按分子抽样，各轮先算 RMSE 再平均） 95% CI 见 `cross_protocol_spearman_ci.csv`（随机 vs 嵌套 $\rho=+0.514\;[+0.314, +0.686],\;p=0.0051$；随机/嵌套 vs 温区严格 $\rho=-0.029 / -0.057$）。
- **历史诊断表（`unified_four_protocols.csv`）** 展示单次及多种子指标。温区分子聚类区间见上述正式表的 `temp_*_cluster_*` 列。
