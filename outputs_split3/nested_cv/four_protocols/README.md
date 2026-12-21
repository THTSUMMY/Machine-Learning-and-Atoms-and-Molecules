# 不同选模流程的补充比较

论文表 2 与图 3 的同预算结果见 [budget_summary.csv](../../controlled_review/budget_summary.csv)。表 3 的嵌套分层来自 [nested_cv_provenance_stratified.csv](../nested_cv_provenance_stratified.csv)。

本目录 four_protocols_matched_5rep.csv 比较了随机行留出选模与嵌套分组调参。两者均为五轮，但搜索预算和选模过程不同。温区列按种子 42 选定模型族，再对五次逐行预测求平均后计算 RMSE。该集成与同预算表中先计分再求均值的对象不同。

温区集成的分子区间见 temp_159mol_bootstrap_ci.csv。跨协议排秩与重采样结果见 cross_protocol_spearman_ci.csv。
