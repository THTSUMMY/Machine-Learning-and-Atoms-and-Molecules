# 双原子分子协议重算汇总（5 seeds × 4 模型族，按 val_rmse 选模）

测试集在训练+验证重拟合后的指标（refit），括号为跨种子 SD；norefit 为未重拟合结果。

| 协议 | 目标 | 选中有 | norefit RMSE | refit RMSE | refit R² | refit MAE | baseline RMSE | baseline R² |
|---|---|---|---:|---:|---:|---:|---:|---:|
| molecule3 | -[G-H(Tr)]/T | {"gradient_boosting": 2, "random_forest": 2, "neural_network": 1} | 5.934±1.151 | 5.485±1.907 | 0.9706±0.0179 | 4.134 | 9.668 | 0.9133 |
| molecule3 | Cp | {"gradient_boosting": 3, "neural_network": 2} | 5.410±0.933 | 5.221±0.899 | 0.3588±0.1596 | 2.827 | 6.814 | -0.0813 |
| molecule3 | H-H(Tr) | {"neural_network": 5} | 11.227±3.330 | 11.252±3.028 | 0.9754±0.0114 | 5.234 | 15.360 | 0.9560 |
| molecule3 | S | {"neural_network": 2, "xgboost": 1, "random_forest": 1, "gradient_boosting": 1} | 7.334±2.239 | 6.989±2.479 | 0.9735±0.0159 | 4.805 | 12.015 | 0.9249 |
| temperature3 | -[G-H(Tr)]/T | {"neural_network": 5} | 2.530±0.151 | 0.671±0.018 | 0.9994±0.0000 | 0.486 | 11.513 | 0.8338 |
| temperature3 | Cp | {"neural_network": 5} | 7.089±0.146 | 2.630±0.350 | 0.8861±0.0316 | 1.403 | 10.136 | -0.6680 |
| temperature3 | H-H(Tr) | {"neural_network": 5} | 16.252±0.289 | 5.093±0.258 | 0.9621±0.0038 | 2.761 | 27.095 | -0.0695 |
| temperature3 | S | {"neural_network": 5} | 4.722±0.339 | 1.411±0.082 | 0.9978±0.0003 | 0.894 | 15.323 | 0.7364 |