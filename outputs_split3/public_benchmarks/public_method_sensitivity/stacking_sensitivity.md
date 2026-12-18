# Stacking-Ens（Bounaceur 风格）代表性超参敏感性（fold 0，按可用目标）

基学习器组合/内层折数需重训基学习器；meta 超参在同一 OOF meta 特征上评估。表中为测试折 RMSE（单折，不做跨折SD）。默认配置：4 基学习器、内层 3 折、meta Ridge alpha=10。

| 基配置 | 目标 | meta | RMSE | MAE | R² |
|---|---|---|---:|---:|---:|
| default_base_inner3 | fH | hgb_meta | 185.472 | 138.070 | 0.616 |
| default_base_inner3 | fH | linear | 159.398 | 116.984 | 0.717 |
| default_base_inner3 | fH | ridge_0.1 | 159.398 | 116.984 | 0.717 |
| default_base_inner3 | fH | ridge_1 | 159.398 | 116.984 | 0.717 |
| default_base_inner3 | fH | ridge_10(default) | 159.398 | 116.984 | 0.717 |
| default_base_inner3 | fH | ridge_100 | 159.398 | 116.984 | 0.717 |
| default_base_inner3 | fH | ridge_1000 | 159.397 | 116.984 | 0.717 |
| default_base_inner5 | fH | hgb_meta | 165.601 | 123.794 | 0.694 |
| default_base_inner5 | fH | linear | 157.549 | 117.771 | 0.723 |
| default_base_inner5 | fH | ridge_0.1 | 157.549 | 117.771 | 0.723 |
| default_base_inner5 | fH | ridge_1 | 157.549 | 117.771 | 0.723 |
| default_base_inner5 | fH | ridge_10(default) | 157.549 | 117.771 | 0.723 |
| default_base_inner5 | fH | ridge_100 | 157.549 | 117.771 | 0.723 |
| default_base_inner5 | fH | ridge_1000 | 157.549 | 117.772 | 0.723 |
| no_nn_base_inner3 | fH | hgb_meta | 180.712 | 135.037 | 0.636 |
| no_nn_base_inner3 | fH | linear | 166.124 | 122.053 | 0.692 |
| no_nn_base_inner3 | fH | ridge_0.1 | 166.124 | 122.053 | 0.692 |
| no_nn_base_inner3 | fH | ridge_1 | 166.124 | 122.053 | 0.692 |
| no_nn_base_inner3 | fH | ridge_10(default) | 166.124 | 122.053 | 0.692 |
| no_nn_base_inner3 | fH | ridge_100 | 166.124 | 122.053 | 0.692 |
| no_nn_base_inner3 | fH | ridge_1000 | 166.123 | 122.053 | 0.692 |

注：因 Stacking 需反复训练 4 个基学习器（含 NN），敏感性限定在代表性 fold/target 上，用于检验结论对 meta 正则化、内层折数与基学习器集合的稳健性，非全 5 折×7 目标重跑。