# 口径说明

本目录的 `injection_multi_summary.csv` 是**单基学习器管线复核**（`public_benchmarks.run_injection_ablation_multi`，RF，5 种子 42–46）。

正文表 8、图 6(a) 与支持信息表 S13 统一采用 `outputs_split3/ablation_injection_multibase/injection_multibase_summary.csv`（RF/NN 双基学习器、同 5 种子、同协议）中的 RF/NN 行；两套运行在模式 I–III 完全一致，仅模式 IV 的 `both` 行在第 3–4 位小数存在差异（来自两次运行时的模型代码状态），因此**不得混用两者**。本目录的 `pseudo_offset_summary.csv` 仍为图 6(b) 伪偏移比值的来源。
