# 审稿修订重算记录（exp，2026-12-16）

环境：Windows + `E:\重要备份\A石晋豪\研究生\机器学习\Tr_moleculer_ml`；所有命令在工程根目录下执行，CSV 以 UTF-8-SIG/UTF-8 写出。仅修改 `tools/` 下修订脚本与 `outputs_split3/`、`outputs_diatomic/`，未改 `main.tex`/`si.tex`/`src/`/`tests/`/`notebooks/`/`docs/`。

---

## 1. Burcat-40 外部验证（tuned 超参 + g0_par 基线）

### 1.1 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'
python tools\revision_burcat_tuned_allmodels.py        # 四类学习器 × 25 折嵌套众数参数；RRHO 与 g0_par 两套基线
python tools\check_pclf_pocl_fh.py                     # PClF/POCl 原始 NASA 记录与绝对焓/Gibbs 核对
```

逻辑：从 `outputs_split3/nested_cv/nested_cv_folds.csv` 取每个目标每折的 `best_params`，对每个学习器取众数（`tuned_params_mode_count`/`tuned_params_n_folds` 记录在 CSV），在全部 159 个 JANAF 分子上重拟合，Burcat-40（40 分子零泄漏外部集）上**零重拟合推理**；1000 次分子聚类 bootstrap 95% CI。`g0_par` 基线在 S/Phi 使用 `s_harmonic_parity`/`phi_rrho_parity`（与 `statistical_thermo.build_physics_features` 的 `g0_parity` 同定义），Cp/H-H 不受影响。`fH/fG/logKf` 为导出量，RRHO/g0par 两套相同。

### 1.2 结果文件

- 总表（markdown）：`outputs_split3/external_validation/burcat40_table11_tuned_allmodels.md`
- 逐模型 RRHO：`outputs_split3/external_validation/burcat40_tuned_allmodels.csv`
- 逐模型 g0_par：`outputs_split3/external_validation/burcat40_tuned_allmodels_g0par.csv`
- 合并对比：`outputs_split3/external_validation/burcat40_tuned_allmodels_both.csv`
- 与预指定模型族对比：`outputs_split3/external_validation/burcat40_tuned_allmodels_vs_prefamily.csv`
- 预测明细：`burcat40_predictions_tuned_allmodels.csv`、`burcat40_predictions_tuned_allmodels_g0par.csv`
- L0 物理基线：`burcat40_l0_baselines.csv`
- 日志：`burcat40_tuned_allmodels.log`

### 1.3 关键数值（RMSE；1000×bootstrap 95% CI 见总表）

| 目标 | 最佳 RRHO 模型 | RRHO RMSE | 最佳 g0_par 模型 | g0_par RMSE | L0 RRHO | L0 g0_par |
|---|---|---:|---|---:|---:|---:|
| Cp | RF | 6.140 | RF | 6.140 | 6.177 | 6.177 |
| S | RF | 7.340 | HGB | 6.265 | 7.758 | 6.199 |
| -[G-H(Tr)]/T | XGB | 5.732 | HGB | 4.012 | 5.910 | 3.768 |
| H-H(Tr) | HGB | 12.796 | HGB | 12.796 | 12.539 | 12.539 |
| fH | HGB | 248.278 | 同 | 248.278 | — | — |
| fG | HGB | 194.828 | 同 | 194.828 | — | — |
| logKf | RF | 16.027 | 同 | 16.027 | — | — |

- 其余模型 RRHO RMSE：Cp HGB 6.295 / XGB 6.217 / NN 6.523；S HGB 7.491 / XGB 7.382 / NN 7.692；Phi HGB 5.943 / NN 6.075；H HGB 12.796 / RF 12.827 / XGB 13.107 / NN 13.648；fH RF 254.649 / XGB 255.611 / NN 279.831；fG RF 197.769 / XGB 201.618 / NN 207.644；logKf HGB 17.142 / XGB 16.653 / NN 17.945。
- g0_par 后：S RF 6.271 / HGB 6.265 / XGB 6.466 / NN 7.210；Phi RF 4.166 / HGB 4.012 / XGB 4.248 / NN 4.492。
- 相对旧“预指定模型族”结果（`burcat40_tuned_vs_prespecified.csv`）：tuned 后 S RMSE 7.872→7.340（−0.532），Phi 6.384→5.832（−0.552），fH 263.496→255.611（−7.885），fG 219.903→215.289（−4.614），logKf 16.815→16.653（−0.162），Cp 6.151→6.140（−0.011）；H 反而 12.827→13.648（+0.822，因众数模型族为 NN）。
- 外部域偏差需如实说明：Burcat-40/JANAF 嵌套 RMSE 比（`ratio_burcat_over_janaf`）：Cp 2.60、S 1.12、Phi 0.97、H 3.03、fH 1.67、fG 1.56、logKf 1.38；且 S/Phi 上 g0_par 物理基线（6.199/3.768）仍优于部分 ML 修正（S 最佳 6.265、Phi 最佳 4.012），不能宣称 ML 在所有目标上优于 g0_par 基线。

### 1.4 PClF / POCl 核查结论

文件：`outputs_split3/external_validation/pclf_pocl_raw_nasa_records.txt`、`pclf_pocl_fh_audit.csv`、`pclf_pocl_fh_audit.txt`。

- 两者 Burcat NASA 源文件 header 的 `HF298` 都写成 `-269.299 kJ`（POCl 原值为 `-64.364 kcal × 4.184 = -269.299 kJ`，另有 `-66.8/-63.7/-60.2 kcal` 参考值注释）。
- 由各自 NASA 多项式 + 元素参考态复算：`H_abs_298.15` 与 `fH298` 均为 `-269.2974 kJ/mol`（与 header 差 0.0016 kJ/mol）；`a8*R` 亦为 `-269.2974 kJ/mol`。外部验证 CSV 的 `fH_298` 同为 `-269.2974`（差异 <1e-4）。**所以 fH 数值相同是 Burcat 原始数据本身如此，不是脚本重复行/解析错误。**
- 但两者不是同一分子参数：S 298 分别为 282.1032（PClF）与 273.0147 J/mol·K（POCl）；Cp 298 48.0582 vs 46.3709；由元素参考态得到的 `fG298` 分别为 -277.6688 与 -274.6077 kJ/mol（差 -3.0611 kJ/mol），`logKf` 48.6455 vs 48.1092。元素参考集合也不同（P+Cl2+F2 vs P+O2+Cl2）。fH 巧合相同不影响 S/G 等其它目标。

---

## 2. 双原子分子协议重算（183 分子 / 11652 行 / 64 温度点）

### 2.1 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'
python tools\revision_diatomic_main.py --protocol molecule3 --seeds 42 43 44 45 46
python tools\revision_diatomic_main.py --protocol temperature3 --seeds 42 43 44 45 46
python tools\revision_diatomic_main.py --aggregate
```

等价于 `tools\revision_diatomic_main.py` 的 5 seeds、4 模型族（RF/HGB/XGB/NN）、每目标 30 组超参搜索（验证集选参），测试用 train+val 重拟合与不重拟合两套；`train_fill` 训练集内中位数填补；splits 复用 split3 协议函数（`molecule_holdout_three_way` 与 `temperature_train_val_test`）。共享脚本中的错误映射已修正：三个振动模用各自 `wexe`/`w0xe0`（不再用 triatomic `nu3` 列；`VEA_ALIASES` 区分 `omega_e_x_e` 与 `nu3`），并加上 `te_energy_cm` 等转移特征（`features_transfer_v2.csv`）。

### 2.2 结果文件

- 汇总 markdown：`outputs_diatomic/main_protocol_summary.md`
- 跨种子选模汇总：`outputs_diatomic/main_protocol_summary_selected.csv`（测试 refit 指标按 val_rmse 选出的模型平均）
- 按模型族汇总：`outputs_diatomic/main_protocol_summary_bymodel.csv`
- 逐任务指标（160 行 = 2 协议×5 seeds×4 目标×4 模型）：`outputs_diatomic/main_protocol_metrics.csv`
- 选模明细：`outputs_diatomic/main_protocol_selected.csv`
- 特征/基线/分组：`features_transfer_v2.csv`、`baseline_quality_v2.csv`、`baseline_cp_groups.csv`
- 与旧版对照：`main_protocol_vs_old.csv`
- 运行日志：`outputs_diatomic/main_molecule3_run_v2.log`、`main_temperature3_run_v2.log`

### 2.3 关键数值（5 seeds；refit = train+val 重拟合后测试集，均值±SD）

| 协议 | 目标 | 选模族（5 seeds 分布） | norefit RMSE | refit RMSE | refit R² | refit MAE | 谐波基线 RMSE / R² |
|---|---|---|---:|---:|---:|---:|---:|
| molecule3 | Cp | GBR×3, NN×2 | 5.410±0.933 | 5.221±0.899 | 0.359±0.160 | 2.827 | 6.814 / -0.081 |
| molecule3 | S | NN×2, XGB/RF/GBR 各1 | 7.334±2.239 | 6.989±2.479 | 0.973±0.016 | 4.805 | 12.015 / 0.925 |
| molecule3 | -[G-H(Tr)]/T | GBR×2, RF×2, NN×1 | 5.934±1.151 | 5.485±1.907 | 0.971±0.018 | 4.134 | 9.668 / 0.913 |
| molecule3 | H-H(Tr) | NN×5 | 11.227±3.330 | 11.252±3.028 | 0.975±0.011 | 5.234 | 15.360 / 0.956 |
| temperature3 | Cp | NN×5 | 7.089±0.146 | 2.630±0.350 | 0.886±0.032 | 1.403 | 10.136 / -0.668 |
| temperature3 | S | NN×5 | 4.722±0.339 | 1.411±0.082 | 0.998±0.0003 | 0.894 | 15.323 / 0.736 |
| temperature3 | -[G-H(Tr)]/T | NN×5 | 2.530±0.151 | 0.671±0.018 | 0.999±0.00003 | 0.486 | 11.513 / 0.834 |
| temperature3 | H-H(Tr) | NN×5 | 16.252±0.289 | 5.093±0.258 | 0.962±0.004 | 2.761 | 27.095 / -0.070 |

### 2.4 基线质量与 Cp 分组统计（`baseline_cp_groups.csv`）

全表谐波基线：Cp R² -0.045 / RMSE 6.679（MAE 3.904，bias 3.142）；S R² 0.932 / RMSE 12.161；Phi R² 0.925 / RMSE 9.906；H R² 0.959 / RMSE 14.720。

Cp 分组（分子数 183）：电子宇称 even_electrons 98 分子 R² -0.005/RMSE 7.728，odd_electrons 85 分子 R² -0.173/RMSE 5.222；金属分组 contains_metal 119 分子 R² -0.146/RMSE 7.682、contains_metalloid 20 分子 R² 0.280/RMSE 2.915、nonmetal_only 44 分子 R² 0.195/RMSE 4.702；bias 均为正（谐波低估 Cp，均值 +2.1~+3.7 J/mol·K）；`frac_cp_above_classical` 0.65~0.79。

### 2.5 数据与对照说明（如实记录）

- 运行中发现旧协议指标文件头为 24 列、新写入行 25 列（缺 `tuning_mode` 字段），会导致 `pandas.read_csv` 报 `Expected 24 fields ... saw 25`。用 `tools/_fix_diatomic_metrics.py` 将旧行补 `tuning_mode="tuned"` 后统一重写（数值未改），再 aggregate。旧行来自此前旧版脚本；这属于输出 schema 兼容修补，不涉及模型结果。
- `main_protocol_vs_old.csv` 对比的旧 `portability.csv` 是历史版本（旧划分 n_train=8151/n_test=1780、旧特征、单种子 42 RF 网格），与新协议（8150/1716/1786、v2 特征、按 val 选模）不完全同协议；例如 S 旧测试 RMSE 4.370 看似更好，但旧验证 RMSE 5.746 且选模方式不同；新 seed42 S 候选模型中 RF 测试 RMSE 9.401、XGB 10.850，val 最低的是 XGB(4.934)。**不能把新旧差异解释为模型退化或改进**，需在正文中避免直接相减。
- temperature3 的 Cp 上 NN 选模 5/5，测试 R² 0.886；molecule3 的 Cp 仅 0.359，说明分子外推的 Cp 仍困难。`molecule3` 协议 seed42 单行也会出现 R² 0.507 等与旧版差异，原因同上。

---

## 3. 五模式物理注入消融（RF + NN，两协议×5 seeds）

### 3.1 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'
python tools\ablation_injection_multibase_split3.py --base rf
python tools\ablation_injection_multibase_split3.py --base nn --seeds 42 43 44 45 46
```

输出目录 `outputs_split3/ablation_injection_multibase/`：`raw_rf_molecule3.csv`、`raw_rf_temperature3_strict3000.csv`、`raw_rf_temperature3_refit5000.csv` 与 `raw_nn_molecule3.csv`、`raw_nn_temperature3_strict3000.csv`、`raw_nn_temperature3_refit5000.csv`；合并 `injection_multibase_raw.csv`、`injection_multibase_summary.csv`、`summary.md`、`run_rf.log`、`run_nn.log`。模式为 `direct`、`residual`、`lnq_head`、`lnq_head_tuned`、`both`；目标为 4 条曲线（Cp/S/Phi/H）；三协议为 molecule3、temperature3_strict3000、temperature3_refit5000（RF 与 NN 均跑完 5 seeds；NN job 日志末尾显示汇总写出，退出码虽被 PowerShell 记为 1 但 `--aggregate-only` 重跑退出码 0、产物完整）。

### 3.2 已有 RF 数值（详细见 `summary.md`）

- molecule3 RF：Cp direct 2.398 / residual 2.251 / lnq_head 2.124 / both 2.353；S 9.933 / 5.612 / 5.835 / 6.209；Phi 9.787 / 5.160 / 5.386 / 5.603；H 4.848 / 4.548 / 4.152 / 4.798（RMSE 均值，n=5）。
- temperature3_strict3000 RF：Cp 2.800 / 2.423 / 2.096 / 2.485；S 40.212 / 1.880 / 2.504 / 4.785；Phi 35.517 / 0.930 / 2.263 / 4.205；H 161.714 / 7.930 / 3.542 / 3.521。
- temperature3_refit5000 RF：Cp 0.684 / 0.647 / 1.164 / 2.138；S 8.453 / 0.513 / 2.472 / 4.965；Phi 7.640 / 0.259 / 2.263 / 4.498；H 42.991 / 2.728 / 2.737 / 3.874。
- 结论：residual 通常优于 direct；lnq_head 在 molecule3 上局部最好但 both 常不如 residual；temperature3_strict3000 上 residual 对 S/Phi/H 明显更强（因测试温区外推，direct 模型失真）。

### 3.3 NN 结果（与 RF 同协议、5 seeds）

- molecule3 NN（direct / residual / lnq_head / lnq_head_tuned / both，RMSE 均值±SD）：Cp 2.916±0.797 / 2.572±0.754 / 2.446±0.781 / 2.506±0.605 / 3.825±1.104；S 9.502±1.832 / 6.484±1.411 / 7.082±1.216 / 6.080±0.907 / 8.023±2.303；Phi 8.811±1.489 / 6.172±1.624 / 6.577±1.059 / 5.503±0.983 / 7.432±1.848；H 9.684±2.140 / 5.052±1.985 / 4.898±1.955 / 5.063±1.441 / 8.222±2.620。
- temperature3_strict3000 NN：Cp 2.950±0.093 / 2.777±0.129 / 3.608±0.367 / 2.776±0.847 / 3.777±0.512；S 19.058±1.971 / 3.222±0.378 / 6.679±1.961 / 4.407±3.370 / 5.269±0.695；Phi 14.953±2.036 / 2.189±0.368 / 5.937±1.794 / 3.904±3.052 / 4.491±1.135；H 26.103±6.011 / 6.662±0.148 / 8.852±1.520 / 5.903±3.374 / 8.498±1.112。
- temperature3_refit5000 NN：Cp 1.066±0.106 / 0.886±0.036 / 3.359±0.378 / 1.780±1.273 / 3.055±0.231；S 3.308±0.383 / 0.723±0.083 / 6.793±1.482 / 3.165±2.965 / 4.495±1.121；Phi 2.675±0.555 / 0.604±0.077 / 6.075±1.309 / 2.834±2.659 / 3.991±1.166；H 7.128±1.049 / 2.256±0.054 / 8.572±1.171 / 4.063±3.623 / 7.213±0.368。
- 观察：NN 下 residual 普遍优于 direct（molecule3 Cp 2.572 vs 2.916；temperature3_strict3000 S 3.222 vs 19.058；refit5000 S 0.723 vs 3.308）；lnq_head_tuned 的数值在两基学习器间完全相同（Cp 2.506、S 6.080、Phi 5.503、H 5.063），因为 lnq 输出层系数由独立内部验证选出、不依赖基学习器；`both`（双层叠加）在多数目标上并未优于单独 residual（NN molecule3 Cp 3.825 vs 2.572；H 8.222 vs 5.052；RF temperature3_strict3000 S 4.785 vs 1.880），支持正文“两层叠加未带来一致收益”的表述。原始数值见 `injection_multibase_summary.csv` / `summary.md`（已含三协议，脚本首句原“两协议”已修正为“三协议”）。

---

## 4. 表 7 公开方法 95% CI 核对 + 同预算敏感性

### 4.1 CI 重算与核对

```powershell
$env:PYTHONIOENCODING='utf-8'
python tools\revision_table7_ci.py
```

- 输入：`outputs_split3/public_benchmarks/public_methods/public_methods_oof_predictions.csv`（860795 行 OOF，159 分子）。
- 15 行 × 7 目标（含 5 条 physical/classical 基线与 15 个完整方法行；缺失目标记 —），1000 次分子聚类 bootstrap（rmse seed=42 / mae seed=43 / r2 seed=44）。
- 输出：`outputs_split3/public_benchmarks/public_methods/table7_ci_15rows.md`、`table7_ci_15rows_wide.csv`、`table7_ci_long_recomputed.csv`、`table7_ci_vs_stored_diff.csv`。
- 核对：与 `public_methods_summary.csv` 自带 CI 的逐格最大绝对差：rmse 2.84e-14，rmse_ci_lo 5.68e-14，rmse_ci_hi 2.84e-14，mae 2.84e-14，mae_ci_lo 2.84e-14，mae_ci_hi 8.53e-14，r2 1.11e-16，r2_ci_lo 1.67e-16，r2_ci_hi 1.11e-16（浮点级一致）。
- 代表性数值：MT-TCNN Cp 2.609 [2.180,3.050]；Stacking Cp 2.291 [1.922,2.690]；Δ-ML RF Cp 2.313 [1.943,2.709]；Δ-ML XGB S 6.261 [4.652,8.138]；Stacking logKf 11.888 [10.518,13.271]。完整见 md。

### 4.2 同预算敏感性（代表性超参网格）

```powershell
$env:PYTHONIOENCODING='utf-8'
python tools\public_method_sensitivity_split3.py --method mttcnn --threads 2 --mttcnn-configs epochs_120,lam_0.0,lr_6e-3
python tools\public_method_sensitivity_split3.py --method stacking --threads 2 --stack-folds 0 --stack-targets fH
```

**MT-TCNN**（5 折同分子留出，4 目标 RMSE 折均值±SD；输出 `outputs_split3/public_benchmarks/public_method_sensitivity/mttcnn_sensitivity_raw.csv`、`mttcnn_sensitivity_summary.csv`、`mttcnn_sensitivity.md`、`mttcnn_run_v2.log`）：

| 配置 | Cp | S | -[G-H(Tr)]/T | H-H(Tr) |
|---|---:|---:|---:|---:|
| default(260, 0.25, 3e-3, 128-64) | 2.587±0.366 | 7.041±1.649 | 6.648±1.483 | 5.502±0.840 |
| epochs_120 | 2.959±0.394 | 8.147±1.873 | 7.833±1.883 | 7.272±2.234 |
| lam_0.0 | 2.580±0.277 | 6.908±1.412 | 6.285±1.515 | 5.100±0.612 |
| lr_6e-3 | 2.245±0.408 | 6.376±1.462 | 5.945±1.248 | 4.566±0.976 |

（5 折平均的 Cp 2.587 与表 7 pooled OOF 的 2.609 略有差异是因为前者是折 RMSE 均值、后者是全量 OOF pooled RMSE；两者在相同 folds/seeds 下协议一致。）未跑配置：epochs_400、lam_0.5、lr_1e-3、width_64-32（时间限制，明确未完成）。

**Stacking-Ens**（fold 0，fH；输出 `stacking_sensitivity_raw.csv`、`stacking_sensitivity_summary.csv`、`stacking_sensitivity.md`、`stacking_run.log`）：
- default_base_inner3（4 基学习器，内层 3 折）：Ridge α=0.1/1/10/100 与 linear 均为 RMSE 159.398（MAE 116.984，R² 0.717）；Ridge α=1000 159.397；hgb_meta 185.472。
- default_base_inner5：Ridge 157.549（MAE 117.771，R² 0.723），hgb_meta 165.601。
- no_nn_base_inner3：Ridge 166.124（MAE 122.053，R² 0.692），hgb_meta 180.712。
- 结论：meta 正则化 α 在该尺度下几乎无影响（线性与 Ridge 等价）；内层 3→5 折略好（159.4→157.5）；去掉 NN 基学习器变差（166.1）；HGB meta 明显更差；敏感性仅在 fold 0 / fH 上（其他目标与折未全量重跑，已明确说明）。

---

## 5. 未完成/限制清单

1. 五模式消融覆盖 RF 与 NN 两基学习器、三协议、5 seeds（任务原文要求“两协议、至少 5 seeds”，已超过）。
2. 公开方法敏感性为代表性网格而非全网格：MT-TCNN 只跑 default/epochs_120/lam_0.0/lr_6e-3 四个配置（未跑 epochs_400、lam_0.5、lr_1e-3、width_64-32）；Stacking 只跑 fold 0 / fH（非 5 折×7 目标）。
3. 双原子旧版 `portability.csv` 与新协议不完全可比（见 2.5），正文不能把 `main_protocol_vs_old.csv` 的差值直接当作方法改进。
4. Burcat-40 上 S/Phi 的 ML 修正未稳定超过 g0_par 物理基线；外推误差比（Burcat/JANAF）>1。需在正文中如实说明。
5. PClF/POCl 的 fH 相同源于 Burcat 原始数据（两者 header 均 -269.299 kJ，多项式复算 -269.2974），并非重复数据错误；但两者 S/Cp/fG 不同。
6. 临时辅助脚本 `tools/_fix_diatomic_metrics.py`、`tools/_write_diatomic_md.py` 为输出修补/汇总用，未改模型逻辑。
