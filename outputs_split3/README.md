# outputs_split3 结果索引

- 综合总报告：[report_integrated.md](report_integrated.md)
- 5×5 重复分组嵌套交叉验证（3×30 内层选模、四协议 159 分子 CI、94/65 光谱分层、159 分子块置换检验与学习曲线）：[nested_cv/](nested_cv/)
- 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、特征关联消融与四曲线敏感性分解：[public_benchmarks/](public_benchmarks/)
- Burcat-40 跨库零重拟合外部验证（含 21D 无 D0/De 生成量主口径、★1 配方分层、g0_par 可迁移性与 A–E 破局）：[external_validation/report_external_burcat40.md](external_validation/report_external_burcat40.md) ｜ [external_validation/report_breakthrough_control.md](external_validation/report_breakthrough_control.md)
- 五模式物理知识注入消融与伪偏移验证：[ablation_injection/summary.md](ablation_injection/summary.md)
- 两套三段划分主结果：[report_split3.md](report_split3.md)
- 物理基线对照：[baselines/](baselines/) ｜ [report_ml_vs_baseline.md](report_ml_vs_baseline.md)
- 族/元素/温度/逐分子误差诊断：[diagnostics/](diagnostics/)
- 同模型分裂保形校准与分布外风险—覆盖：[uq/](uq/)
- 跨段条件斜率稳定性与结构通道分解：[causal/](causal/)
- 多任务神经网络原型（3 种子）：[mtl/](mtl/)
- 出版级矢量图表（正文 6 主图 `fig01_workflow_panorama..fig06_deployment_diagnostics` 与补充图）由 tools/generate_revision_figures.py 和 tools/generate_round3_figures.py 在本地生成。
