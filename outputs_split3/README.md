# outputs_split3 结果索引

- 表 2 与图 3 同预算、表 S16 交叉替换、表 5 与图 5 外部评估：[controlled_review/](controlled_review/)
- 综合总报告：[report_integrated.md](report_integrated.md)
- 5×5 重复分组嵌套交叉验证（3×30 内层选模、四协议 159 分子 CI、94/65 光谱分层、159 分子块置换检验与学习曲线）：[nested_cv/](nested_cv/)
- 17+1 行公开/经典方法 2×2 析因对标（3 轮 × 5 折）、特征关联消融与四曲线敏感性分解：[public_benchmarks/](public_benchmarks/)
- Burcat-40 跨库零重拟合外部验证（扩展实验与 A–E 对照）：[external_validation/report_external_burcat40.md](external_validation/report_external_burcat40.md) ｜ [external_validation/report_breakthrough_control.md](external_validation/report_breakthrough_control.md)
- 表 4、图 4c、d 和表 S15 [五模式消融](ablation_injection_multibase/summary.md) · 表 S17 [基线差值](ablation_injection/summary.md)
- 两套三段划分主结果：[report_split3.md](report_split3.md)
- 物理基线对照：[baselines/](baselines/) ｜ [report_ml_vs_baseline.md](report_ml_vs_baseline.md)
- 族/元素/温度/逐分子误差诊断：[diagnostics/](diagnostics/)
- 同模型分裂保形校准与分布外风险—覆盖：[uq/](uq/)
- 跨段条件斜率稳定性与结构通道分解：[causal/](causal/)
- 多任务神经网络原型（3 种子）：[mtl/](mtl/)
- 出版级矢量图表（正文 6 主图 `fig01_workflow_panorama..fig06_empirical_coverage` 与补充图）由 tools/generate_revision_figures.py 和 tools/generate_round3_figures.py 在本地生成。
