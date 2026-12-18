# 因果审计基线哈希清单说明

`baseline_hashes.csv` 是因果模块改动前冻结的历史文件哈希清单；它同时登记了清洗表 v4 与 v5，用于证明冻结前后文件未被修改。当前主流程 `src/triatomic_thermo/config.py` 使用 v5，因果产物已通过 `tools/causal_audit_deliverables.py` 与当前落盘结果核对（28 张图、322 行不变性表、3 张反事实表）。
