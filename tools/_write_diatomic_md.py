import pandas as pd
from pathlib import Path
out = Path("outputs_diatomic")
sel = pd.read_csv(out / "main_protocol_summary_selected.csv", encoding="utf-8-sig")
lines = ["# 双原子分子协议重算汇总（5 seeds × 4 模型族，按 val_rmse 选模）\n",
         "测试集在训练+验证重拟合后的指标（refit），括号为跨种子 SD；norefit 为未重拟合结果。\n",
         "| 协议 | 目标 | 选中有 | norefit RMSE | refit RMSE | refit R² | refit MAE | baseline RMSE | baseline R² |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|"]
for r in sel.itertuples(index=False):
    lines.append(f"| {r.protocol} | {r.target} | {r.selected_families} | {r.norefit_rmse_mean:.3f}±{r.norefit_rmse_sd:.3f} | {r.refit_rmse_mean:.3f}±{r.refit_rmse_sd:.3f} | {r.refit_r2_mean:.4f}±{r.refit_r2_sd:.4f} | {r.refit_mae_mean:.3f} | {r.baseline_test_rmse_mean:.3f} | {r.baseline_test_r2_mean:.4f} |")
(out / "main_protocol_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", out / "main_protocol_summary.md")
