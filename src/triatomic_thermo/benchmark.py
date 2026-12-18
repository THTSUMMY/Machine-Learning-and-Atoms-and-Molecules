"""把 23 维两套正式划分口径并到一张基准表。

只保留 molecule3 / temperature3：用 ``best_models_<protocol>.csv`` 的
``val_r2`` 选中模型（验证集选参，测试集只评估一次）。

random / group 是旧口径的 legacy 结果，已不进入当前基准表；
旧文件保留在 ``outputs_split3/benchmark/`` 仅作历史归档。
"""

from __future__ import annotations

import pandas as pd

from . import config as C

OUT = C.OUT_SPLIT3
LEGACY = OUT / "benchmark"
BENCH_CSV = C.METRIC_DIR_3 / "benchmark_summary.csv"
BENCH_MD = OUT / "report_benchmark.md"

SOURCES = [
    ("molecule3", C.METRIC_DIR_3 / "metrics_molecule3.csv", "val", None),
    ("temperature3", C.METRIC_DIR_3 / "metrics_temperature3.csv", "val", None),
]


def _pick_random(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for tgt, sub in df.groupby("target"):
        r = sub.sort_values("r2", ascending=False).iloc[0]
        out.append({"target": tgt, "model": r["model"], "r2": r["r2"],
                    "rmse": r["rmse"], "rmse_l0": r.get("rmse_l0"),
                    "skill": r.get("skill_score"), "n": r.get("n")})
    return pd.DataFrame(out)


def _pick_val(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for tgt, sub in df.groupby("target"):
        r = sub.sort_values("val_r2", ascending=False).iloc[0]
        out.append({"target": tgt, "model": r["model"], "r2": r["r2"],
                    "rmse": r["rmse"], "rmse_l0": r.get("rmse_l0"),
                    "skill": r.get("skill_score"), "n": r.get("n"),
                    "val_r2": r.get("val_r2")})
    return pd.DataFrame(out)


def build() -> dict:
    rows = []
    for protocol, path, how, fallback in SOURCES:
        if not path.exists() and fallback is not None:
            path = fallback
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        picked = _pick_val(df) if how == "val" else _pick_random(df)
        picked.insert(0, "protocol", protocol)
        rows.append(picked)
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(BENCH_CSV, index=False, encoding="utf-8-sig")

    piv_r2 = tab.pivot_table(index="target", columns="protocol", values="r2")
    piv_rmse = tab.pivot_table(index="target", columns="protocol", values="rmse")
    order = [p for p, _, _, _ in SOURCES if p in piv_r2.columns]
    piv_r2 = piv_r2.reindex([t for t in C.TARGET_ORDER if t in piv_r2.index])[order]
    piv_rmse = piv_rmse.reindex(piv_r2.index)[order]

    def md(piv: pd.DataFrame, fmt: str) -> list[str]:
        out = ["| target | " + " | ".join(piv.columns) + " |",
               "|---|" + "|".join(["---:"] * len(piv.columns)) + "|"]
        for tgt, row in piv.iterrows():
            out.append("| " + str(tgt) + " | " +
                       " | ".join(fmt.format(v) for v in row.values) + " |")
        return out

    lines = ["# 划分口径基准：23 维两套三段外推协议", "",
             "| 协议 | 选模方式 | 含义 |", "|---|---|---|",
             "| molecule3（分子外推三段） | 验证集最小 RMSE（等价最高 val_r2）选中 | 未见分子 + 全温区（100–6000 K） |",
             "| temperature3（温区外推三段） | 验证集最小 RMSE 选中（含验证段重拟合） | 全部 159 分子，测试段 ≥5000 K |",
             "", "## 测试集 R²", ""]
    lines += md(piv_r2.round(3), "{:.3f}")
    lines += ["", "## 测试集 RMSE（物理单位）", ""]
    lines += md(piv_rmse.round(3), "{:.3f}")
    lines += ["", "> 含随机 8:2（插值上界）、5×5 重复分组嵌套交叉验证及温区严格 `<3000 K` / 重拟合 `<5000 K` 双上限的统一四协议对照见 `outputs_split3/nested_cv/four_protocols/unified_four_protocols.csv` 与 `outputs_split3/report_integrated.md`。", ""]
    BENCH_MD.write_text("\n".join(lines), encoding="utf-8")
    return {"n_rows": len(tab), "csv": str(BENCH_CSV),
            "md": str(BENCH_MD)}


if __name__ == "__main__":
    print(build())
