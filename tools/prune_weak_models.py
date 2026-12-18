# -*- coding: utf-8 -*-
"""归档并剔除 config.PRUNED_MODELS 指定的 (目标, 模型) 产物。

分四步，全部先归档再动手，任何一步都能从 ``_pruned/<时间戳>/`` 还原：

    1. 归档图表   fig02_parity_<模型>.*（两套口径）
    2. 归档模型   model_<目标>_<模型>.joblib（两套口径）
    3. 抽存行     metrics / predictions / feature_importance 里被剔的那几行
    4. 过滤表     原地重写上述 CSV，去掉被剔的 (目标, 模型)

为什么不直接删 CSV 里的行：指标表是「训练跑出来的证据」，删掉就再也算不出
「NN 在 Cp 上有 0.999」这类对照。归档一份被剔行，报告脚注才有据可查。

用法::

    python tools/prune_weak_models.py            # 只打印计划，不动文件
    python tools/prune_weak_models.py --apply    # 执行

注意：本脚本只处理**已落盘**的产物。要让后续训练不再产生被剔组合，
靠的是 ``config.PRUNED_MODELS`` —— 本脚本不修改配置。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from triatomic_thermo import pruning  # noqa: E402
from triatomic_thermo.config import (FIG_DIR, FIG_DIR_G, METRIC_DIR,  # noqa: E402
                                     METRIC_DIR_G, MODEL_DIR, MODEL_DIR_G,
                                     PRED_DIR, PRED_DIR_G, TARGETS)

ARCHIVE_ROOT = ROOT / "_pruned"


def pairs() -> list[tuple[str, str]]:
    return [(r.target, r.model) for r in pruning.summary().itertuples()]


def plan_figures() -> list[Path]:
    out: list[Path] = []
    for tgt, model in pairs():
        folder = TARGETS[tgt]["folder"]
        for root in (FIG_DIR, FIG_DIR_G):
            for ext in (".png", ".pdf"):
                p = root / folder / f"fig02_parity_{model}{ext}"
                if p.exists():
                    out.append(p)
    return out


def plan_models() -> list[Path]:
    out: list[Path] = []
    for tgt, model in pairs():
        name = f"model_{TARGETS[tgt]['short']}_{model}.joblib"
        for root in (MODEL_DIR, MODEL_DIR_G):
            p = root / name
            if p.exists():
                out.append(p)
    return out


def plan_tables() -> list[Path]:
    """所有可能含 target+model 两列的 CSV（含 _parts 分片）。"""
    out: list[Path] = []
    for d in (METRIC_DIR, METRIC_DIR_G, PRED_DIR, PRED_DIR_G):
        if not d.exists():
            continue
        out += sorted(d.glob("*.csv"))
        if (d / "_parts").exists():
            out += sorted((d / "_parts").glob("*.csv"))
    return out


def _pruned_mask(df: pd.DataFrame) -> pd.Series:
    bad = {(t, m) for t, m in pairs()}
    return pd.Series([(t, m) in bad for t, m in zip(df["target"], df["model"])],
                     index=df.index)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="归档并剔除最弱模型产物")
    ap.add_argument("--apply", action="store_true",
                    help="真正执行；缺省只打印计划")
    a = ap.parse_args(argv)

    figs, models, tables = plan_figures(), plan_models(), plan_tables()
    print("剔除策略：")
    print(pruning.summary().to_string(index=False))
    print(f"\n图表 {len(figs)} 个 / 模型 {len(models)} 个 / 待查表 {len(tables)} 个")
    for p in figs + models:
        print(f"  - {p.relative_to(ROOT)}")

    # 先统计各表将被抽出的行数，方便判断计划是否符合预期
    doomed: list[tuple[Path, int]] = []
    for p in tables:
        try:
            head = pd.read_csv(p, nrows=3, encoding="utf-8-sig")
        except Exception:
            continue
        if not {"target", "model"}.issubset(head.columns):
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        n = int(_pruned_mask(df).sum())
        if n:
            doomed.append((p, n))

    print(f"\n含被剔行的表 {len(doomed)} 个，合计 {sum(n for _, n in doomed)} 行")
    for p, n in doomed:
        print(f"  - {p.relative_to(ROOT)}: {n} 行 / {sum(1 for _ in open(p, encoding='utf-8-sig')) - 1}")

    if not a.apply:
        print("\n[dry-run] 未改动任何文件；加 --apply 执行。")
        return 0

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    arch = ARCHIVE_ROOT / stamp
    (arch / "files").mkdir(parents=True, exist_ok=True)
    (arch / "rows").mkdir(parents=True, exist_ok=True)

    moved = []
    for p in figs + models:
        dst = arch / "files" / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dst))
        moved.append(p)

    removed_rows = []
    for p, _ in doomed:
        df = pd.read_csv(p, encoding="utf-8-sig")
        mask = _pruned_mask(df)
        out = arch / "rows" / (p.parent.name + "__" + p.name)
        df.loc[mask].to_csv(out, index=False, encoding="utf-8-sig")
        df.loc[~mask].to_csv(p, index=False, encoding="utf-8-sig")
        removed_rows.append((p, int(mask.sum())))

    # 不用 DataFrame.to_markdown：它依赖 tabulate，本环境未必装
    pr = pruning.summary()
    pr_lines = ["| 目标 | 模型 | 中文名 |", "|---|---|---|"]
    pr_lines += [f"| {r.target} | {r.model} | {r.model_short} |"
                 for r in pr.itertuples()]
    manifest = [
        "# 剔弱归档清单", "",
        f"- 时间：{stamp}",
        "- 策略来源：`config.PRUNED_MODELS`（主口径随机 8:2 与分组 5 折的并集）",
        "", "## 剔除的组合", "", *pr_lines, "", "## 归档的图表与模型", "",
    ]
    manifest += [f"- `{p.relative_to(ROOT)}`" for p in moved]
    manifest += ["", "## 从表中抽出的行", ""]
    manifest += [f"- `{p.relative_to(ROOT)}`：{n} 行 → `rows/{p.parent.name}__{p.name}`"
                 for p, n in removed_rows]
    manifest += ["", "还原方式：把 `files/` 下的文件移回原路径，"
                 "并把 `rows/` 里的行拼回对应 CSV。", ""]
    (arch / "manifest.md").write_text("\n".join(manifest), encoding="utf-8")

    print(f"\n完成：移走 {len(moved)} 个文件，过滤 {len(removed_rows)} 张表")
    print(f"归档：{arch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
