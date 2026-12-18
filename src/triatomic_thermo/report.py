# -*- coding: utf-8 -*-
"""随机 80:20 口径的轻量技术报告。

主报告与全部正式数字由 ``report_final.py`` 生成；本模块只保留
``python run_pipeline.py report`` 所需的稳定入口，避免旧版长报告在
23 维口径下继续输出过期文字。
"""
from __future__ import annotations

from .config import METRIC_DIR, REPORT_MD


def build(force: bool = False) -> str:
    """写出 ``outputs/report.md``；不重新训练、不改动任何指标。"""
    lines = [
        "# 随机 80:20 口径技术报告",
        "",
        "> 本文件是轻量入口。正式报告见 `outputs/report_final.md`；",
        "> 主口径结果见 `outputs_split3/report_split3.md`。",
        "",
        "## 口径说明",
        "",
        "- 输入特征：22 个光谱/组成常数 + 温度，共 **23 维**；",
        "- 最终数据表已删除非谐常数 WeX，当前为 23 维口径；",
        "- 随机 80:20 只作 best-case 参照，不能替代整分子/整温区留出。",
        "",
        "## 可用指标文件",
        "",
    ]
    if METRIC_DIR.exists():
        for p in sorted(METRIC_DIR.glob("*.csv")):
            lines.append(f"- `{p.name}`")
    else:
        lines.append("- （当前没有随机口径指标文件）")
    lines += [
        "",
        "复现命令：`python run_pipeline.py random`；",
        "正式评估：`python run_pipeline.py split3`。",
        "",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    return str(REPORT_MD)
