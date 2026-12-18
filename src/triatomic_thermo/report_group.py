# -*- coding: utf-8 -*-
"""整分子分组的轻量技术报告入口。

正式结果见 ``outputs_split3/report_split3.md``（molecule3/temperature3）
与 ``outputs/report_final.md``。本模块只保证 ``run_pipeline.py group``
在 23 维口径下仍可写出一个不会引用旧版数字的说明页。
"""
from __future__ import annotations

from .config import REPORT_MD_G


def build(force: bool = False) -> str:
    lines = [
        "# 整分子分组口径技术报告",
        "",
        "> 本文件是轻量入口。正式结果见 `outputs_split3/report_split3.md`。",
        "",
        "## 当前口径",
        "",
        "- 23 维：22 个光谱/组成常数 + 温度；",
        "- 非谐常数 WeX 已从最终数据表删除，不再进入特征或缺失统计；",
        "- 分组按分子切分，同一分子的全部温度点同段；",
        "- 随机 80:20 仅作 best-case 参照。",
        "",
        "复现：`python run_pipeline.py group` 或 `python run_pipeline.py split3`。",
        "",
    ]
    REPORT_MD_G.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_G.write_text("\n".join(lines), encoding="utf-8")
    return str(REPORT_MD_G)
