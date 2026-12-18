# -*- coding: utf-8 -*-
"""数据源路径解析的回归测试（P2）。

守三件事：
1. 默认相对路径能解析到项目内 34 列主表；
2. 相对路径从仓库根/工程根都能找到；
3. 文件缺失时给出可执行的修复提示，而不是 pandas 的裸 FileNotFoundError。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import data_loader  # noqa: E402
from triatomic_thermo.config import ROOT as PKG_ROOT  # noqa: E402


def test_default_raw_resolves():
    p = data_loader.resolve_raw_path()
    assert p.exists(), p
    assert p.name == "JANAF_triatomic_master.xlsx"
    assert p == (PKG_ROOT / "data" / "processed" / p.name).resolve()


def test_relative_path_is_portable():
    p = data_loader.resolve_raw_path("data/processed/JANAF_triatomic_master.xlsx")
    assert p.exists(), p


def test_missing_file_has_friendly_error():
    try:
        data_loader.resolve_raw_path("definitely_missing_janaf.xlsx")
    except FileNotFoundError as exc:
        msg = str(exc)
        assert "主数据表不存在" in msg
        assert "JANAF_MASTER_XLSX" in msg
        assert "definitely_missing_janaf.xlsx" in msg
    else:  # pragma: no cover
        raise AssertionError("缺失文件必须抛 FileNotFoundError")


if __name__ == "__main__":
    test_default_raw_resolves()
    test_relative_path_is_portable()
    test_missing_file_has_friendly_error()
    print("ALL PASS")
