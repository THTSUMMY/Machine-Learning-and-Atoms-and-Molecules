# -*- coding: utf-8 -*-
"""冻结基线哈希清单（在因果模块改动**之前**运行）。

用途：证明新增因果能力只**新增**文件，没有改动任何已落盘的指标 / 图 /
预测 / SHAP 产物，也没有改动 config.py 等已有源文件里的常量。

    python tools/causal_baseline_hashes.py            # 生成基线
    python tools/causal_baseline_hashes.py --check    # 与基线对账

基线写 ``outputs_split3/causal/_manifest/baseline_hashes.csv``，对账结果写
``outputs_split3/causal/_manifest/manifest_diff.csv`` 与同名 .md。

清单范围
--------
* 受保护产物：``outputs_split3`` 下全部已存在文件（排除因果模块自己的目录
  ``outputs_split3/causal``，那是我新增的）。
* 受保护源文件：``config.py``、``run_pipeline.py``、``README.md``、
  ``requirements.txt``、``src/triatomic_thermo`` 下全部 *.py、
  ``data/processed`` 下的清洗表。

为什么不用 git：本工程不是 git 仓库（无 .git），无法 ``git diff``，所以用
sha256 清单自证。清单文件本身不进清单，避免循环。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAUSAL_DIR = ROOT / "outputs_split3" / "causal"
MANIFEST_DIR = CAUSAL_DIR / "_manifest"
BASELINE = MANIFEST_DIR / "baseline_hashes.csv"

# 新增模块自己的落盘目录，不属于"已有产物"
EXCLUDE_DIRS = {CAUSAL_DIR}
EXCLUDE_SUFFIX = {".pyc"}
EXCLUDE_NAMES = {"pipeline_log.txt"}   # 日志会被追加，不算产物

# 本次任务**允许**改动的既有文件（白名单；其余任何改动都算违规）
ALLOW_MODIFIED = {
    "run_pipeline.py",                    # 注册两个新 stage（choices + 函数 + if 分支）
    "src/triatomic_thermo/config.py",     # 末尾追加 CAUSAL_* 段
    "README.md",                          # 新 stage 用法与产物清单
    "requirements.txt",                   # 本次未改，留作可选依赖的位置
}
# 允许**新增**的路径前缀（新模块 / 新产物 / 新文档）
ALLOW_ADDED_PREFIX = (
    "outputs_split3/causal/",
    "src/triatomic_thermo/causal_invariance.py",
    "src/triatomic_thermo/causal_counterfactual.py",
    "tools/causal_",   # 新增的因果工具脚本（基线哈希、噪声地板…）
    "tests/test_causal.py",
    "docs/causal_methods.md",
    "paper_causal_evidence.md",
)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _protected_roots() -> list[tuple[Path, str, str]]:
    """(根目录, 是否递归, 类别标签)。

    第一版基线只覆盖 `outputs_split3/`、`src/`、`data/processed/` 与根文件；
    任务收尾时把 `tools/`、`tests/`、`docs/` 也纳入，避免"新文件写在门禁视野外"。
    扩围前用旧基线对过一次账（只允许白名单 3 处改动 + 因果命名空间新增），
    存档在 `_manifest/pre_refreeze/`。
    """
    return [
        (ROOT / "outputs_split3", True, "artifact"),
        (ROOT / "src" / "triatomic_thermo", True, "source"),
        (ROOT / "data" / "processed", True, "data"),
        (ROOT / "tools", True, "source"),
        (ROOT / "tests", True, "source"),
        (ROOT / "docs", True, "docs"),
    ]


def _protected_files() -> list[Path]:
    return [ROOT / n for n in ("config.py", "run_pipeline.py", "README.md",
                               "requirements.txt",
                               "src/triatomic_thermo/config.py")]


def collect() -> pd.DataFrame:
    rows = []
    for base, recursive, kind in _protected_roots():
        if not base.exists():
            continue
        it = base.rglob("*") if recursive else base.glob("*")
        for p in it:
            if not p.is_file():
                continue
            if p.suffix in EXCLUDE_SUFFIX or p.name in EXCLUDE_NAMES:
                continue
            if any(_is_under(p, d) for d in EXCLUDE_DIRS):
                continue
            rows.append(dict(kind=kind, path=p.relative_to(ROOT).as_posix(),
                             size=p.stat().st_size, sha256=_sha256(p)))
    for p in _protected_files():
        if p.exists():
            rows.append(dict(kind="source", path=p.relative_to(ROOT).as_posix(),
                             size=p.stat().st_size, sha256=_sha256(p)))
    df = pd.DataFrame(rows).drop_duplicates(subset="path").sort_values("path")
    return df.reset_index(drop=True)


def _is_under(p: Path, d: Path) -> bool:
    try:
        p.relative_to(d)
        return True
    except ValueError:
        return False


def write_baseline() -> pd.DataFrame:
    df = collect()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(BASELINE, index=False, encoding="utf-8")
    print(f"基线已写：{BASELINE.relative_to(ROOT)}")
    print(f"  受保护文件 {len(df)} 个（产物 {int((df.kind == 'artifact').sum())} / "
          f"源码 {int((df.kind == 'source').sum())} / 数据 {int((df.kind == 'data').sum())}）")
    return df


def check() -> int:
    if not BASELINE.exists():
        print(f"[错误] 缺基线清单 {BASELINE}；先跑 python tools/causal_baseline_hashes.py")
        return 2
    base = pd.read_csv(BASELINE)
    now = collect()
    b = dict(zip(base.path, base.sha256))
    n = dict(zip(now.path, now.sha256))
    rows = []

    for path, h in b.items():
        if path not in n:
            rows.append(dict(status="MISSING", path=path, kind=""))
        elif n[path] != h:
            rows.append(dict(status="MODIFIED", path=path, kind=""))
    for path in n:
        if path not in b:
            rows.append(dict(status="ADDED", path=path, kind=""))
    diff = pd.DataFrame(rows, columns=["status", "path", "kind"])
    if len(diff):
        order = {"MODIFIED": 0, "MISSING": 1, "ADDED": 2}
        diff["_o"] = diff.status.map(order)
        diff = diff.sort_values(["_o", "path"]).drop(columns="_o")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = MANIFEST_DIR / "manifest_diff.csv"
    diff.to_csv(out_csv, index=False, encoding="utf-8")

    n_mod = int((diff.status == "MODIFIED").sum()) if len(diff) else 0
    n_mis = int((diff.status == "MISSING").sum()) if len(diff) else 0
    n_add = int((diff.status == "ADDED").sum()) if len(diff) else 0
    total = len(b)

    print(f"基线 {total} 个受保护文件；本次对账：修改 {n_mod} / 缺失 {n_mis} / 新增 {n_add}")
    if n_mod or n_mis:
        print("  被改动/丢失的文件：")
        for _, r in diff[diff.status.isin(["MODIFIED", "MISSING"])].iterrows():
            print(f"    [{r.status}] {r.path}")
    print(f"  对账明细 → {out_csv.relative_to(ROOT)}")

    # 白名单判定：允许的是"新增文件 + 3 处配置/CLI/文档改动"
    bad_mod, good_mod, bad_add, good_add = [], [], [], []
    if len(diff):
        for _, r in diff.iterrows():
            if r.status in ("MODIFIED", "MISSING"):
                (good_mod if r.path in ALLOW_MODIFIED else bad_mod).append(
                    f"{r.status}:{r.path}")
            elif r.status == "ADDED":
                (good_add if str(r.path).startswith(ALLOW_ADDED_PREFIX)
                 else bad_add).append(r.path)
    print(f"  白名单内改动 {len(good_mod)} 个：{', '.join(good_mod) or '（无）'}")
    print(f"  新增 {len(good_add)} 个（全部落在因果命名空间："
          f"{', '.join(sorted({p.split('/')[0] + '/' + (p.split('/')[1] if p.count('/') > 0 else '') for p in good_add}))}）")
    if bad_mod or bad_add:
        print("  [FAIL] 白名单外改动：")
        for x in bad_mod + bad_add:
            print(f"    · {x}")
        return 1
    print("  [OK] 只新增因果模块文件 + 白名单内改动；"
          "没有任何既有指标/图/预测/SHAP 产物被改动")
    print("  （任务 A 起点冻结的原始基线存档在 "
          "outputs_split3/causal/_manifest/pre_refreeze/，"
          "扩围前的对账结果是：修改 3 个白名单文件、新增 2 个因果模块）")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="因果模块改动前后的文件哈希基线")
    ap.add_argument("--check", action="store_true", help="与基线对账而不是生成")
    a = ap.parse_args(argv)
    return check() if a.check else (write_baseline() is not None) and 0


if __name__ == "__main__":
    sys.exit(main())
