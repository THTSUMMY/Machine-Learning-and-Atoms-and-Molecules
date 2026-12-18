# -*- coding: utf-8 -*-
"""
报告生成的公共件：取数、表格、插图、图号。

两套报告（``outputs/report.md`` 与 ``outputs_group/report_group.md``）共用这里的
实现，差异只在调用 :func:`use` 时指定不同的 metric / fig / 输出路径。

图号按**图片实际出现顺序**自动递增。手写号在增删章节时必然错位；这里缺图
直接跳过编号，不会留下空洞，也不会两套报告互相串味（每套报告开头 reset 一次）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FIG_DIR, METRIC_DIR, REPORT_MD

_CTX: dict[str, Path] = {"metric": METRIC_DIR, "fig": FIG_DIR,
                         "report": REPORT_MD}
_FIG = [0]


def use(metric_dir=None, fig_dir=None, report_path=None) -> None:
    """切换报告的数据源与输出位置。"""
    if metric_dir is not None:
        _CTX["metric"] = Path(metric_dir)
    if fig_dir is not None:
        _CTX["fig"] = Path(fig_dir)
    if report_path is not None:
        _CTX["report"] = Path(report_path)


def ctx() -> dict[str, Path]:
    return dict(_CTX)


def reset_fig_no() -> None:
    _FIG[0] = 0


def f(v, nd: int = 3) -> str:
    """数值格式：非有限值统一显示 '—'，过大用科学计数。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    if abs(v) >= 1e4:
        return f"{v:.2e}"
    return f"{v:.{nd}f}"


def table(df: pd.DataFrame, cols: list[str], heads: list[str]) -> str:
    lines = ["| " + " | ".join(heads) + " |",
             "|" + "|".join(["---"] * len(heads)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def img(rel: str, cap: str) -> str:
    """图存在才插入（避免断链），编号自动递增。"""
    if not (_CTX["fig"] / rel).exists():
        return ""
    _FIG[0] += 1
    cap = f"图 {_FIG[0]}  {cap}"
    return f"![{cap}](figures/{rel})\n\n*{cap}*\n"


def csv(name: str) -> pd.DataFrame | None:
    p = _CTX["metric"] / name
    return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


def protocol_drops(metrics, group) -> dict[str, dict]:
    """同一模型在两种口径下的 $R^2$，外加分组口径的**最优值**。

    返回 ``{目标短名: {model, random, group, group_best, group_best_model}}``。
    前三个是"同一个模型、只换测试集"的干净比较；后两个是"两套口径各自最优"，
    用来把**协议效应**与**模型族外推能力**分开（例如 $\\Delta_f H$ 上 NN 掉 0.25
    而 GBR 只掉 0.03 —— 那是算法差异，不是协议差异）。

    数字必须现算：本工程曾把落差写死在正文里（"生成量掉 0.9–1.5"），
    修掉分组划分的 bug 之后那句话立刻变成错的，而且没人会注意到。
    """
    from .config import TARGETS, TARGET_ORDER

    out: dict[str, dict] = {}
    if metrics is None or group is None:
        return out
    for t in TARGET_ORDER:
        a = metrics[metrics["target"] == t]
        b = group[group["target"] == t]
        if a.empty or b.empty:
            continue
        i = a["r2"].idxmax()
        model = a.loc[i, "model"]
        gb = b[b["model"] == model]
        if gb.empty:
            continue
        j = b["r2"].idxmax()
        out[TARGETS[t]["short"]] = dict(
            model=model, random=float(a.loc[i, "r2"]),
            group=float(gb["r2"].iloc[0]),
            group_best=float(b.loc[j, "r2"]),
            group_best_model=str(b.loc[j, "model"]))
    return out


def drop_phrase(d: dict[str, dict]) -> str:
    """把落差表压成一句可嵌进正文的话。"""
    if not d:
        return "多个目标大幅下降"
    seg = []
    if "Cp" in d:
        seg.append(f"$C_p$ 掉 {d['Cp']['random'] - d['Cp']['group']:.2f}")
    gen = [d[k] for k in ("fH", "fG") if k in d]
    if gen:
        lo = min(v["random"] - v["group"] for v in gen)
        hi = max(v["random"] - v["group"] for v in gen)
        neg = [k for k in ("fH", "fG") if k in d and d[k]["group"] < 0]
        tail = (f"（其中 {'、'.join(neg)} 在分组口径下已为负，"
                "比「全猜训练集均值」还差）" if neg else "")
        # 两位小数：生成量的落差常在 0.3 附近，一位小数会把 0.296/0.313 印成
        # 「0.3–0.3」，看着像笔误
        seg.append(f"生成量掉 {lo:.2f}" + (f"–{hi:.2f}" if hi - lo >= 0.005 else "")
                   + tail)
    return "、".join(seg) if seg else "多个目标大幅下降"


def write(text: str) -> Path:
    p = _CTX["report"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


__all__ = ["use", "ctx", "reset_fig_no", "f", "table", "img", "csv", "write",
           "protocol_drops", "drop_phrase"]
