# -*- coding: utf-8 -*-
"""
统一绘图风格。

所有图共用这里的字体、字号、配色与落盘规则，保证 50+ 张图放在一起时
看起来是同一套东西，而不是每张各写一套 rcParams。

落盘规则：``outputs/figures/<目标文件夹>/<图名>.png`` + 同名 ``.pdf``。
PNG 用于插入报告，PDF 是矢量（论文投稿要求）。

同一套绘图函数要同时服务两套产物（随机口径 / 分组口径），所以落盘**根目录**
与**口径文案**放在模块级上下文里，由调用方用 :func:`set_output` 切换：

    with use_output(FIG_DIR_G, "group"):
        fig_parity_grid(...)

绘图函数本身不关心写到哪、标题写什么口径，只调用 ``save()`` 与
``protocol()`` —— 这样两套图保证同版式、同编号，只有数据与标题不同。
"""
from __future__ import annotations

import contextlib
import datetime as _dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)          # 无 GUI 后端，服务器/批处理必需

import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402

from ..config import FIG_DIR, MODEL_COLOR, PROTOCOL_LABEL   # noqa: E402

# ---------------------------------------------------------------- 输出上下文
_FIG_ROOT: Path = FIG_DIR
_PROTOCOL: str = "random"
# PDF 元数据里的固定时间戳（只为可复现；不影响图形内容）
_FIXED_STAMP = _dt.datetime(2024, 1, 1, 0, 0, 0)


def set_output(fig_root=None, protocol: str | None = None) -> None:
    """切换落盘根目录与口径文案（影响后续所有 save / 标题）。"""
    global _FIG_ROOT, _PROTOCOL
    if fig_root is not None:
        _FIG_ROOT = Path(fig_root)
    if protocol is not None:
        if protocol not in PROTOCOL_LABEL:
            raise ValueError(f"未知口径：{protocol}")
        _PROTOCOL = protocol


def current_root() -> Path:
    return _FIG_ROOT


def protocol() -> dict[str, str]:
    """当前口径的文案：short / cn / holdout / note。"""
    return PROTOCOL_LABEL[_PROTOCOL]


def protocol_name() -> str:
    """当前口径标识：``"random"`` 或 ``"group"``。"""
    return _PROTOCOL


@contextlib.contextmanager
def use_output(fig_root, protocol: str | None = None):
    """临时切换，退出时恢复 —— 异常路径也不会把根目录留在错误状态。"""
    global _FIG_ROOT, _PROTOCOL
    old = (_FIG_ROOT, _PROTOCOL)
    set_output(fig_root, protocol)
    try:
        yield
    finally:
        _FIG_ROOT, _PROTOCOL = old

# ---------------------------------------------------------------- 配色
C_MEAS = "#2F3E4E"          # 实测值：深蓝灰
C_PRED = "#C0392B"          # 预测值：砖红
C_AN = "#1F8A70"            # 解析值：墨绿
C_GRID = "#D5DBE1"
C_TEXT = "#22303C"
C_WARN = "#B8860B"
C_FILL = "#9FB6C9"

MODEL_MARKER = {
    "random_forest": "o", "gradient_boosting": "s", "gaussian_process": "^",
    "xgboost": "D", "neural_network": "v",
}


def setup() -> None:
    """全局 rcParams。幂等，可重复调用。"""
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#4A5A68",
        "axes.labelcolor": C_TEXT,
        "text.color": C_TEXT,
        "xtick.color": "#4A5A68",
        "ytick.color": "#4A5A68",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": C_GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#C8D0D8",
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,          # 嵌入 TrueType，避免投稿时字体丢失
        "ps.fonttype": 42,
    })


def clean(ax, grid: str = "y") -> None:
    """去掉上/右框线，加浅网格。"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid in ("x", "y", "both"):
        ax.grid(True, axis=grid, ls="-", lw=0.6, color=C_GRID, alpha=0.85,
                zorder=0)
    ax.set_axisbelow(True)


def metric_box(ax, text: str, loc: str = "upper left", fontsize: float = 7.8):
    """在子图角上放一个半透明指标框。"""
    xy = {"upper left": (0.04, 0.96), "upper right": (0.96, 0.96),
          "lower left": (0.04, 0.06), "lower right": (0.96, 0.06)}[loc]
    ha = "left" if "left" in loc else "right"
    va = "top" if "upper" in loc else "bottom"
    ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fontsize, color=C_TEXT, zorder=6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white",
                      edgecolor="#C8D0D8", alpha=0.92, lw=0.7))


def model_color(name: str) -> str:
    return MODEL_COLOR.get(name, "#7F8C8D")


def save(fig, folder: str, stem: str) -> list:
    """保存到 ``<当前根目录>/<folder>/<stem>.png`` 与 ``.pdf``。

    根目录由 :func:`set_output` 决定（随机口径 → outputs/figures，
    分组口径 → outputs_group/figures），因此同一套绘图函数不会互相覆盖。
    返回两个路径，便于调用方记录清单。

    PDF 的 ``CreationDate/ModDate`` 固定为常量：默认会写入当前时间，导致
    同一份数据两次运行字节不同（PNG 不受影响）。固定时间戳后
    "同 seed 重跑 → 图逐字节一致"才成立，哈希清单门禁也才可复算。
    """
    out_dir = _FIG_ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        kw = dict(dpi=300, bbox_inches="tight", pad_inches=0.04)
        if ext == "pdf":
            kw["metadata"] = {"CreationDate": _FIXED_STAMP,
                              "ModDate": _FIXED_STAMP}
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def panel_label(ax, letter: str, dx: float = -0.10, dy: float = 1.04):
    """左上角 (a)(b)(c) 标号。"""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=9.6, fontweight="bold", va="top", ha="left",
            color=C_TEXT)


def density_scatter(ax, x, y, bins: int = 42, cmap: str = "viridis",
                    s: float = 6.0, vmin: float | None = None):
    """按局部点密度着色的散点图，避免几千个点叠成一坨。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]

    h, xe, ye = np.histogram2d(x, y, bins=bins)
    ix = np.clip(np.digitize(x, xe) - 1, 0, h.shape[0] - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, h.shape[1] - 1)
    dens = h[ix, iy]
    order = np.argsort(dens)
    sc = ax.scatter(x[order], y[order], c=dens[order], cmap=cmap, s=s,
                    alpha=0.82, linewidths=0, vmin=vmin, zorder=3)
    return sc


__all__ = ["setup", "clean", "metric_box", "save", "panel_label",
           "density_scatter", "model_color", "MODEL_MARKER", "C_MEAS",
           "C_PRED", "C_AN", "C_GRID", "C_TEXT", "C_WARN", "C_FILL", "np",
           "set_output", "use_output", "current_root", "protocol",
           "protocol_name"]
