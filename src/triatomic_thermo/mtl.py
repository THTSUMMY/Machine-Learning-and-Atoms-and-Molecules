"""物理约束多任务原型（PyTorch，小数据）。

一个共享 trunk + 7 个输出头，数据项 + 物理一致性项：

    S   = -Phi + 1000*dH/T
    logKf = -1000*fG/(R*T*ln10)
    Cp  = 1000*d(dH)/dT
    d(fG/T)/dT = -fH/T^2

本模块只做 **molecule3** 原型：单任务 vs 多任务、无物理项 vs 有物理项。
为了不碰测试集，早停只看验证集的数据损失；测试集只在最后评估一次。
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

R_GAS = 8.314462618
LN10 = np.log(10.0)
TARGETS = ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf")
SHORT = {"Cp": "Cp", "S": "S", "-[G-H(Tr)]/T": "Phi",
         "H-H(Tr)": "dH", "fH": "fH", "fG": "fG", "logKf": "logKf"}
OUT = None  # lazy: config import in build()


def _torch():
    import torch
    return torch


class ThermoNet:
    """延迟到 torch 可用时再定义 nn.Module，避免无 torch 环境 import 失败。"""

    @staticmethod
    def make(n_in: int, n_out: int, hidden: int = 128, depth: int = 2):
        torch = _torch()
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                last = n_in
                for _ in range(depth):
                    layers += [nn.Linear(last, hidden), nn.SiLU(),
                               nn.Dropout(0.10)]
                    last = hidden
                self.trunk = nn.Sequential(*layers)
                self.heads = nn.ModuleList(
                    [nn.Linear(hidden, 1) for _ in range(n_out)])

            def forward(self, x):
                z = self.trunk(x)
                return torch.cat([h(z) for h in self.heads], dim=1)

        return Net()


def _prep(df: pd.DataFrame, tr=None):
    from . import feature_builder
    # D_e/D_0 仍有少数缺失；只在训练折内用中位数填，测试行不参与统计量。
    if tr is None:
        X, cols = feature_builder.build_matrix(df)
    else:
        fill = feature_builder.train_fill(df, tr)
        X, cols = feature_builder.build_matrix(df, fill=fill)
    X = X.to_numpy(float)
    y = df[list(TARGETS)].to_numpy(float)
    return X, y, cols


def _fit_one(Xtr, ytr, Xva, yva, n_out, seed: int,
             physics: bool, lam: float, t_idx: int,
             x_mu, x_sd, y_mu, y_sd, max_epochs: int = 400,
             patience: int = 60):
    torch = _torch()
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)

    xt = torch.tensor((Xtr - x_mu) / x_sd, dtype=torch.float32)
    xv = torch.tensor((Xva - x_mu) / x_sd, dtype=torch.float32)
    yt = torch.tensor((ytr - y_mu) / y_sd, dtype=torch.float32)
    yv = torch.tensor((yva - y_mu) / y_sd, dtype=torch.float32)
    mt = torch.tensor(np.isfinite(ytr), dtype=torch.float32)
    mv = torch.tensor(np.isfinite(yva), dtype=torch.float32)
    yt = torch.nan_to_num(yt, nan=0.0)
    yv = torch.nan_to_num(yv, nan=0.0)

    model = ThermoNet.make(Xtr.shape[1], n_out, hidden=128, depth=2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0

    # 物理残差的尺度（只用训练集的标签/温度，不用模型预测，也不用测试集）。
    # 单任务头只有 1 列标签，此时没有跨目标的物理恒等式，phys 分支也不会打开。
    t_np = Xtr[:, t_idx]
    t_np = np.maximum(t_np, 1.0)
    if n_out >= 7 and ytr.shape[1] >= 7:
        # 列名 -[G-H(Tr)]/T 自带负号，数值就是 Φ = -(G-H)/T；
        # 因此 S = Φ + 1000·(H-H(Tr))/T，不能再加一个负号。
        r1_data = ytr[:, 1] - (ytr[:, 2] + 1000.0 * ytr[:, 3] / t_np)
        r2_data = ytr[:, 6] - (-1000.0 * ytr[:, 5] / (R_GAS * t_np * LN10))
        # 恒等式在数据上几乎精确，若按“恒等式残差”定标，训练初期模型
        # 的偏差会被放大成巨大的惩罚。用目标本身的标准差兜底，至少留 5%。
        s1 = max(float(np.nanstd(r1_data)), 0.05 * float(np.nanstd(ytr[:, 1])), 1e-3)
        s2 = max(float(np.nanstd(r2_data)), 0.05 * float(np.nanstd(ytr[:, 6])), 1e-3)
        s3 = float(np.nanstd(ytr[:, 0])) + 1e-6
        s4 = float(np.nanstd(ytr[:, 4] / t_np ** 2)) + 1e-6
    else:
        s1 = s2 = s3 = s4 = 1.0

    for epoch in range(max_epochs):
        model.train()
        x = xt.clone().requires_grad_(True)
        out = model(x)
        data = (((out - yt) ** 2) * mt).sum() / mt.sum().clamp_min(1.0)
        loss = data
        if physics and lam > 0:
            yh = out * torch.tensor(y_sd, dtype=torch.float32) + \
                torch.tensor(y_mu, dtype=torch.float32)
            t = x[:, t_idx] * float(x_sd[t_idx]) + float(x_mu[t_idx])
            t = t.clamp_min(1.0)
            cP, S, Phi, dH, fH, fG, logKf = [yh[:, i] for i in range(7)]
            r1 = S - (Phi + 1000.0 * dH / t)
            r2 = logKf - (-1000.0 * fG / (R_GAS * t * LN10))
            g1 = torch.autograd.grad(dH.sum(), x, create_graph=True)[0]
            ddH = g1[:, t_idx] / float(x_sd[t_idx])
            r3 = cP - 1000.0 * ddH
            g2 = torch.autograd.grad((fG / t).sum(), x, create_graph=True)[0]
            dgt = g2[:, t_idx] / float(x_sd[t_idx])
            r4 = dgt + fH / (t ** 2)
            phys = ((r1 / s1) ** 2).mean() + ((r2 / s2) ** 2).mean() + \
                   ((r3 / float(s3)) ** 2).mean() + \
                   ((r4 / float(s4)) ** 2).mean()
            loss = data + float(lam) * phys
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            pv = model(xv)
            vloss = (((pv - yv) ** 2) * mv).sum() / mv.sum().clamp_min(1.0)
        if float(vloss) < best - 1e-6:
            best, bad = float(vloss), 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, epoch + 1


def _predict(model, X, x_mu, x_sd, y_mu, y_sd):
    torch = _torch()
    model.eval()
    with torch.no_grad():
        x = torch.tensor((X - x_mu) / x_sd, dtype=torch.float32)
        out = model(x).numpy()
    return out * y_sd + y_mu


def _metrics(y, p):
    from . import evaluator
    return evaluator.regression_metrics(
        np.asarray(y, float), np.asarray(p, float), crosses_zero=True)


def run_protocol(protocol: str = "molecule3", seeds=(42, 43, 44),
                 physics_lams=(0.0, 0.001), verbose: bool = True) -> dict:
    from . import config as C
    global OUT
    OUT = C.OUT_SPLIT3 / "mtl"
    out = OUT / protocol
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    from . import data_splitter
    if protocol != "molecule3":
        raise ValueError("原型只实现 molecule3；temperature3 的 5 个 seed 切分相同")
    tr, va, te = data_splitter.molecule_holdout_three_way(
        df["molecule"], seed=42)
    X, y, cols = _prep(df, tr)
    t_idx = cols.index("T/K")

    x_mu, x_sd = X[tr].mean(0), X[tr].std(0)
    x_sd[x_sd == 0] = 1.0
    y_mu = np.nanmean(y[tr], axis=0)
    y_sd = np.nanstd(y[tr], axis=0)
    y_sd[y_sd == 0] = 1.0

    rows = []
    for seed in seeds:
        # 单任务：每个目标一个同宽 MLP，无物理项
        for j, tgt in enumerate(TARGETS):
            t0 = time.time()
            m, v, ep = _fit_one(X[tr], y[tr, j:j + 1], X[va], y[va, j:j + 1],
                                1, seed, physics=False, lam=0.0, t_idx=t_idx,
                                x_mu=x_mu, x_sd=x_sd, y_mu=y_mu[j:j + 1],
                                y_sd=y_sd[j:j + 1])
            p = _predict(m, X[te], x_mu, x_sd, y_mu[j:j + 1], y_sd[j:j + 1])[:, 0]
            mm = _metrics(y[te, j], p)
            rows.append({"protocol": protocol, "model": "single_task",
                         "seed": seed, "target": tgt, "lam": 0.0,
                         "r2": mm["r2"], "rmse": mm["rmse"],
                         "mae": mm["mae"], "val_loss": v, "epochs": ep,
                         "elapsed_s": time.time() - t0})
        # 多任务：λ=0 与 λ>0
        for lam in physics_lams:
            name = "multi_task" if lam == 0 else "multi_task_phys"
            t0 = time.time()
            m, v, ep = _fit_one(X[tr], y[tr], X[va], y[va], 7, seed,
                                physics=(lam > 0), lam=lam, t_idx=t_idx,
                                x_mu=x_mu, x_sd=x_sd, y_mu=y_mu, y_sd=y_sd)
            p = _predict(m, X[te], x_mu, x_sd, y_mu, y_sd)
            for j, tgt in enumerate(TARGETS):
                mm = _metrics(y[te, j], p[:, j])
                rows.append({"protocol": protocol, "model": name,
                             "seed": seed, "target": tgt, "lam": lam,
                             "r2": mm["r2"], "rmse": mm["rmse"],
                             "mae": mm["mae"], "val_loss": v, "epochs": ep,
                             "elapsed_s": time.time() - t0})
            if verbose:
                print(f"  seed={seed} {name} λ={lam}: {ep} epochs", flush=True)

    met = pd.DataFrame(rows)
    met.to_csv(out / "metrics" / "mtl_metrics.csv", index=False,
               encoding="utf-8-sig")
    agg = met.groupby(["model", "target"], as_index=False).agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
    )
    agg.to_csv(out / "metrics" / "mtl_summary.csv", index=False,
               encoding="utf-8-sig")
    _report(out, met, agg)
    return {"protocol": protocol, "dir": str(out), "n_rows": len(met)}


def _report(out, met: pd.DataFrame, agg: pd.DataFrame) -> None:
    piv = agg.pivot_table(index="target", columns="model", values="r2_mean")
    piv = piv.reindex([t for t in TARGETS if t in piv.index])
    lines = ["# 物理约束多任务原型（molecule3）", "",
             "- 单任务：每个目标一个独立 MLP，无物理项。",
             "- 多任务：共享 trunk + 7 头，λ=0 无物理项。",
             "- 多任务+物理：同一网络，数据项 + S/Phi/dH、logKf/fG、Cp/dH、",
             "  Gibbs–Helmholtz 四个一致性项；早停只看验证集数据损失。",
             "- 物理项权重取 λ=0.001；λ=0.1 会压倒数据项（原型调试中已确认），",
             "  因此只保留小权重版本，并如实报告精度—一致性权衡。",
             "- 测试集只在最后评估一次；但模型选择/早停用了验证集，",
             "  所以这是原型对比，不是最终论文主表。", "",
             "## 测试集 R²（3 seed 均值）", ""]
    cols = [c for c in ["single_task", "multi_task", "multi_task_phys"]
            if c in piv.columns]
    lines.append("| target | " + " | ".join(cols) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
    for tgt, row in piv[cols].iterrows():
        lines.append("| " + str(tgt) + " | " +
                     " | ".join(f"{row[c]:.3f}" for c in cols) + " |")
    lines += ["", "## 读法", "",
              "- 物理项的价值应看 `multi_task_phys - multi_task`，而不是只看绝对值。",
              "- 单任务与多任务的参数量不同；这里比较的是“工程上哪种更划算”。",
              "- 物理项用自动微分算 d(dH)/dT 与 d(fG/T)/dT；高低温端导数更噪。",
              "- 若物理项没有稳定提升，不应为了“物理”而牺牲数据拟合。", ""]
    (out / "report_mtl.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    print(run_protocol())
