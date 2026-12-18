# -*- coding: utf-8 -*-
"""文档-数据自洽审计：把 README / docs / paper_causal_evidence / VALIDATION 里
的关键数字，对着 `outputs_split3/causal/` 的落盘产物重算一遍。

用法：python tools/causal_audit_deliverables.py
输出：JSON（stdout）+ 不一致项（stderr，退出码 1）。

只读；不写任何文件。任何一条对不上就返回非零，便于 CI / 审稿前自查。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "outputs_split3" / "causal"
GEN_TARGETS = ("fH", "fG", "logKf")

fails: list[str] = []


def check(name: str, got, want, tol: float = 0.0) -> None:
    """数值/集合比对，不一致就记一条。"""
    ok = (abs(float(got) - float(want)) <= tol) if isinstance(want, (int, float)) else (got == want)
    if not ok:
        fails.append(f"{name}: got={got!r} want={want!r}")


def main() -> int:
    out: dict = {}
    al = pd.read_csv(C / "invariance_summary_all.csv", encoding="utf-8-sig")
    check("invariance rows", len(al), 322)
    out["rows"] = int(len(al))

    roles = {p: g.role.value_counts().to_dict() for p, g in al.groupby("protocol")}
    out["roles"] = roles
    check("mol3 invariant", roles["molecule3"].get("invariant_driver", 0), 5)
    check("mol3 unstable", roles["molecule3"].get("unstable_proxy", 0), 102)
    check("mol3 weak", roles["molecule3"].get("weak", 0), 54)
    check("temp3 invariant", roles["temperature3"].get("invariant_driver", 0), 34)
    check("temp3 unstable", roles["temperature3"].get("unstable_proxy", 0), 87)
    check("temp3 weak", roles["temperature3"].get("weak", 0), 40)
    check("stable_proxy_non_causal total", int(al.role.eq("stable_proxy_non_causal").sum()), 0)

    dh = al[al.target.eq("H-H(Tr)") & al.feature.eq("T/K")].set_index("protocol")
    check("dH T/K mol3 db", dh.loc["molecule3", "delta_beta"], 0.004165, 5e-6)
    check("dH T/K mol3 ci_hi", dh.loc["molecule3", "ci_hi"], 0.025447, 5e-6)
    check("dH T/K temp3 db", dh.loc["temperature3", "delta_beta"], 0.084048, 5e-6)
    check("dH T/K temp3 ci_hi", dh.loc["temperature3", "ci_hi"], 0.094185, 5e-6)
    for p in ("molecule3", "temperature3"):
        check(f"dH T/K {p} role", dh.loc[p, "role"], "invariant_driver")
    out["dH_TK"] = dh[["beta_train", "beta_test", "delta_beta", "ci_lo", "ci_hi",
                       "r2_train", "r2_test", "n_train", "n_test"]].round(6).to_dict("index")

    dx = al[al.feature.eq("EleX") & al.target.isin(GEN_TARGETS)]
    out["dchi"] = dx[["protocol", "target", "delta_beta", "ci_lo", "ci_hi",
                      "pcorr_train", "pcorr_test", "pcorr_ratio", "role"]].round(4).to_dict("records")
    check("dchi rows", len(dx), 6)
    check("dchi all unstable_proxy", bool(dx.role.eq("unstable_proxy").all()), True)
    check("dchi ci_hi<0.25 count", int((dx.ci_hi < 0.25).sum()), 0)
    check("dchi point<0.25 count", int((dx.delta_beta < 0.25).sum()), 4)
    check("dchi pcorr ratio min", float(dx.pcorr_ratio.min()), 0.5769, 5e-5)
    check("dchi pcorr ratio max", float(dx.pcorr_ratio.max()), 0.9435, 5e-5)
    check("dchi flip count", int(dx.pcorr_flip.sum()), 0)
    check("dchi halved count", int(dx.pcorr_halved.sum()), 0)

    both = (al.pivot_table(index=["target", "feature"], columns="protocol",
                           values="role", aggfunc="first") == "invariant_driver").all(axis=1)
    names = sorted(f"{t}~{f}" for t, f in both[both].index)
    out["invariant_both"] = names
    check("invariant in both protocols", len(names), 3)

    pt = (al.delta_beta < 0.25) & (al.ci_hi >= 0.25)
    out["point_ok_ci_fail"] = {"all": int(pt.sum()),
                               **pt.groupby(al.protocol).sum().astype(int).to_dict()}
    check("point-ok/CI-fail all", int(pt.sum()), 89)
    check("point-ok/CI-fail mol3", int(pt[al.protocol.eq("molecule3")].sum()), 71)

    for p in ("molecule3", "temperature3"):
        vs = pd.read_csv(C / p / "counterfactual_vs_shap.csv", encoding="utf-8-sig")
        gr = pd.read_csv(C / p / "counterfactual_grid.csv", encoding="utf-8-sig")
        ch = pd.read_csv(C / p / "counterfactual_channel_by_feature.csv", encoding="utf-8-sig")
        allc = ch[ch.scope.eq("ALL")].set_index("feature")
        add = float((gr.delta_b + gr.delta_g - gr.cf_effect).abs().max())
        sh = vs[vs.shap_value_Ves.notna()]
        d = {
            "rows": int(len(vs)),
            "grid": int(len(gr)),
            "nan": int(gr.isna().sum().sum()),
            "inf": int(np.isinf(gr.select_dtypes("number").to_numpy()).sum()),
            "additivity_max": add,
            "share_ves": round(float(allc.loc["Ves/cm^-1", "share_phys"]), 4),
            "share_by_mol": {m: round(float(x.set_index("feature").loc["Ves/cm^-1", "share_phys"]), 2)
                             for m, x in ch[ch.scope.ne("ALL")].groupby("scope")},
            "db_zero_feats": int((allc["mean_abs_db"].abs() <= 0).sum()),
            "dead": sorted(allc.index[allc["channel_dead"]]),
            "shap_rows": int(len(sh)),
            "rank_same": int((sh.rank_cf == sh.rank_shap_valid).sum()),
            "rank_absdiff_mean": round(float((sh.rank_cf - sh.rank_shap_valid).abs().mean()), 2),
        }
        out[p] = d
        check(f"{p} vs_shap rows", d["rows"], 384)
        check(f"{p} grid rows", d["grid"], 9216)
        check(f"{p} no NaN", d["nan"] + d["inf"], 0)
        check(f"{p} additivity", 1 if add < 1e-6 else 0, 1)
        check(f"{p} db-zero features", d["db_zero_feats"], 19)
        check(f"{p} rank same rows", d["rank_same"], 12 if p == "molecule3" else 1)
    check("share_ves mol3", out["molecule3"]["share_ves"], 0.8259, 1e-4)
    check("share_ves temp3", out["temperature3"]["share_ves"], 0.7980, 1e-4)
    check("rank diff mol3", out["molecule3"]["rank_absdiff_mean"], 0.84, 0.01)
    check("rank diff temp3", out["temperature3"]["rank_absdiff_mean"], 1.31, 0.01)

    nf = pd.read_csv(C / "noise_floor.csv", encoding="utf-8-sig")
    out["noise_floor"] = nf.round(4).to_dict("records")
    key = {(r.protocol, r.target, r.feature): r for r in nf.itertuples()}
    check("floor mol3 fH q90", key[("molecule3", "fH", "EleX")].noise_q90, 0.4057, 1e-4)
    check("floor mol3 fG q90", key[("molecule3", "fG", "EleX")].noise_q90, 0.5673, 1e-4)
    check("floor mol3 logKf q90", key[("molecule3", "logKf", "EleX")].noise_q90, 0.4544, 1e-4)

    figs = {}
    for f in sorted(C.rglob("fig_*")):
        rec = {"kb": round(f.stat().st_size / 1024)}
        if f.suffix == ".pdf":
            rec["pdf_magic"] = f.open("rb").read(4) == b"%PDF"
        else:
            with Image.open(f) as im:
                rec["dpi"] = tuple(round(v) for v in im.info.get("dpi", ()))
        figs[str(f.relative_to(C)).replace("\\", "/")] = rec
    out["figs"] = figs
    # 16 = A/B 的 8 张 ×2 格式；+12 = robustness 的 3 张 ×2 格式 ×2 协议
    check("figure count", len(figs), 28)
    check("all png 300 dpi", sum(1 for r in figs.values() if r.get("dpi") == (300, 300)), 14)
    check("all pdf magic", sum(1 for r in figs.values() if r.get("pdf_magic")), 14)

    # ---- 口径核对：paper §3.2 的"偏置 vs RMSE"必须来自同一预测器 ----
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    sys.path.insert(0, str(ROOT / "src"))
    from triatomic_thermo import causal_invariance as CI

    df, _X, _cols = CI.load_frame()
    itr, _iva, ite = CI.load_split_indices("temperature3", df, logger=lambda *a: None)
    m_tr, m_te = np.zeros(len(df), bool), np.zeros(len(df), bool)
    m_tr[itr], m_te[ite] = True, True
    xt = df["T/K"].to_numpy(float)
    pred = pd.read_csv(ROOT / "outputs_split3" / "predictions" / "predictions_temperature3_test.csv",
                       encoding="utf-8-sig")
    bm = pd.read_csv(ROOT / "outputs_split3" / "metrics" / "best_models_temperature3.csv",
                     encoding="utf-8-sig")
    # target: (β_tr, β_te, α_tr, α_te, 线性偏置, 线性RMSE, 线性R², 选中模型偏置, 选中RMSE, |偏置|/RMSE, 选中R²)
    spec = {
        "H-H(Tr)": (0.0573, 0.0621, -18.23, -31.99, 12.72, 20.73, 0.340, 0.0243, 1.9438, 0.0125, 0.9942),
        "logKf": (-0.0108, -0.0007, None, None, 32.74, 32.99, -175.3, -2.2433, 2.9364, 0.7639, -0.3967),
        "Cp": (0.00554, 0.00047, None, None, -16.25, 16.81, None, -0.2435, 0.6041, 0.4030, 0.9769),
    }
    cal: dict = {}
    for tgt, sp in spec.items():
        btr, bte, atr, ate, lbi, lrm, lr2, sbi, srm, rat, sr2 = sp
        y = df[tgt].to_numpy(float)
        ok = np.isfinite(xt) & np.isfinite(y)
        f = LinearRegression().fit(xt[ok & m_tr, None], y[ok & m_tr])
        gfit = LinearRegression().fit(xt[ok & m_te, None], y[ok & m_te])
        yh = f.predict(xt[ok & m_te, None])
        r = y[ok & m_te] - yh
        row = bm[bm.target.eq(tgt)].iloc[0]
        gp = pred[(pred.target == tgt) & (pred.model == row.model)]
        rg = gp["residual"].to_numpy(float)
        cal[tgt] = dict(
            beta_tr=float(f.coef_[0]), beta_te=float(gfit.coef_[0]),
            alpha_tr=float(f.intercept_), alpha_te=float(gfit.intercept_),
            lin_bias=float(r.mean()), lin_rmse=float(np.sqrt((r ** 2).mean())),
            lin_r2=float(r2_score(y[ok & m_te], yh)),
            sel_model=str(row.model), sel_bias=float(rg.mean()),
            sel_rmse=float(np.sqrt((rg ** 2).mean())),
            ratio=abs(float(rg.mean())) / float(np.sqrt((rg ** 2).mean())),
            sel_r2=float(row.r2), n=int(gp.shape[0]),
        )
        c = cal[tgt]
        check(f"{tgt} beta_tr", c["beta_tr"], btr, 5e-5)
        check(f"{tgt} beta_te", c["beta_te"], bte, 5e-5)
        if atr is not None:
            check(f"{tgt} alpha_tr", c["alpha_tr"], atr, 0.01)
            check(f"{tgt} alpha_te", c["alpha_te"], ate, 0.01)
        check(f"{tgt} lin_bias", c["lin_bias"], lbi, 0.01)
        check(f"{tgt} lin_rmse", c["lin_rmse"], lrm, 0.01)
        if lr2 is not None:
            check(f"{tgt} lin_r2", c["lin_r2"], lr2, 0.01)
        check(f"{tgt} sel_bias", c["sel_bias"], sbi, 0.01)
        check(f"{tgt} sel_rmse", c["sel_rmse"], srm, 0.005)
        check(f"{tgt} bias_over_rmse", c["ratio"], rat, 0.005)
        check(f"{tgt} sel_r2", c["sel_r2"], sr2, 0.001)
    out["caliber_temperature3"] = cal

    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    if fails:
        print("\n[FAIL] 文档与数据不一致：", file=sys.stderr)
        for f in fails:
            print("  - " + f, file=sys.stderr)
        return 1
    print(f"\n[OK] {len(figs)} 图 / {len(al)} 行不变性 / 3 张反事实表的文档数字全部与落盘产物一致",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
