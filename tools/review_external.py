"""Burcat audit. No external labels enter a fitted estimator or the primary strata."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from triatomic_thermo import config as C, baselines as L, feature_builder as F, statistical_thermo as ST, trainer
from revision_n2_n3_external import _load_nested_modal_and_prespec

OUT = C.OUT_SPLIT3 / "controlled_review"
D = ROOT / "data/processed"
CURVES = list(C.RESIDUAL_BASELINE)


def strata(b, prov):
    tbl = prov.set_index("molecule").copy()
    assert tbl.index.is_unique
    assert set(tbl.index)==set(b.molecule)
    out = pd.DataFrame({"all":True},index=tbl.index)
    out["G3B3"] = tbl.burcat_ref.str.contains("G3B3",case=False,na=False)
    out["other_source"] = ~out.G3B3
    out["seen"] = tbl.in_janaf_elements.astype(bool)
    out["Ge"] = ~out.seen
    out["seen_other"] = out.seen & out.other_source
    out["exp_geometry"] = tbl.geometry_source.eq("NIST CCCBDB (experimental)")
    out["other_geometry"] = ~out.exp_geometry
    # Outcome-defined strata are explicitly diagnostic and never used for training.
    err = np.sqrt(((b.Cp-b.cp_harmonic)**2).groupby(b.molecule).mean())
    for threshold in (0.1,0.25,0.5,1.0):
        out[f"post_lt{threshold}"] = err<threshold
        out[f"post_ge{threshold}"] = err>=threshold
    return out


def elemental(j,b):
    # Fit anchors at the nearest available temperature to 298.15 K in JANAF.
    # No fitted coefficient is available for Ge. Only score seen elements.
    z = L.element_matrix(j)
    zb = L.element_matrix(b)
    known = zb.loc[:,~zb.columns.isin(z.columns)].sum(axis=1).eq(0)
    zt = zb.reindex(columns=z.columns,fill_value=0).to_numpy()
    anchor = (j["T/K"]-C.T_REF).abs().groupby(j.molecule).idxmin().to_numpy()
    a = np.linalg.lstsq(z.iloc[anchor],j.loc[anchor,["fH","fG"]],rcond=None)[0]
    inc = L._fit_element_increments(j,j.index.to_numpy(),z)
    grid = np.array(sorted(inc))
    t = b["T/K"].to_numpy()
    assert t.min()>=grid.min() and t.max()<=grid.max()
    interp = np.column_stack([np.interp(t,grid,col) for col in np.array([inc[x] for x in grid]).T])
    h = zt@a[:,0]+b.H_rrho.to_numpy()-(zt*interp).sum(1)
    g = np.full(len(b),np.nan)
    for _,sub in b.groupby("molecule"):
        ix = sub.sort_values("T/K").index
        g[ix] = L._gibbs_from_h(t[ix],h[ix],zt[ix[0]]@a[:,1])
    h[~known] = np.nan
    g[~known] = np.nan
    return {"fH":h,"fG":g,"logKf":-1000*g/(C.R_GAS*t*np.log(10))}


def predict(j,b,prov):
    params,fams = _load_nested_modal_and_prespec()
    _,cols = F.build_matrix(j)
    cols = [c for c in cols if c not in ("D0/eV","De/eV")]
    assert len(cols)==21
    fill = j[cols].median()
    X,Y = [frame[cols].astype(float).fillna(fill) for frame in (j,b)]
    g1 = j.molecule.map(pd.read_csv(D/"janaf159_g0_provenance.csv").set_index("molecule").g0_true)
    g2 = b.molecule.map(prov.set_index("molecule").g0_burcat)
    assert min(g1.min(),g2.min())>=1 and not (g1.isna().any() or g2.isna().any())
    anchors = elemental(j,b)
    predictions = {}
    for t in C.TARGET_ORDER:
        mod = fams[t]
        p = params[t,mod].copy()
        if mod in ("random_forest","xgboost"):
            p["n_jobs"] = 1
        if mod=="xgboost":
            p["device"]="cpu"
        y = j[t].to_numpy()
        def fit(y_train, ridge=False):
            if ridge:
                return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(X,y_train).predict(Y)
            return trainer._fit_predict(mod,X,y_train,Y,42,params=p)[1]
        result = dict(Ridge=fit(y,True),direct=fit(y))
        if t in CURVES:
            col = C.RESIDUAL_BASELINE[t]
            for typ in ("unit","parity","recorded"):
                vals = []
                for df,g in ((j,g1),(b,g2)):
                    base = df[col].to_numpy().copy()
                    if t in ("S","-[G-H(Tr)]/T") and typ!="unit":
                        base += C.R_GAS*np.log(df.g0_parity if typ=="parity" else g).to_numpy()
                    vals.append(base)
                tr,te = vals
                result[typ] = te
                if typ!="unit" and t in ("Cp","H-H(Tr)"):
                    result[typ+"_ML"] = result["unit_ML"]
                    continue
                result[typ+"_ML"] = te+fit(y-tr)
                if typ=="parity":
                    result["parity_Ridge"] = te+fit(y-tr,True)
            if "parity_Ridge" not in result:
                result["parity_Ridge"] = te+fit(y-tr,True)
        else:
            result["element"] = anchors[t]
        predictions[t] = result
    return predictions,fams


def run():
    OUT.mkdir(exist_ok=True)
    j,b = [ST.build_physics_features(pd.read_csv(p)) for p in (C.CLEAN_CSV,D/"burcat_external.csv")]
    prov = pd.read_csv(D/"burcat_external_provenance.csv")
    with threadpool_limits(1):
        pred,fams = predict(j,b,prov)
    groups = strata(b,prov)
    groups.to_csv(OUT/"external_groups.csv")
    rows,parts = [],[]
    for t,methods in pred.items():
        err = pd.DataFrame({name:(b[t].to_numpy()-p)**2 for name,p in methods.items()})
        assert np.isfinite(err.drop(columns="element",errors="ignore")).all().all()
        sums = err.groupby(b.molecule).sum(min_count=1)
        sums["n"] = b.groupby("molecule").size()
        parts.append(sums.assign(target=t))
        for group,mask in groups.items():
            sub = sums.loc[groups.index[mask]]
            n = len(sub)
            rng = np.random.default_rng(20261221)
            draw = rng.integers(n,size=(2000,n))
            counts = sub.n.to_numpy()
            def score(k):
                e = sub[k].to_numpy()
                return np.sqrt(e.sum()/counts.sum()),np.sqrt(e[draw].sum(1)/counts[draw].sum(1))
            for name in methods:
                if sub[name].isna().any():
                    continue
                ref = ("recorded" if name=="recorded_ML" else
                       "unit" if name=="unit_ML" else "parity") if t in CURVES else "Ridge"
                r,boot = score(name)
                r0,boot0 = score(ref)
                lo,hi = np.percentile(boot,[2.5,97.5])
                dl,dh = np.percentile(boot-boot0,[2.5,97.5])
                rows.append(dict(target=t,group=group,method=name,locked_family=fams[t],
                    n_mol=n,n_rows=counts.sum(),rmse=r,lo=lo,hi=hi,ref=ref,diff=r-r0,
                    diff_lo=dl,diff_hi=dh,macro_rmse=np.sqrt(sub[name]/counts).mean()))
    pd.concat(parts).to_csv(OUT/"external_sse.csv")
    pd.DataFrame(rows).to_csv(OUT/"external_summary.csv",index=False)
    print(groups.sum())


def audit_xgb():
    """Reproduce formation scores with the same data, seed and nested parameters.

    This optional check requires CUDA. Never replace the primary predictions.
    """
    import json
    import xgboost

    j, b = [ST.build_physics_features(pd.read_csv(p))
            for p in (C.CLEAN_CSV, D / "burcat_external.csv")]
    params, families = _load_nested_modal_and_prespec()
    _, full = F.build_matrix(j)
    reduced = [c for c in full if c not in ("D0/eV", "De/eV")]
    assert len(full) == 23 and len(reduced) == 21
    primary = pd.read_csv(OUT / "external_summary.csv")
    primary = primary.query("group == 'all' and method == 'direct'").set_index("target")
    old = pd.read_csv(C.OUT_SPLIT3 / "external_validation" / "burcat40_formation_no_d0de.csv")
    old = old.query("eval_dataset == 'burcat_all_40' and model == 'xgboost' "
                    "and hparam_regime == 'nested_25fold_mode'").set_index(["target", "n_features"])
    rows = []
    for t in ("fH", "fG", "logKf"):
        assert families[t] == primary.at[t, "locked_family"] == "xgboost"
        for cols, device, jobs in [(reduced, "cpu", 1), (reduced, "cpu", -1),
                                   (reduced, "cuda", 1), (reduced, "cuda", -1),
                                   (full, "cuda", -1)]:
            fill = j[cols].median()
            X, Y = [frame[cols].astype(float).fillna(fill) for frame in (j, b)]
            p = dict(params[t, "xgboost"], device=device, n_jobs=jobs)
            est, pred = trainer._fit_predict("xgboost", X, j[t].to_numpy(float), Y, 42, params=p)
            booster = est.get_booster()
            config = json.loads(booster.save_config())["learner"]["generic_param"]
            actual = config["device"]
            if actual.split(":")[0] != device:
                raise RuntimeError(f"Requested {device}, got {actual}. No audit results written.")
            # Compare the same trained trees on the CPU, isolating inference effects.
            booster.set_param({"device": "cpu", "nthread": 1})
            replay = booster.inplace_predict(Y)
            rmse = np.sqrt(np.mean((pred - b[t].to_numpy(float)) ** 2))
            ref = (old.at[(t, len(cols)), "rmse"] if device == "cuda" else
                   primary.at[t, "rmse"] if jobs == 1 else np.nan)
            rows.append(dict(target=t, n_features=len(cols), device=actual, n_jobs=jobs,
                             nthread=config["nthread"], seed=42, xgboost=xgboost.__version__,
                             n_train=len(X), n_test=len(Y), rmse=rmse, reference_rmse=ref,
                             max_abs_cpu_replay_diff=np.max(np.abs(pred - replay)),
                             params=json.dumps(params[t, "xgboost"], sort_keys=True)))
    audit = pd.DataFrame(rows)
    print(audit.drop(columns="params").to_string(index=False))
    audit.to_csv(OUT / "xgb_backend_audit.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-xgb", action="store_true",
                        help="Compare CPU and CUDA using locked parameters without changing Table 5")
    if parser.parse_args().audit_xgb:
        audit_xgb()
    else:
        run()
