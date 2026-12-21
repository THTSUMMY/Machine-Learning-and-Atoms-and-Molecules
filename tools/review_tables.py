"""Source rows for the controlled manuscript tables and their numeric audit."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs_split3"
OUT = ROOT / "controlled_review"
TARGETS = ["Cp","S","-[G-H(Tr)]/T","H-H(Tr)","fH","fG","logKf"]
LABELS = [r"$C_p$",r"$S^\circ$",r"$\Phi$",r"$\Delta H$",r"$\Delta_f H$",r"$\Delta_f G$",r"$\lg K_f$"]
FAMILIES = ["RF","HGB","XGB","NN"]
PROTOCOLS = {"molecule3":"分子","temperature3_strict3000":"严格","temperature3_refit5000":"重拟合"}


def line(*cells):
    return " & ".join(cells) + r" \\"


def delta(x):
    return f"{x['diff']:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}]"


def rows():
    budget = pd.read_csv(OUT/"budget_summary.csv").set_index(["target","model"])
    rep = pd.read_csv(OUT/"replacement_summary.csv").set_index(["protocol","base","target"]).sort_index()
    modes = pd.read_csv(ROOT/"ablation_injection_multibase"/"injection_multibase_summary.csv").set_index(
        ["protocol","base","target","mode"]).sort_index()
    ext = pd.read_csv(OUT/"external_summary.csv").set_index(["group","target","method"]).sort_index()
    compact, full, injection, replacement, external, groups = [],[],[],[],[],[]
    for t,label in zip(TARGETS,LABELS):
        fam = budget.loc[t].loc[FAMILIES]
        cols = ["row","group","strict","refit"]
        compact.append(line(label,*(f"{v:.3f}" for v in fam[cols].median()),
                            *(f"{v:.2f}" for v in fam.ratio)))
        for m,x in fam.iterrows():
            full.append(line(label,m,*(f"{v:.3f}" for v in x[cols]),
                             f"{x.ratio:.2f} [{x.lo:.2f}, {x.hi:.2f}]"))
        e = ext.loc[("all",t)]
        curve = t in TARGETS[:4]
        ref = e.loc["parity_ML" if curve else "direct"]
        external.append(line(label,{"random_forest":"RF","gradient_boosting":"HGB","xgboost":"XGB"}[ref.locked_family],
                             *(f"{e.at[m,'rmse']:.3f}" if m in e.index else "---"
                               for m in ["Ridge","direct","parity","parity_Ridge","parity_ML"]),delta(ref)))
    for p,name in PROTOCOLS.items():
        for m in ["rf","nn"]:
            for t,label in zip(TARGETS[:4],LABELS):
                x = rep.loc[p,m,t]
                replacement.append(line(name+" "+m.upper(),label,*(f"{x[c]:.3f}" for c in ["BB","BF","FB","FF"]),
                                        f"{x.FF_minus_BB:+.3f}",str(int(x.FF_worse_seeds))))
                if name=="重拟合" or (name=="严格" and m=="nn"):
                    continue
                vals = modes.loc[(p,m,t)]
                injection.append(line(name+" "+m.upper(),label,*(f"{vals.at[k,'rmse_mean']:.3f}"
                                     for k in ["direct","residual","lnq_head","lnq_head_tuned","both"])))
    for key,name in [("all","全库"),("G3B3","含 G3B3 标记"),("other_source","无标记"),("seen","已见元素"),
                     ("Ge","含 Ge"),("seen_other","已见且无标记"),("exp_geometry","实验几何"),("other_geometry","其他几何"),
                     ("post_lt0.25",r"事后 $<0.25$"),("post_ge0.25",r"事后 $\geq 0.25$")]:
        a = [ext.loc[key,t,"parity_ML"] for t in TARGETS[:4]]
        groups.append(line(name,str(int(a[0].n_mol)),*(delta(x) for x in a)))
    return {"tab:fourway":compact,"tab:injection":injection,"tab:burcat_rq3":external,
            "tab:s_burcat_strat":groups,"tab:s_budget":full,"tab:s_replace":replacement}


def compare(blocks, main):
    errors = []
    for key,expected in rows().items():
        if key.startswith("tab:s_")==main:
            continue
        body = blocks.get(key,"").partition(r"\midrule")[2].partition(r"\bottomrule")[0]
        actual = [" ".join(s.split()) for s in body.splitlines() if "&" in s]
        if actual!=expected:
            errors.append(dict(location=key,token="CSV",context="controlled table rows differ from source"))
    return errors
