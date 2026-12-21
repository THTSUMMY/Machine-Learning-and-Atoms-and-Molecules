"""Paired row vs grouped outer CV with identical fit counts and fold sizes.
Run from repository root. All configurations are frozen before loading results.
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triatomic_thermo import config as C, trainer, tuning, data_splitter, feature_builder

OUT = C.OUT_SPLIT3 / "controlled_review"
MODELS = dict(RF="random_forest", HGB="gradient_boosting", XGB="xgboost", NN="neural_network")
PARAMS = {m: tuning.candidate_params(n, max_trials=1)[0] for m,n in MODELS.items()}


def make_splits(df, rep):
    seed = 42 + 17*rep
    mol = df.molecule.to_numpy()
    idx = np.arange(len(df))
    perm = np.random.default_rng(9000 + rep).permutation(idx)
    start = 0
    for k, (train, test) in enumerate(data_splitter.group_kfold(mol, 5, True, seed)):
        row_test = np.sort(perm[start:start+len(test)])
        start += len(test)
        yield "row", k, seed+k, np.setdiff1d(idx,row_test), row_test
        yield "group", k, seed+k, train, test
    tr, va, te = data_splitter.temperature_train_val_test(df["T/K"].to_numpy())
    yield "strict", 0, 42+rep, tr, te
    yield "refit", 0, 42+rep, np.sort(np.r_[tr,va]), te


def fit(df, X, model, target, split, rep):
    protocol,k,seed,tr,te = split
    params = PARAMS[model].copy()
    if model in ("RF","XGB"):
        params["n_jobs"] = 1
    if model=="XGB":
        params["device"]="cpu"
    baseline = C.RESIDUAL_BASELINE.get(target)
    a,b = trainer._prepare_fold(df,X,tr,te,baseline)
    y = df[target].to_numpy()
    with threadpool_limits(1):
        _, pred = trainer._fit_predict(MODELS[model],a,y[tr],b,seed,baseline,params)
    assert np.isfinite(pred).all()
    row = dict(protocol=protocol, repeat=rep, fold=k, seed=seed, model=model,
               target=target, n_train=len(tr), n_test=len(te),
               overlap=len(set(df.molecule.iloc[tr]) & set(df.molecule.iloc[te])),
               rmse=np.sqrt(np.mean((y[te]-pred)**2)))
    return row,te,pred


def run(jobs):
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(C.CLEAN_CSV)
    X,_ = feature_builder.build_matrix(df)
    splits = [(r,s) for r in range(5) for s in make_splits(df,r)]
    tasks = [(m,t,s,r) for r,s in splits for t in C.TARGET_ORDER for m in MODELS]
    # Balance the slower tree fits across workers.
    np.random.default_rng(1).shuffle(tasks)
    (OUT/"fixed_parameters.json").write_text(json.dumps(PARAMS,indent=2))
    rows = []
    preds = {}
    start = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        gen = Parallel(n_jobs=jobs,return_as="generator_unordered",batch_size=1)(
            delayed(fit)(df,X,*task) for task in tasks)
        for i, (rec,te,p) in enumerate(gen,1):
            rows.append(rec)
            key = (rec["model"],rec["target"],rec["protocol"],rec["repeat"])
            v = preds.setdefault(key, np.full(len(df),np.nan))
            assert np.isnan(v[te]).all()
            v[te] = p
            if i % 40 == 0:
                print(i,len(tasks),round(time.time()-start,1),flush=True)
    folds = pd.DataFrame(rows).sort_values(["target","model","repeat","protocol","fold"])
    folds.to_csv(OUT/"budget_folds.csv",index=False)
    records = []
    for (m,t,s,r),p in sorted(preds.items()):
        mask = np.isfinite(p)
        assert mask.sum() == (len(df) if s in ("row","group") else 1749)
        e = (p[mask]-df[t].to_numpy()[mask])**2
        tmp = pd.DataFrame({"molecule":df.molecule.to_numpy()[mask],"sq":e})
        tab = tmp.groupby("molecule").sq.agg(["sum","count"]).reset_index()
        records.append(tab.assign(model=m,target=t,protocol=s,repeat=r))
    stats = pd.concat(records,ignore_index=True)
    stats.to_csv(OUT/"budget_molecule_sse.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summarize(stats)


def summarize(stats):
    rows, reps = [], []
    for (m,t),g in stats.groupby(["model","target"]):
        rec = dict(model=m,target=t)
        boots = {}
        rng = np.random.default_rng(20261221)
        draws = rng.multinomial(159,np.full(159,1/159),size=2000)
        for protocol,f in g.groupby("protocol"):
            a,b = [f.pivot(index="molecule",columns="repeat",values=c).to_numpy() for c in ("sum","count")]
            assert a.shape==(159,5) and np.isfinite(a).all()
            rmse = np.sqrt(a.sum(0)/b.sum(0))
            for i,v in enumerate(rmse):
                reps.append(dict(model=m,target=t,protocol=protocol,repeat=i,rmse=v))
            rec[protocol]=rmse.mean()
            rec[protocol+"_sd"]=rmse.std(ddof=1)
            boots[protocol]=np.sqrt((draws@a)/(draws@b)).mean(1)
        rec["ratio"]=rec["group"]/rec["row"]
        rec["lo"],rec["hi"]=np.percentile(boots["group"]/boots["row"],[2.5,97.5])
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/"budget_summary.csv",index=False)
    pd.DataFrame(reps).to_csv(OUT/"budget_repeats.csv",index=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=8)
    run(parser.parse_args().jobs)
