"""Cross the training subtraction and test addition of the stage-II residual learner."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from triatomic_thermo import ablation as A, config as C, feature_builder, model_zoo, weighted
from ablation_injection_multibase_split3 import _protocol_indices, BASES, PROTOCOLS

OUT = C.OUT_SPLIT3 / "controlled_review"


def one(frame, X, M, cols, base, protocol, seed):
    # Each job runs in a separate worker. Limit nested forests to one CPU.
    original = model_zoo.make
    def factory(*args, **kwargs):
        est = original(*args, **kwargs)
        if hasattr(est, "n_jobs"):
            est.set_params(n_jobs=1)
        return est

    old = A.ABLATION_ESTIMATOR
    A.ABLATION_ESTIMATOR = BASES[base]
    model_zoo.make = factory
    try:
        with threadpool_limits(1):
            tr,te = _protocol_indices(protocol,frame.molecule.to_numpy(),frame["T/K"].to_numpy(),seed)
            train, test = frame.iloc[tr],frame.iloc[te]
            est,fill = A._fit_coeff_model(train,pd.unique(train.molecule),M,cols,seed)
            test_head = A._lnq_curves(test,est,M,fill,cols,grid_df=frame).pivot(
                index="row_id",columns="target",values="y_pred").loc[test.row_id]
            train_head = A._crossfit_lnq(train,M,cols,seed,C.ABLATION_CROSSFIT_FOLDS)
            fill_x = feature_builder.train_fill(frame,tr)
            a,b = X.iloc[tr].fillna(fill_x), X.iloc[te].fillna(fill_x)
            result = []
            for target,col in A.CURVE_BASELINE.items():
                y,z = train[target].to_numpy(),test[target].to_numpy()
                analytic = frame[col].to_numpy()
                subtract = {"B":analytic[tr],"F":train_head[target]}
                add = {"B":analytic[te],"F":test_head[target].to_numpy()}
                offset = subtract["B"]-subtract["F"]
                r = y-subtract["B"]
                assert np.allclose(r+offset,y-subtract["F"])
                for u,baseline in subtract.items():
                    fit = weighted.WeightedRegressor(factory(BASES[base],a.shape[1],seed=seed),
                        weights=weighted.uniform_weights(len(tr)),seed=seed)
                    fit.fit(a,y-baseline)
                    delta = fit.predict(b)
                    for v,anchor in add.items():
                        err = anchor+delta-z
                        result.append(dict(base=base,protocol=protocol,target=target,seed=seed,
                            subtract=u,add=v,n_train=len(tr),n_test=len(te),rmse=np.sqrt(np.mean(err**2)),
                            mae=np.mean(np.abs(err)),train_offset_rms=np.sqrt(np.mean(offset**2)),
                            train_residual_rms=np.sqrt(np.mean(r**2)),
                            train_correlation=np.corrcoef(r,offset)[0,1]))
            return result
    finally:
        A.ABLATION_ESTIMATOR = old
        model_zoo.make = original


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df,X,_,M,cols,_ = A._prepare(pd.read_csv(C.CLEAN_CSV))
    print("X, molecule features",X.shape[1],len(cols),flush=True)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        parts = Parallel(n_jobs=3,verbose=10,batch_size=1)(
            delayed(one)(df,X,M,cols,m,p,s) for s in range(42,47) for p in PROTOCOLS for m in BASES)
    raw = pd.DataFrame(sum(parts,[]))
    raw.to_csv(OUT/"replacement_raw.csv",index=False)
    tab = raw.pivot(index=["base","protocol","target","seed"],columns=["subtract","add"],values="rmse")
    tab.columns = ["".join(pair) for pair in tab.columns]
    tab["FF_minus_BB"] = tab.FF-tab.BB
    tab["interaction"] = tab.FF-tab.FB-tab.BF+tab.BB
    avg = tab.groupby(level=[0,1,2]).mean()
    avg["FF_worse_seeds"] = tab.FF_minus_BB.gt(0).groupby(level=[0,1,2]).sum()
    avg.to_csv(OUT/"replacement_summary.csv")
    print(avg.round(3))
