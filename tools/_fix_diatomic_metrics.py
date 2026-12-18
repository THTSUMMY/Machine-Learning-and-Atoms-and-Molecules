import csv
from pathlib import Path
out = Path("outputs_diatomic")
canon = ["protocol","seed","target","model","baseline_col","n_trials","tuning_mode","n_train","n_val","n_test","best_params","val_r2","val_rmse","val_mae","norefit_r2","norefit_rmse","norefit_mae","norefit_bias","refit_r2","refit_rmse","refit_mae","refit_bias","baseline_test_r2","baseline_test_rmse","elapsed_s"]
for p in ["molecule3","temperature3"]:
    f = out / f"main_protocol_metrics_{p}.csv"
    rows = list(csv.reader(f.open(encoding="utf-8-sig")))
    head = rows[0]
    print(p, "header", len(head), "rows", len(rows)-1)
    if len(head) == len(canon):
        continue
    fixed = []
    for r in rows[1:]:
        if len(r) == len(canon)-1:
            r = r[:6] + ["tuned"] + r[6:]
        if len(r) != len(canon):
            print("BAD ROW", len(r), r[:10]); continue
        fixed.append(r)
    with f.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(canon); w.writerows(fixed)
    print("fixed", p, len(fixed))
