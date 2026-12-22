"""Regression checks for data-to-report consistency."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tools import revision_n5_n8_n10 as ranks, revision_table7_ci as ci, verify_manuscript_numbers as audit
from triatomic_thermo import integrated, uq

FOUR = ROOT / "outputs_split3/nested_cv/four_protocols"


def test_random_repeats_and_matched_statistics():
    raw = pd.read_csv(FOUR / "random82_repeated.csv")
    sel = raw[raw.selected]
    best = raw.groupby(["target", "repeat"]).val_rmse.min().sort_index()
    assert len(sel) == len(best) == 35
    np.testing.assert_allclose(sel.set_index(["target", "repeat"]).val_rmse.sort_index(), best)
    matched = pd.read_csv(FOUR / "four_protocols_matched_5rep.csv").set_index("target")
    groups = sel.groupby("target").rmse
    np.testing.assert_allclose(matched.random_5rep_mean, groups.mean().loc[matched.index])
    np.testing.assert_allclose(matched.random_5rep_sd, groups.std().loc[matched.index])
    np.testing.assert_allclose(matched.ratio_nested_over_random_5rep,
                               matched.nested_5rep_mean / matched.random_5rep_mean)


def test_rank_bootstrap_preserves_repeats():
    # Two molecules with unequal row counts. Repeat RMSEs are 1 and 3.
    assert ranks._mean_repeat_rmse(np.array([[1, 9], [2, 18]]), np.array([[1, 1], [2, 2]])) == 2


def test_ci_rejects_incomplete_and_nonfinite_matches():
    stored = pd.read_csv(ci.SUM)
    assert ci.compare_metrics(stored, stored).max_abs_diff.max() == 0
    with pytest.raises(ValueError):
        ci.compare_metrics(stored.iloc[1:], stored)
    with pytest.raises(ValueError):
        ci.compare_metrics(stored.assign(rmse=np.nan), stored)


def test_uq_requires_same_model(monkeypatch, tmp_path):
    monkeypatch.setattr(uq.C, "PRED_DIR_3", tmp_path)
    (tmp_path / "predictions_molecule3_test.csv").write_text("residual\n1\n")
    with pytest.raises(FileNotFoundError, match="norefit"):
        uq._test_preds_for_conformal("molecule3")
    assert np.isinf(uq._conformal_quantile(np.arange(4), 0.1))


def test_audit_rejects_missing_manuscript(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["audit", "--paper-dir", str(tmp_path)])
    monkeypatch.setattr(audit, "build_live_number_bank", lambda: (set(), []))
    assert audit.main() != 0


def test_fourway_detects_wrong_column_even_if_number_exists_elsewhere():
    matched = pd.read_csv(FOUR / "four_protocols_matched_5rep.csv")
    block = r"$C_p$ & $0.226\pm0.076$ & $2.298\pm0.076$ & 10.18 [9.46, 10.89] & 2.376 [1.873, 2.869] & 0.603 [0.458, 0.737] & XGB:5"
    errors = audit.check_fourway_table(block, matched)
    assert any("Cp random_5rep_sd" in e["context"] for e in errors)


def test_integrated_missing_temperature_ci(monkeypatch):
    matched = pd.read_csv(FOUR / "four_protocols_matched_5rep.csv").drop(columns="temp_refit_cluster_ci_lo")
    monkeypatch.setattr(integrated, "_read_csv", lambda _: matched)
    assert "区间不完整" in integrated._nested_table()[0]


def test_external_strata_match_full_temperature_errors():
    from triatomic_thermo import statistical_thermo

    data = ROOT / "data/processed"
    burcat = statistical_thermo.build_physics_features(pd.read_csv(data / "burcat_external.csv"))
    err = burcat.Cp - burcat.cp_harmonic
    near = (err.pow(2).groupby(burcat.molecule).mean().pow(0.5) < 0.25).sum()
    prov = pd.read_csv(data / "burcat_external_provenance.csv")
    g3 = prov.burcat_ref.str.contains("G3B3", case=False, na=False).sum()
    strata = pd.read_csv(ROOT / "outputs_split3/external_validation/burcat40_source_stratified.csv")
    for key, expected in [("recipe_g3b3_10", g3), ("recipe_non_g3b3_30", len(prov) - g3),
                          ("rrho_near_pure_lt0.25_23", near), ("rrho_anharm_ge0.25_17", len(prov) - near)]:
        assert set(strata.loc[strata.stratum == key, "n_molecules"]) == {expected}
        assert int(key.rsplit("_", 1)[1]) == expected


REVIEW = ROOT / "outputs_split3/controlled_review"


def test_matched_budget_and_single_fit_temperature_scores():
    folds = pd.read_csv(REVIEW / "budget_folds.csv")
    key = ["model", "target", "repeat", "fold"]
    assert len(folds) == 1680 and not folds.duplicated(key + ["protocol"]).any()
    f = folds.set_index(key).sort_index()
    for a, b in [("row", "group"), ("strict", "refit")]:
        fields = ["n_test", "seed"] + (["n_train"] if a == "row" else [])
        pd.testing.assert_frame_equal(f.loc[f.protocol == a, fields], f.loc[f.protocol == b, fields])
    assert (f.loc[f.protocol == "group", "overlap"] == 0).all()
    assert (f.loc[f.protocol == "row", "overlap"] == 159).all()
    keys = ["target", "model", "protocol", "repeat"]
    tab = folds.assign(sse=folds.n_test * folds.rmse**2).groupby(keys)[["sse","n_test"]].sum()
    reps = pd.read_csv(REVIEW / "budget_repeats.csv").set_index(keys).sort_index()
    np.testing.assert_allclose(reps.rmse, np.sqrt(tab.sse / tab.n_test))
    avg = reps.rmse.groupby(level=[0,1,2]).mean().unstack()
    summary = pd.read_csv(REVIEW / "budget_summary.csv").set_index(keys[:2]).sort_index()
    np.testing.assert_allclose(summary[avg.columns], avg)
    np.testing.assert_allclose(summary.ratio, avg.group / avg.row)


def test_replacement_pairs_and_csv_audit():
    from tools import review_tables
    raw = pd.read_csv(REVIEW / "replacement_raw.csv")
    keys = ["base", "protocol", "target"]
    a = raw.pivot(index=keys+["seed"], columns=["subtract","add"], values="rmse")
    assert a.shape == (120,4) and np.isfinite(a.to_numpy()).all()
    a.columns = ["".join(c) for c in a.columns]
    b = pd.read_csv(REVIEW / "replacement_summary.csv").set_index(keys).sort_index()
    np.testing.assert_allclose(b[a.columns], a.groupby(level=keys).mean())
    np.testing.assert_allclose(b.FF_minus_BB, b.FF - b.BB)
    assert (b.FF_minus_BB > 0).sum() == 23
    blocks = {k: "\\midrule\n" + "\n".join(v) + "\n\\bottomrule" for k,v in review_tables.rows().items()}
    assert not review_tables.compare(blocks, True)
    blocks["tab:fourway"] = blocks["tab:fourway"].replace("10.07", "8.77")
    assert review_tables.compare(blocks, True)


def test_paired_external_strata_recompute_from_molecules():
    groups = pd.read_csv(REVIEW / "external_groups.csv").set_index("molecule")
    loss = pd.read_csv(REVIEW / "external_sse.csv")
    all_scores = pd.read_csv(REVIEW / "external_summary.csv")
    assert groups[["all","G3B3","seen","Ge","exp_geometry","seen_other"]].sum().tolist() == [40,10,37,3,8,27]
    assert (groups.G3B3 ^ groups.other_source).all() and (groups.Ge ^ groups.seen).all()
    for t, frame in loss.groupby("target"):
        err = frame.set_index("molecule").loc[groups.index]
        assert err.n.sum() == 2470
        for row in all_scores[all_scores.target == t].itertuples():
            selected = err.loc[groups[row.group]]
            assert len(selected) == row.n_mol and selected.n.sum() == row.n_rows
            assert selected[row.method].notna().all()
            rmse = np.sqrt(selected[row.method].sum() / row.n_rows)
            assert rmse == pytest.approx(row.rmse)
            assert rmse - np.sqrt(selected[row.ref].sum() / row.n_rows) == pytest.approx(row.diff)
            assert row.macro_rmse == pytest.approx(np.sqrt(selected[row.method] / selected.n).mean())


def test_burcat_backend_sources():
    audit = pd.read_csv(REVIEW / "xgb_backend_audit.csv")
    assert len(audit) == 15 and not audit.duplicated(["target", "n_features", "device", "n_jobs"]).any()
    assert audit.groupby("target").params.nunique().eq(1).all()
    assert audit.seed.eq(42).all() and audit.n_test.eq(2470).all()
    primary = pd.read_csv(REVIEW / "external_summary.csv")
    primary = primary.query("group=='all' and method=='direct'").set_index("target")
    supplement = pd.read_csv(REVIEW.parent / "external_validation/burcat40_formation_no_d0de.csv")
    supplement = supplement.query("eval_dataset=='burcat_all_40' and model=='xgboost' "
                                  "and hparam_regime=='nested_25fold_mode'").set_index(["target", "n_features"])
    for row in audit.itertuples():
        if row.device == "cpu":
            if row.n_jobs == -1:
                assert pd.isna(row.reference_rmse)
                continue
            assert row.n_features == 21 and row.n_jobs == 1
            expected = primary.at[row.target, "rmse"]
        else:
            assert row.device.startswith("cuda")
            expected = supplement.at[(row.target, row.n_features), "rmse"]
        assert row.rmse == pytest.approx(expected, abs=1e-6)
        assert row.reference_rmse == pytest.approx(expected, abs=1e-6)


def test_burcat_source_labels_and_feature_ladder():
    ext = REVIEW.parent / "external_validation"
    src = pd.read_csv(ROOT / "data/processed/burcat_external_provenance.csv").set_index("molecule")
    marked = src.burcat_ref.str.contains("G3B3", case=False, na=False)
    groups = pd.read_csv(REVIEW / "external_groups.csv").set_index("molecule")
    assert marked.index.is_unique and marked.equals(groups.G3B3.reindex(marked.index))
    assert (groups.G3B3 & groups["post_lt0.25"]).sum() == 10
    mol = pd.read_csv(ext / "burcat40_per_molecule_stratified.csv")
    assert mol.is_g3b3.equals(mol.molecule.map(marked))
    strata = pd.read_csv(ext / "burcat40_source_stratified.csv")
    for label, count, rows in [("recipe_g3b3_10", 10, 630), ("recipe_non_g3b3_30", 30, 1840)]:
        part = strata[strata.stratum == label]
        assert len(part) and part.n_molecules.eq(count).all() and part.n_rows.eq(rows).all()
    for file in ["breakthrough_control_janaf_5fold.csv", "breakthrough_control_burcat40.csv"]:
        df = pd.read_csv(ext / file).query("model != 'L0_baseline'")
        expected = df.config.str[0].map(dict(A=23, B=23, C=23, D=27, E=28))
        assert df.n_features.eq(expected).all()


def test_five_modes_and_crossed_results_have_separate_sources():
    folder = REVIEW.parent / "ablation_injection_multibase"
    raw = pd.read_csv(folder / "injection_multibase_raw.csv")
    keys = ["base", "protocol", "target", "mode"]
    scores = raw.groupby(keys).rmse.agg(["mean", "std", "count"])
    stored = pd.read_csv(folder / "injection_multibase_summary.csv").set_index(keys).sort_index()
    assert len(scores) == 120 and scores["count"].eq(5).all()
    np.testing.assert_allclose(scores[["mean", "std"]], stored[["rmse_mean", "rmse_sd"]])
    key = ("rf", "temperature3_strict3000", "H-H(Tr)")
    m = scores["mean"].unstack().loc[key]
    r = pd.read_csv(REVIEW / "replacement_summary.csv").set_index(keys[:3]).loc[key]
    report = "\n".join(integrated._controlled_results())
    assert f"II → IV 为 {m.residual:.3f} → {m.both:.3f}" in report
    assert f"BB → FF 为 {r.BB:.3f} → {r.FF:.3f}" in report
    assert report in (REVIEW.parent / "report_integrated.md").read_text(encoding="utf-8")
