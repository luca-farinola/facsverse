"""Config, FCS matching, group selection, sample sheet, concordance status and the check command."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import CONFIG
from facsverse import io as I
from facsverse.config import load_config


# ---------------------------------------------------------------- config
def test_example_config_loads():
    cfg = load_config(CONFIG)
    assert cfg.results_dir.name == "Configuration"                 # {experiment} = file name
    assert cfg.figures_dir == cfg.results_dir / "figures"          # "" = <results_dir>/figures
    assert cfg.paths.wsp.endswith("FlowjoSession.wsp")
    assert cfg.analysis.p_column == "p_adj" and cfg.import_.exclude_groups == ["Compensation"]
    assert cfg.analysis.exclude_populations == [] and cfg.import_.population_names == {}


@pytest.mark.parametrize("bad", ["analysis: {test: wilcoxon}", "analysis: {p_column: q}"])
def test_invalid_test_or_p_column_rejected(tmp_path, bad):
    p = tmp_path / "c.yaml"
    p.write_text(f"paths: {{wsp: a.wsp, fcs_dir: .}}\n{bad}\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_experiment_placeholder(tmp_path):
    p = tmp_path / "my_exp.yaml"
    p.write_text("paths: {wsp: a.wsp, fcs_dir: ., results_dir: 'out/{experiment}'}\n")
    cfg = load_config(p)
    assert Path(cfg.paths.results_dir) == (tmp_path / "out" / "my_exp").resolve()


# ---------------------------------------------------------------- groups and matching
INFO = {
    "groups": {"All Samples": ["a", "b", "c"], "Tissue": ["a", "b"], "Compensation": ["c"]},
    "samples": {
        "a": {"uri": "file:/C:/acq/plate1/A1.fcs", "keywords": {}},
        "b": {"uri": "file:/C:/acq/plate2/A1.fcs", "keywords": {}},     # same file name, other plate
        "c": {"uri": "file:/C:/acq/comp/FITC.fcs", "keywords": {"$FIL": "FITC.fcs"}},
    },
}


def test_compensation_group_skipped_by_default():
    sg, groups = I._assign_groups(INFO, None, {"a", "b", "c"})
    assert groups == ["Tissue"] and set(sg) == {"a", "b"}
    only_all = {"groups": {"All Samples": ["a", "c"], "Compensation": ["c"]}, "samples": INFO["samples"]}
    sg, groups = I._assign_groups(only_all, None, {"a", "c"})
    assert groups == ["All Samples"] and set(sg) == {"a"}               # controls removed from All Samples
    sg, _ = I._assign_groups(INFO, None, {"a", "b", "c"}, exclude_groups=[])
    assert set(sg) == {"a", "b", "c"}


def test_match_by_uri_folder_and_fil(tmp_path):
    files = [tmp_path / "plate1" / "A1.fcs", tmp_path / "plate2" / "A1.fcs", tmp_path / "x" / "FITC.fcs"]
    matched, missing = I.match_fcs_files(INFO, files)
    assert matched == {"a": files[0], "b": files[1], "c": files[2]} and missing == []
    # a tie (no folder tells them apart) is an error, not a silent pick
    tie = [tmp_path / "p" / "A1.fcs", tmp_path / "q" / "A1.fcs"]
    with pytest.raises(ValueError, match="Several FCS files"):
        I.match_fcs_files(INFO, tie, ["a"])
    _, missing = I.match_fcs_files(INFO, files[:1], ["a", "c"])
    assert missing == ["c"]


def test_require_all_samples(tmp_path, synthetic):
    cfg = load_config(synthetic.config)
    fcs = tmp_path / "fcs"
    shutil.copytree(cfg.paths.fcs_dir, fcs)
    next(fcs.rglob("*.fcs")).unlink()
    with pytest.raises(FileNotFoundError, match="require_all_samples"):
        I.wsp_to_anndata(cfg.paths.wsp, fcs, max_events_per_sample=50, verbose=False)
    with pytest.warns(UserWarning, match="no FCS file"):
        a = I.wsp_to_anndata(cfg.paths.wsp, fcs, max_events_per_sample=50, verbose=False,
                             require_all_samples=False)
    assert a.obs["sample_id"].nunique() == 11


def test_wsp_stain_names_win_over_fcs():
    kw = {"$P1N": "FSC-A", "$P2N": "FITC-A", "$P2S": "CD3e", "$P3N": "PE-A"}
    assert I.wsp_stain_names(["FSC-A", "FITC-A", "PE-A"], ["", "CD3", "CD19"], kw) == ["", "CD3e", "CD19"]


def test_inconsistent_marker_names_warn():
    tabs = {"s1": I.channel_table(["FITC-A"], ["CD3"]), "s2": I.channel_table(["FITC-A"], ["CD-3"])}
    with pytest.warns(UserWarning, match="different marker names"):
        I._warn_inconsistent_markers(tabs, {"s1": "g", "s2": "g"})


def test_concordance_status():
    c = pd.DataFrame({"flowjo_count": [100, 100, -1], "rel_diff": [0.0, 0.2, np.nan]})
    assert list(I.concordance_status(c, 0.01)) == ["concordant", "differs", "no FlowJo count"]


# ---------------------------------------------------------------- sample sheet
def test_sample_sheet_adds_and_overrides_metadata(tmp_path, synthetic):
    cfg = load_config(synthetic.config)
    sheet = tmp_path / "sheet.csv"
    rows = ["file,Group,Batch"] + [f"Blood_M0{i}.fcs,Sheet{i % 2},B{i}" for i in range(1, 7)]
    sheet.write_text("\n".join(rows) + "\nunknown.fcs,X,Y\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = I.wsp_to_anndata(cfg.paths.wsp, cfg.paths.fcs_dir, max_events_per_sample=20, verbose=False,
                             sample_sheet=sheet, keywords_as_category=["MouseID"])
    msgs = " ".join(str(x.message) for x in w)
    assert "not in the sample sheet" in msgs and "match no imported sample" in msgs
    blood = a.obs["wsp_group"] == "Blood"
    assert set(a.obs.loc[blood, "Group"].astype(str)) == {"Sheet0", "Sheet1"}    # sheet wins over keyword
    assert a.obs.loc[~blood, "Batch"].isna().all()                              # spleen not in the sheet
    assert a.uns["keyword_sources"]["Batch"] == "sample_sheet"


def test_sample_sheet_needs_a_sample_column():
    with pytest.raises(ValueError, match="sample"):
        I.read_sample_sheet(pd.DataFrame({"name": ["a"], "Group": ["x"]}))


# ---------------------------------------------------------------- check command and provenance
def test_check_passes_on_synthetic_data(synthetic):
    from facsverse.check import check_config
    report = check_config(load_config(synthetic.config))
    assert report.ok, str(report)


def test_check_reports_problems(tmp_path, synthetic):
    from facsverse.check import check_config
    from facsverse.cli import main

    text = synthetic.config.read_text(encoding="utf-8")
    text = text.replace("analysis_gate: CD45+", "analysis_gate: CD45pos").replace("compare_by: Group", "compare_by: Grp")
    text = text.replace("  exclude_markers: [CD45]", "  exclude_markers: [CD45]\n  exclude_populations: [Nope]")
    p = tmp_path / "bad.yaml"
    p.write_text(text, encoding="utf-8")
    report = check_config(load_config(p))
    joined = "\n".join(report.problems)
    assert "CD45pos" in joined and "Grp" in joined and "Nope" in joined
    assert main(["check", "--config", str(p)]) == 1
    assert main(["check", "--config", str(synthetic.config)]) == 0


def test_check_provenance_warns_on_other_workspace(tmp_path, synthetic):
    import anndata as ad

    import facsverse as fv
    cfg = load_config(synthetic.config)
    a = ad.AnnData(np.zeros((1, 1), np.float32))
    a.uns["provenance"] = {"wsp_sha256": "0" * 64, "created": "x", "wsp_file": "other.wsp"}
    with pytest.warns(UserWarning, match="does not match"):
        assert not fv.check_provenance(a, cfg)
    a.uns["provenance"]["wsp_sha256"] = I.file_sha256(cfg.paths.wsp)
    assert fv.check_provenance(a, cfg)
