import pandas as pd

from facsverse.metadata import keyword_table, select_keywords


WSP_KW = {
    "$TOT": "1000", "$P1N": "FSC-A", "P1DISPLAY": "LIN", "LASER1NAME": "Violet",
    "FJ_FCS_VERSION": "3.1", "$P24N": "Comp-APC-A", "CREATOR": "SpectroFlo",
    "TUBENAME": "Well_001", "Group": "ConditionA", "MouseID": "1", "Weight": "0.53",
}
FCS_KW = {"tot": "1000", "p1n": "FSC-A", "p1display": "LIN", "laser1name": "Violet",
          "creator": "SpectroFlo", "tubename": "Well_001"}


def test_select_keywords_keeps_user_and_useful_fcs_keywords():
    kw = select_keywords(WSP_KW, FCS_KW)
    assert set(kw) == {"TUBENAME", "Group", "MouseID", "Weight"}
    assert kw["Group"] == ("ConditionA", "workspace")
    assert kw["TUBENAME"][1] == "fcs"


def test_select_keywords_include_and_exclude():
    kw = select_keywords(WSP_KW, FCS_KW, include=["Group", "Missing"])
    assert list(kw) == ["Group", "Missing"]
    assert kw["Missing"] == ("", "missing")
    kw = select_keywords(WSP_KW, FCS_KW, exclude=["Weight"])
    assert "Weight" not in kw


def test_variable_keyword_sets_and_type_casting():
    per_sample = {
        "s1": select_keywords(WSP_KW, FCS_KW),
        "s2": select_keywords({**WSP_KW, "MouseID": "2", "Weight": "0.61", "Operator": "LF"}, FCS_KW),
    }
    tab, sources = keyword_table(per_sample, as_category=["MouseID"])
    assert {"Group", "MouseID", "Weight", "Operator"} <= set(tab.columns)
    assert isinstance(tab["MouseID"].dtype, pd.CategoricalDtype)       # kept as category
    assert tab["Weight"].dtype == float                                 # numeric keyword -> number
    assert pd.isna(tab.loc["s1", "Operator"])                           # absent in s1: missing, not a category
    assert list(tab["Operator"].cat.categories) == ["LF"]
    assert sources["Operator"] == "workspace"


def test_id_like_keywords_need_as_category():
    per_sample = {s: {"MouseID": (v, "workspace")} for s, v in (("a", "07"), ("b", "7"))}
    assert keyword_table(per_sample)[0]["MouseID"].nunique() == 1             # "07" and "7" both become 7
    tab, _ = keyword_table(per_sample, as_category=["MouseID"])
    assert list(tab["MouseID"].astype(str)) == ["07", "7"]
