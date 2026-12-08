import json

import numpy as np

from albrecht import states, tools
from conftest import EXAMPLE


def test_scores_are_per_library(cpm):
    whole, _ = states.scores(cpm)
    alone, _ = states.scores(cpm[["sample3"]])
    np.testing.assert_allclose(whole.loc["sample3"], alone.loc["sample3"])
    assert list(whole.columns) == list(states.GENE_SETS)


def test_interferon_rises_with_its_genes(cpm):
    lib = cpm[["sample1"]].copy()
    boosted = lib.copy()
    for g in states.GENE_SETS["interferon_type1"]:
        boosted.loc[g] *= 8
    before = states.scores(lib)[0].at["sample1", "interferon_type1"]
    after = states.scores(boosted)[0].at["sample1", "interferon_type1"]
    assert after > before + 1


def test_sex_and_globin_checks(cpm):
    lib = cpm[["sample1"]].copy()
    assert states.checks(lib).at["sample1", "sex"] == "female"
    male = lib.copy()
    male.loc["XIST"] = 0.0
    male.loc["RPS4Y1"] = 100.0
    assert states.checks(male).at["sample1", "sex"] == "male"
    both = lib.copy()
    both.loc["RPS4Y1"] = 100.0
    assert "ambiguous" == states.checks(both).at["sample1", "sex"]
    globin = lib.copy()
    globin.loc["HBB"] = 400000.0
    assert "globin" in states.checks(globin).at["sample1", "flags"]


def test_tool(tmp_path):
    text, is_error = tools.call("immune_states", {"path": str(EXAMPLE)})
    out = json.loads(text)
    assert not is_error and set(out["scores"]) == {f"sample{i}" for i in range(1, 7)}
