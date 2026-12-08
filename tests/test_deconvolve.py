from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import albrecht

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("table", ["leukocytes", "lineages", "subsets"])
def test_matches_recorded_output(result, table):
    expected = pd.read_csv(DATA / f"expected_{table}.csv", index_col=0)
    got = result.tables()[table]
    assert list(got.columns) == list(expected.columns)
    assert list(got.index) == list(expected.index)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-9)


def test_lineages_and_subsets_sum_to_one(result):
    np.testing.assert_allclose(result.lineages.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(result.subsets.sum(axis=1), 1.0, atol=1e-12)


def test_fractions_are_in_range(result):
    for table in (result.leukocytes, result.lineages):
        assert ((table >= 0) & (table <= 1)).all().all()
    # subset regressors are unconstrained, so a near-zero subset can come out slightly negative
    assert (result.subsets >= -0.01).all().all() and (result.subsets <= 1).all().all()


def test_each_library_is_estimated_on_its_own(cpm, result):
    alone = albrecht.deconvolve(cpm[["GSM8027809"]])
    reordered = albrecht.deconvolve(cpm[["GSM8027812", "GSM8027809", "GSM8027807"]])
    for name, table in result.tables().items():
        np.testing.assert_allclose(alone.tables()[name].loc["GSM8027809"], table.loc["GSM8027809"], atol=1e-12)
        np.testing.assert_allclose(reordered.tables()[name].loc["GSM8027809"], table.loc["GSM8027809"], atol=1e-12)


def test_missing_genes_are_counted(cpm, result):
    dropped = cpm.drop(index=cpm.index[::10])
    dropped = dropped / dropped.sum() * 1e6
    filled = albrecht.deconvolve(dropped).genes_filled
    assert (filled > result.genes_filled).all()


def test_rejects_counts_passed_as_cpm(counts):
    with pytest.raises(ValueError, match="more than one million"):
        albrecht.deconvolve(counts)


def test_rejects_negative_values(cpm):
    bad = cpm.copy()
    bad.iloc[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        albrecht.deconvolve(bad)


def test_rejects_duplicate_genes(cpm):
    with pytest.raises(ValueError, match="duplicate gene"):
        albrecht.deconvolve(pd.concat([cpm, cpm.iloc[:1]]))
