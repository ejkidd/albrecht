import numpy as np
import pandas as pd
import pytest

from albrecht.io import detect_units, read_expression, to_cpm


def test_counts_become_cpm(counts):
    cpm, units = to_cpm(counts)
    assert units == "counts"
    np.testing.assert_allclose(cpm.sum(), 1e6)


def test_cpm_is_kept(cpm):
    again, units = to_cpm(cpm)
    assert units == "cpm"
    pd.testing.assert_frame_equal(again, cpm)


def test_ambiguous_units_are_refused(cpm):
    with pytest.raises(ValueError, match="counts or CPM"):
        detect_units(cpm * 0.5)


def test_ensembl_ids_are_refused():
    df = pd.DataFrame({"s1": [1, 2, 3]}, index=["ENSG00000000003", "ENSG00000000005", "ENSG00000000419"])
    with pytest.raises(ValueError, match="Ensembl"):
        to_cpm(df)


def test_reads_tsv(tmp_path, counts):
    path = tmp_path / "counts.tsv"
    counts.iloc[:50].to_csv(path, sep="\t")
    pd.testing.assert_frame_equal(read_expression(path), counts.iloc[:50], check_names=False)
