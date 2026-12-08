import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import albrecht
from albrecht import batch

DATA = Path(__file__).parent / "data"


def _training_data_available():
    if os.environ.get("ALBRECHT_BATCH_DATA"):
        return True
    folder = Path(os.environ.get("ALBRECHT_CACHE") or Path.home() / ".cache" / "albrecht")
    return (folder / batch.description()["training_file"]["name"]).is_file()


needs_training_data = pytest.mark.skipif(
    not _training_data_available(),
    reason="batch training data not present; set ALBRECHT_BATCH_DATA or run once with network access")


def test_unknown_mode_is_refused(cpm):
    with pytest.raises(ValueError, match="mode must be one of"):
        albrecht.deconvolve(cpm, mode="cohort")


def test_batch_needs_ten_libraries(cpm):
    with pytest.raises(ValueError, match="at least 10 libraries"):
        albrecht.deconvolve(cpm.iloc[:, :9], mode="batch")


@pytest.fixture(scope="module")
def batch_result(cpm):
    return albrecht.deconvolve(cpm, mode="batch")


@needs_training_data
def test_batch_matches_recorded_output(batch_result):
    expected = pd.read_csv(DATA / "expected_batch.csv", index_col=0)
    got = batch_result.leukocytes[expected.columns]
    assert list(got.index) == list(expected.index)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-9)


@needs_training_data
def test_batch_changes_only_the_three_major_columns(batch_result, result):
    assert batch_result.mode == "batch" and result.mode == "single"
    others = [c for c in result.leukocytes.columns if c not in batch.POPS]
    pd.testing.assert_frame_equal(batch_result.leukocytes[others], result.leukocytes[others])
    pd.testing.assert_frame_equal(batch_result.lineages, result.lineages)
    pd.testing.assert_frame_equal(batch_result.subsets, result.subsets)
    assert not np.allclose(batch_result.leukocytes[batch.POPS], result.leukocytes[batch.POPS])


def test_training_file_must_match_its_checksum(tmp_path, monkeypatch):
    bad = tmp_path / "batch_training.npz"
    bad.write_bytes(b"not the training data")
    monkeypatch.setenv("ALBRECHT_BATCH_DATA", str(bad))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        batch.training_file()
