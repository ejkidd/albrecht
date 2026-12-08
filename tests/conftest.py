from pathlib import Path

import pytest

import albrecht

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "whole_blood_counts.csv.gz"


@pytest.fixture(scope="session")
def counts():
    return albrecht.read_expression(EXAMPLE)


@pytest.fixture(scope="session")
def cpm(counts):
    return albrecht.to_cpm(counts)[0]


@pytest.fixture(scope="session")
def result(cpm):
    return albrecht.deconvolve(cpm)
