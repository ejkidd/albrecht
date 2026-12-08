import numpy as np
import pandas as pd

from albrecht import cli
from albrecht.uncertainty import intervals
from conftest import EXAMPLE


def test_intervals_bracket_the_estimate(cpm, counts):
    sub = cpm.iloc[:, :2]
    b = intervals(sub, counts.iloc[:, :2].sum(), replicates=8, seed=1)
    assert b.kind("Neutrophils") == "prediction" and b.kind("CD4_naive") == "stability"
    assert b.kind("gdT") == "prediction" and b.kind("gdT", "subsets") == "stability"
    for name, est in b.estimate.tables().items():
        assert (b.lower[name] <= est + 1e-12).all().all()
        assert (b.upper[name] >= est - 1e-12).all().all()
        assert (b.sd[name] >= 0).all().all()
    long = b.long()
    assert set(long.columns) == {"library", "table", "population", "estimate", "sd", "lower", "upper", "interval"}
    assert b.sd["leukocytes"]["Neutrophils"].min() >= 0.09


def test_calibration_widens_and_relabels(cpm):
    sub = cpm.iloc[:, :1]
    plain = intervals(sub, replicates=5, calibration={})
    wide = intervals(sub, replicates=5, calibration={"Neutrophils": 0.05})
    assert wide.kind("Neutrophils") == "prediction" and plain.kind("Neutrophils") == "stability"
    assert wide.sd["leukocytes"]["Neutrophils"].iloc[0] > plain.sd["leukocytes"]["Neutrophils"].iloc[0]
    np.testing.assert_allclose(wide.sd["leukocytes"]["Monocytes"], plain.sd["leukocytes"]["Monocytes"])


def test_cli_writes_intervals(tmp_path):
    assert cli.main(["run", str(EXAMPLE), "-o", str(tmp_path), "--intervals", "3"]) == 0
    table = pd.read_csv(tmp_path / "intervals.csv")
    assert set(table["table"]) == {"leukocytes", "lineages", "subsets"}
