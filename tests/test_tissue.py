import numpy as np
import pandas as pd
import pytest

from albrecht import tissue

TYPES = ["Hepatocyte", "Kupffer", "Endothelial", "T"]
UMI = {"Hepatocyte": 8000, "Kupffer": 4000, "Endothelial": 2000, "T": 1000}


@pytest.fixture(scope="module")
def pseudobulk():
    rng = np.random.default_rng(0)
    genes = [f"TESTGENE{i}" for i in range(300)]
    base = rng.gamma(0.5, 20.0, size=(300, 4))
    for t in range(4):
        base[t * 30:(t + 1) * 30, t] *= 40
    prof = base / base.sum(axis=0)
    cols, data, n = [], [], []
    for d in ["d1", "d2", "d3", "d4", "d5"]:
        mix = rng.dirichlet([4, 2, 2, 1]) * 2000
        for j, t in enumerate(TYPES):
            cells = int(mix[j]) + 40
            noisy = prof[:, j] * rng.lognormal(0, 0.15, 300)
            data.append(rng.poisson(noisy / noisy.sum() * UMI[t] * cells))
            cols.append(f"{d}|{t}")
            n.append(cells)
    counts = pd.DataFrame(np.array(data).T, index=genes, columns=cols)
    return counts, pd.Series(n, index=cols)


def test_reference_learns_content(pseudobulk):
    ref = tissue.build(*pseudobulk)
    assert ref.content["Hepatocyte"] > 3 * ref.content["T"]
    assert set(ref.profiles.columns) == set(TYPES)


def test_held_out_donors_are_recovered(pseudobulk):
    res = tissue.held_out_check(*pseudobulk, per_type=30)
    err = (res["estimate"] - res["truth"]).abs()
    assert err.mean() < 0.03


def test_without_content_rna_share_is_returned(pseudobulk):
    counts, cells = pseudobulk
    ref = tissue.build(counts, cells, exclude_donors={"d1"})
    bulk = counts[[c for c in counts.columns if c.startswith("d1|")]].sum(axis=1).to_frame("d1")
    rna = tissue.deconvolve_bulk(bulk, ref).loc["d1"]
    cellshare = tissue.deconvolve_bulk(bulk, ref, use_content=True).loc["d1"]
    assert rna["Hepatocyte"] > cellshare["Hepatocyte"]


def test_save_and_load(pseudobulk, tmp_path):
    ref = tissue.build(*pseudobulk)
    tissue.save(ref, tmp_path / "ref.csv")
    back = tissue.load(tmp_path / "ref.csv")
    pd.testing.assert_series_equal(back.content, ref.content, check_names=False, atol=1e-4)
    assert back.profiles.shape == ref.profiles.shape


@pytest.mark.parametrize("name", tissue.ORGANS)
def test_shipped_organs_load(name):
    ref = tissue.organ(name)
    assert ref.profiles.shape[0] > 1000 and (ref.content > 0).all()


def test_calibrated_intervals(pseudobulk, tmp_path):
    counts, cells = pseudobulk
    ref = tissue.calibrate(tissue.build(counts, cells), tissue.held_out_check(counts, cells, per_type=30))
    assert ref.rmse.notna().all()
    tissue.save(ref, tmp_path / "r.csv")
    back = tissue.load(tmp_path / "r.csv")
    bulk = counts[[c for c in counts.columns if c.startswith("d2|")]].sum(axis=1).to_frame("d2")
    iv = tissue.intervals(tissue.deconvolve_bulk(bulk, back, per_type=30), back)
    assert (iv["interval"] == "held-out").all()
    assert ((iv["lower"] <= iv["estimate"]) & (iv["estimate"] <= iv["upper"])).all()
