import numpy as np
import pandas as pd
import pytest

from albrecht import mirna

TYPES = ["Neutrophil", "Lymphocyte", "Monocyte"]


@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(0)
    names = [f"miR-{1000 + i}-5p" for i in range(120)] + mirna.ERYTHROID
    base = rng.gamma(0.6, 200.0, size=(len(names), 3))
    for t in range(3):
        base[t * 20:(t + 1) * 20, t] *= 40
    base[-len(mirna.ERYTHROID):] *= 50  # erythroid miRNAs abundant everywhere in the reference too
    return pd.DataFrame(base / base.sum(axis=0) * 1e6, index=names, columns=TYPES)


def test_recovers_mixture(reference):
    rng = np.random.default_rng(1)
    truth = pd.DataFrame([[0.6, 0.3, 0.1], [0.4, 0.45, 0.15]], index=["a", "b"], columns=TYPES)
    leuk = reference.drop(index=mirna.ERYTHROID).to_numpy() @ truth.T.to_numpy()
    counts = pd.DataFrame(rng.poisson(leuk / leuk.sum(axis=0) * 2e6), index=reference.index.drop(mirna.ERYTHROID),
                          columns=truth.index)
    rbc = pd.DataFrame(5e6, index=mirna.ERYTHROID, columns=truth.index)  # red cells dominate whole blood
    counts = pd.concat([counts, rbc])
    counts.index = ["hsa-" + i for i in counts.index]
    fit, details = mirna.deconvolve_mirna(counts, reference)
    assert (fit - truth).abs().max().max() < 0.05
    assert set(details["erythroid_excluded"]) == set(mirna.ERYTHROID)
    assert details["erythroid_share"]["a"] > 0.9


def test_names():
    assert mirna.clean_name("hsa-miR-21-5p") == "miR-21-5p"
    with pytest.raises(ValueError, match="hairpin"):
        mirna.clean_name("hsa-mir-21")
    t = mirna.harmonise(pd.DataFrame({"s": [3, 4]}, index=["hsa-miR-150", "miR-150-5p"]),
                        pd.Index(["miR-150-5p"]))
    assert t.loc["miR-150-5p", "s"] == 7


def test_summary_with_bundled_reference():
    ref = mirna.default_reference()
    assert {"Neutrophil", "Erythrocyte", "Thrombocyte", "Plasma"} <= set(ref.columns)
    counts = (ref["Erythrocyte"] * 0.9 + ref["Neutrophil"] * 0.1).round().astype(int).to_frame("lib")
    out = mirna.summarise(counts)
    assert out.at["lib", "erythrocyte_signal"] > 0.7
    assert out.at["lib", "leukocyte_signal"] < 0.3
