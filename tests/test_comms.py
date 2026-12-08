import numpy as np
import pandas as pd
import pytest

from albrecht import comms


@pytest.fixture()
def db(tmp_path):
    pd.DataFrame({"partner_a": ["P1", "P1", "P9"], "partner_b": ["P2", "RC", "P2"],
                  "interactors": ["LIG-REC", "LIG-RA+RB", "ENZ-REC"],
                  "classification": ["Signaling by X", "Signaling by X", "Small molecule"],
                  "directionality": ["Ligand-Receptor"] * 3}).to_csv(tmp_path / "interaction_input.csv", index=False)
    pd.DataFrame({"complex_name": ["RC", "P9"], "uniprot_1": ["P3", "P5"], "uniprot_2": ["P4", ""],
                  "uniprot_3": "", "uniprot_4": "", "uniprot_5": "", "receptor": ["TRUE", "FALSE"],
                  "other": ["FALSE", "TRUE"]}).to_csv(tmp_path / "complex_input.csv", index=False)
    pd.DataFrame({"uniprot": ["P1", "P2", "P3", "P4", "P5"], "hgnc_symbol": ["LIG", "REC", "RA", "RB", "ENZ"]}).to_csv(
        tmp_path / "gene_input.csv", index=False)
    pd.DataFrame({"uniprot": ["P1", "P2", "P3", "P4", "P5"],
                  "receptor": ["FALSE", "TRUE", "TRUE", "TRUE", "FALSE"]}).to_csv(tmp_path / "protein_input.csv",
                                                                                index=False)
    comms.interactions.cache_clear()
    return tmp_path


def test_database_orients_and_skips_small_molecules(db):
    found = {(i.ligand, i.receptor) for i in comms.interactions(str(db))}
    assert found == {(("LIG",), ("REC",)), (("LIG",), ("RA", "RB"))}


def test_allocation_keeps_the_library_level():
    profiles = pd.DataFrame({"A": [100.0, 0.0], "B": [0.0, 50.0]}, index=["LIG", "REC"])
    f = pd.Series({"A": 0.5, "B": 0.5})
    own = comms.allocate(pd.Series({"LIG": 120.0, "REC": 10.0}), f, profiles)
    # LIG made only by A: A's own level is bulk / its fraction
    assert own.at["LIG", "A"] == pytest.approx(240.0)
    assert own.at["LIG", "B"] == 0.0
    np.testing.assert_allclose((own * f).sum(axis=1), [120.0, 10.0])


def test_scores_need_both_sides(db):
    profiles = pd.DataFrame({"A": [100.0, 0.0, 0.0, 0.0], "B": [0.0, 50.0, 40.0, 0.0]},
                            index=["LIG", "REC", "RA", "RB"])
    cpm = pd.DataFrame({"s1": [100.0, 25.0, 20.0, 0.0]}, index=profiles.index)
    fractions = pd.DataFrame({"A": [0.4], "B": [0.6]}, index=["s1"])
    table = comms.communication(cpm, fractions, profiles, database=db)
    assert set(table["interaction"]) == {"LIG-REC"}  # RB is not expressed, so the complex is not
    row = table.iloc[0]
    assert (row.sender, row.receiver) == ("A", "B")
    assert row.potential == pytest.approx(row.strength * np.sqrt(0.4 * 0.6))
