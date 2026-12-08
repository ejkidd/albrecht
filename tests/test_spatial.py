import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

from albrecht import spatial

TYPES = ["Tumour", "Fibroblast", "T", "Macrophage"]


@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(0)
    genes = [f"TESTGENE{i}" for i in range(400)]
    base = rng.gamma(0.5, 20.0, size=(400, 4))
    for t in range(4):  # 40 markers per type
        base[t * 40:(t + 1) * 40, t] *= 30
    ref = pd.DataFrame(base / base.sum(axis=0) * 1e6, index=genes, columns=TYPES)
    return ref


@pytest.fixture(scope="module")
def outs(tmp_path_factory, reference):
    rng = np.random.default_rng(1)
    root = tmp_path_factory.mktemp("visium") / "outs"
    m = root / "filtered_feature_bc_matrix"
    (root / "spatial").mkdir(parents=True)
    m.mkdir()
    rows, cols, truth = [], [], []
    for r in range(12):
        for c in range(0, 24, 2):
            cc = c + (r % 2)
            rows.append(r)
            cols.append(cc)
            t_share = 0.6 if r < 6 else 0.05  # infiltrated top half
            w = np.array([0.6 * (1 - t_share), 0.4 * (1 - t_share), t_share * 0.7, t_share * 0.3])
            truth.append(w)
    truth = np.array(truth)
    P = reference.to_numpy() / 1e6
    Y = rng.poisson((P @ truth.T) * 3000)
    barcodes = [f"S{i}-1" for i in range(len(rows))]
    with gzip.open(m / "matrix.mtx.gz", "wb") as fh:
        mmwrite(fh, csr_matrix(Y))
    pd.DataFrame({0: reference.index, 1: reference.index, 2: "Gene Expression"}).to_csv(
        m / "features.tsv.gz", sep="\t", header=False, index=False)
    pd.Series(barcodes).to_csv(m / "barcodes.tsv.gz", header=False, index=False)
    pd.DataFrame({"barcode": barcodes, "in_tissue": 1, "array_row": rows, "array_col": cols,
                  "pxl_row_in_fullres": 0, "pxl_col_in_fullres": 0}).to_csv(root / "spatial" / "tissue_positions.csv",
                                                                             index=False)
    (root / "spatial" / "scalefactors_json.json").write_text(json.dumps({"spot_diameter_fullres": 90}))
    return root, pd.DataFrame(truth, index=barcodes, columns=TYPES)


def test_spots_recover_infiltration(outs, reference):
    root, truth = outs
    spots = spatial.read_spaceranger(root)
    fit = spatial.deconvolve_spots(spots, reference, immune=["T", "Macrophage"])
    err = (fit[TYPES] - truth).abs().mean().max()
    assert err < 0.05
    top = fit["array_row"] < 6
    assert fit.loc[top, "leukocytes"].mean() > 0.5 > fit.loc[~top, "leukocytes"].mean()


def test_pooling_sums_neighbours(outs):
    root, _ = outs
    spots = spatial.read_spaceranger(root)
    pooled = spatial.neighbours_sum(spots.counts, spots.positions, 1)
    inner = spots.positions.reset_index().query("array_row == 5 and array_col == 11").index[0]
    assert pooled[:, inner].sum() > 5 * spots.counts[:, inner].sum()


def test_build_reference_from_cells(tmp_path, reference):
    rng = np.random.default_rng(2)
    cells, labels = [], []
    for t in TYPES:
        p = reference[t].to_numpy() / 1e6
        cells.append(rng.poisson(p[:, None] * 2000, size=(len(p), 30)))
        labels += [t] * 30
    M = np.hstack(cells)
    d = tmp_path / "filtered_feature_bc_matrix"
    d.mkdir()
    with gzip.open(d / "matrix.mtx.gz", "wb") as fh:
        mmwrite(fh, csr_matrix(M))
    pd.DataFrame({0: reference.index, 1: reference.index, 2: "Gene Expression"}).to_csv(
        d / "features.tsv.gz", sep="\t", header=False, index=False)
    bc = [f"C{i}" for i in range(M.shape[1])]
    pd.Series(bc).to_csv(d / "barcodes.tsv.gz", header=False, index=False)
    pd.DataFrame({"barcode": bc, "cell_type": labels}).to_csv(tmp_path / "labels.csv", index=False)
    built = spatial.build_reference(d, tmp_path / "labels.csv")
    assert sorted(built.columns) == sorted(TYPES)
    r = np.corrcoef(np.log1p(built["T"]), np.log1p(reference.loc[built.index, "T"]))[0, 1]
    assert r > 0.8
