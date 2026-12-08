"""Leukocyte infiltration in spatial transcriptomics (10x Visium and Visium HD, from Space Ranger).

Status: experimental, not validated against histology.

A spot holds several cells of several kinds and only a few thousand UMIs, so the whole-blood models do not apply.
Instead each spot is fitted, by maximum likelihood under a Poisson model, as a mixture of reference profiles that
cover the tissue's own cells as well as leukocytes. Fitting leukocytes alone would credit stromal and tumour
expression to them.

* **Reference.** Genes x cell types, from a single-cell atlas of the same tissue (Tabula Sapiens is CC BY 4.0), as
  mean CPM per type. :func:`build_reference` makes one from a Cell Ranger matrix (or ``.h5ad``) and a table of cell
  labels. Name the leukocyte types with ``immune`` to get a combined infiltration column.
* **Markers.** The fit uses the genes most specific to each type (share of a gene's reference expression that one
  type accounts for), so housekeeping genes do not dominate.
* **Pooling.** With ``neighbours=1`` each spot's counts are summed with those of the spots touching it on the array
  before fitting: more UMIs, less spatial resolution.
* **Fit.** y_g ~ Poisson(N * sum_t w_t p_tg), with p_t the type's profile over the markers and w the share of the
  spot's marker UMIs from each type. The EM update for w is the standard one for a mixture with known components; it
  stays non-negative and sums to 1. Dividing w by the share of each type's RNA that the markers hold gives shares of
  RNA, and dividing those by each type's relative mRNA content gives cell fractions.
* Immunoglobulin, haemoglobin, mitochondrial and ribosomal protein genes are never markers: their level varies
  between donors more than between cell types.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import genes as _genes
from .ingest import _read_cellranger_matrix


@dataclass
class Spots:
    counts: sparse.csr_matrix  # genes x spots
    genes: list[str]
    barcodes: list[str]
    positions: pd.DataFrame  # barcode index: in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres
    scalefactors: dict


def read_spaceranger(outs: str | Path) -> Spots:
    """Spots under tissue from a Space Ranger ``outs`` folder (or a Visium HD bin folder)."""
    outs = Path(outs).expanduser()
    matrix = None
    for cand in ("filtered_feature_bc_matrix.h5", "filtered_feature_bc_matrix"):
        if (outs / cand).exists():
            matrix = outs / cand
            break
    if matrix is None:
        raise ValueError(f"{outs} has no filtered_feature_bc_matrix; point at Space Ranger's outs folder (or a "
                         "binned_outputs/square_XXXum folder for Visium HD)")
    M, genes, barcodes, _ = _read_cellranger_matrix(matrix)
    genes = [_genes.current_symbol(g) for g in genes]
    spatial = outs / "spatial"
    pos = None
    for name, header in (("tissue_positions.csv", 0), ("tissue_positions_list.csv", None)):
        if (spatial / name).is_file():
            pos = pd.read_csv(spatial / name, header=header)
            break
    if pos is None and (spatial / "tissue_positions.parquet").is_file():
        pos = pd.read_parquet(spatial / "tissue_positions.parquet")
    if pos is None:
        raise ValueError(f"{spatial} has no tissue_positions file")
    if "barcode" not in pos.columns:  # tissue_positions_list.csv has no header
        pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    pos = pos.set_index("barcode")
    scale = {}
    if (spatial / "scalefactors_json.json").is_file():
        scale = json.loads((spatial / "scalefactors_json.json").read_text())
    keep = [i for i, b in enumerate(barcodes) if b in pos.index and pos.at[b, "in_tissue"] == 1]
    M = M[:, keep]
    barcodes = [barcodes[i] for i in keep]
    return Spots(counts=M.tocsr(), genes=genes, barcodes=barcodes, positions=pos.loc[barcodes], scalefactors=scale)


def build_reference(matrix: str | Path, labels: str | Path | pd.Series, min_cells: int = 20) -> pd.DataFrame:
    """Genes x cell types, mean CPM per type, from single-cell counts and a barcode -> cell type table."""
    path = Path(matrix).expanduser()
    if path.suffix == ".h5ad":
        try:
            import anndata
        except ImportError as exc:
            raise ValueError("reading .h5ad needs anndata (pip install anndata)") from exc
        ad = anndata.read_h5ad(path)
        M = sparse.csr_matrix(ad.X.T)
        genes, barcodes = list(map(str, ad.var_names)), list(map(str, ad.obs_names))
        if isinstance(labels, str) and labels in ad.obs.columns:
            labels = ad.obs[labels].astype(str)
    else:
        M, genes, barcodes, _ = _read_cellranger_matrix(path)
    if not isinstance(labels, pd.Series):
        t = pd.read_csv(labels, sep=None, engine="python")
        labels = pd.Series(t.iloc[:, 1].astype(str).to_numpy(), index=t.iloc[:, 0].astype(str))
    labels = labels.reindex(barcodes)
    lib = np.asarray(M.sum(axis=0)).ravel()
    lib[lib == 0] = 1
    cpm = M.multiply(1e6 / lib[None, :]).tocsc()
    out = {}
    for t, idx in labels.groupby(labels).groups.items():
        cols = [barcodes.index(b) for b in idx] if len(barcodes) < 5000 else np.flatnonzero(labels.to_numpy() == t)
        if len(cols) < min_cells:
            continue
        out[t] = np.asarray(cpm[:, cols].mean(axis=1)).ravel()
    if not out:
        raise ValueError(f"no cell type has {min_cells} labelled cells")
    ref = pd.DataFrame(out, index=[_genes.current_symbol(g) for g in genes])
    return ref.groupby(level=0).sum()


# genes whose level swings between donors far more than between cell types (immunoglobulin, haemoglobin),
# or that track RNA quality rather than identity: never used as markers
UNSTABLE = re.compile(r"^(IG[HKL][VDJC]|IGH[AGMDE]|JCHAIN|HB[ABDGEZMQ]\d?$|MT-|RP[SL]\d|MALAT1$|NEAT1$)")


def markers(reference: pd.DataFrame, per_type: int = 50, min_cpm: float = 10.0) -> list[str]:
    ref = reference.clip(lower=0)
    ref = ref.loc[[g for g in ref.index if not UNSTABLE.match(str(g))]]
    total = ref.sum(axis=1)
    ok = ref.max(axis=1) >= min_cpm
    spec = ref[ok].div(total[ok], axis=0)
    chosen: set[str] = set()
    for t in ref.columns:
        top = spec[t][ref.loc[spec.index, t] >= min_cpm].sort_values(ascending=False)
        chosen |= set(top.index[:per_type])
    return sorted(chosen)


def neighbours_sum(counts: sparse.csr_matrix, positions: pd.DataFrame, rings: int) -> sparse.csr_matrix:
    """Sum each spot with the spots within ``rings`` steps on the array (Visium hex grid or square bins)."""
    if rings <= 0:
        return counts
    r = positions["array_row"].to_numpy()
    c = positions["array_col"].to_numpy()
    where = {(a, b): i for i, (a, b) in enumerate(zip(r, c))}
    hexgrid = bool(np.all((r + c) % 2 == 0))  # Visium spots use doubled columns: neighbours are (0,+-2), (+-1,+-1)
    steps = [(0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)] if hexgrid else \
        [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    rows, cols = [], []
    for i, (a, b) in enumerate(zip(r, c)):
        frontier, seen = {(a, b)}, {(a, b)}
        for _ in range(rings):
            frontier = {(x + dx, y + dy) for x, y in frontier for dx, dy in steps} - seen
            seen |= frontier
        for key in seen:
            j = where.get(key)
            if j is not None:
                rows.append(j)
                cols.append(i)
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(r), len(r)))
    return (counts @ W).tocsr()


def fit_spots(Y: np.ndarray, P: np.ndarray, n_iter: int = 300, tol: float = 1e-7) -> np.ndarray:
    """EM for spot mixtures. Y genes x spots (counts), P genes x types (columns sum to 1). Returns spots x types,
    as shares of the *marker* counts; see :func:`rna_shares`."""
    k = P.shape[1]
    W = np.full((Y.shape[1], k), 1.0 / k)
    for _ in range(n_iter):
        mix = P @ W.T  # genes x spots
        ratio = np.divide(Y, mix, out=np.zeros_like(Y, dtype=float), where=mix > 0)
        new = W * (P.T @ ratio).T
        tot = new.sum(axis=1, keepdims=True)
        new = np.divide(new, tot, out=np.full_like(new, 1.0 / k), where=tot > 0)
        done = np.abs(new - W).max() < tol
        W = new
        if done:
            break
    return W


def fit_rna_shares(Y: np.ndarray, profiles: np.ndarray, n_iter: int = 300, tol: float = 1e-7) -> np.ndarray:
    """Shares of all RNA, spots x types. Y genes x spots over the marker genes; profiles the types' CPM over them.

    The EM explains the marker counts, and types differ in how much of their RNA the markers hold, so each share is
    divided by the type's marker mass before renormalising. Without this, a type with few, highly expressed markers
    (plasma cells, alveolar type 2 cells) is overestimated several-fold.
    """
    S = profiles + 1e-3
    mass = S.sum(axis=0) / 1e6
    W = fit_spots(Y, S / S.sum(axis=0, keepdims=True), n_iter=n_iter, tol=tol)
    W = W / mass
    return W / W.sum(axis=1, keepdims=True)


def deconvolve_spots(spots: Spots, reference: pd.DataFrame, immune: list[str] | None = None,
                     neighbours: int = 0, content: pd.Series | None = None,
                     per_type: int = 50) -> pd.DataFrame:
    """Spots x cell types (cell fractions), plus ``leukocytes`` (sum over ``immune``) and ``umis_used``."""
    gene_idx: dict[str, int] = {}
    for i, g in enumerate(spots.genes):
        gene_idx.setdefault(g, i)
    ref = reference.rename(index=_genes.current_symbol).groupby(level=0).sum()
    genes = [g for g in markers(ref, per_type) if g in gene_idx]
    if len(genes) < 2 * ref.shape[1]:
        raise ValueError(f"only {len(genes)} marker genes are measured; is the reference in the same gene naming "
                         "as the spots?")
    counts = neighbours_sum(spots.counts, spots.positions, neighbours)
    Y = counts[[gene_idx[g] for g in genes]].toarray().astype(float)
    W = fit_rna_shares(Y, ref.loc[genes].to_numpy(dtype=float))
    c = np.ones(ref.shape[1]) if content is None else content.reindex(ref.columns).fillna(1.0).to_numpy()
    cells = W / c
    cells = cells / cells.sum(axis=1, keepdims=True)
    out = pd.DataFrame(cells, index=spots.barcodes, columns=ref.columns)
    if immune:
        missing = [t for t in immune if t not in out.columns]
        if missing:
            raise ValueError(f"immune types not in the reference: {missing}")
        out["leukocytes"] = out[immune].sum(axis=1)
    out["umis_used"] = Y.sum(axis=0)
    out = out.join(spots.positions[["array_row", "array_col"]])
    return out


__all__ = ["Spots", "read_spaceranger", "build_reference", "markers", "neighbours_sum", "fit_spots",
           "deconvolve_spots"]
