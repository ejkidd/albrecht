"""Cell composition of bulk RNA-seq from solid tissues (experimental).

The whole-blood models do not transfer to other organs. Here a bulk library is treated like one very deep spatial
spot: its counts are fitted, under a Poisson model, as a mixture of the tissue's own cell types from a single-cell
reference (see :mod:`albrecht.spatial` for the fit). Two things matter more for bulk tissue than for spots:

* **mRNA per cell.** Cell types differ several-fold in RNA content (hepatocytes and macrophages hold far more than
  lymphocytes), and a bulk library weights each type by it. Content is estimated from the reference as mean UMIs
  per cell of each type and divided out, so the result is a share of *cells*, not of RNA.
* **Dissociation bias.** Single-cell atlases over-represent types that survive dissociation (immune cells) and
  under-represent fragile or large ones (hepatocytes, adipocytes, neurons). The reference supplies profiles, not
  proportions, so this bias affects which types are present, not their estimated share; a type absent from the
  reference cannot be estimated and its RNA is credited to the closest type present.

References are built from per-donor, per-cell-type pseudobulk counts (``*_counts.csv.gz`` with columns
``donor|cell type`` and ``*_cells.csv`` with the number of cells per column), such as those made from Tabula
Sapiens (CC BY 4.0). :func:`held_out_check` rebuilds the reference without one donor, mixes that donor's cells into a
bulk library, and compares the fit with the donor's actual cell counts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import re

from . import genes as _genes
from .spatial import fit_rna_shares, markers


# Tabula Sapiens annotations collapsed to types that bulk RNA-seq can tell apart. Order matters: first match wins.
# None drops the type (too rare or too heterogeneous to profile).
COARSE_RULES: list[tuple[str, str | None]] = [
    (r"regulatory T", "T cell"), (r"NK T|natural killer T", "T cell"),
    (r"natural killer|innate lymphoid", "NK cell"), (r"T cell|thymus-derived", "T cell"),
    (r"plasma cell", "plasma cell"), (r"B cell", "B cell"), (r"monocyte", "monocyte"),
    (r"macrophage", "macrophage"), (r"dendritic", "dendritic cell"), (r"neutrophil", "neutrophil"),
    (r"basophil|mast cell", "mast cell/basophil"), (r"erythrocyte", "erythrocyte"),
    (r"platelet|hematopoietic|myeloid cell", None),
    (r"endothelial", "endothelial cell"),
    (r"fibroblast|stellate|pericyte|adventitial|smooth muscle|mesothel", "stromal cell"),
]


def coarse_type(name: str) -> str | None:
    for pattern, label in COARSE_RULES:
        if re.search(pattern, name, re.I):
            return label
    return name


@dataclass
class Reference:
    profiles: pd.DataFrame  # genes x cell types, mean CPM over donors
    content: pd.Series  # mean UMIs per cell, relative to the median type
    cells: pd.Series  # cells per type behind the profile
    donors: pd.Series  # donors per type
    rmse: pd.Series | None = None  # held-out-donor RMSE of the RNA share per type (NaN: not measurable)


def read_pseudobulk(counts_path, cells_path) -> tuple[pd.DataFrame, pd.Series]:
    counts = pd.read_csv(counts_path, index_col=0)
    cells = pd.read_csv(cells_path).set_index("group")["n_cells"]
    counts = counts.rename(index=_genes.current_symbol).groupby(level=0).sum()
    return counts, cells.reindex(counts.columns).fillna(0).astype(int)


def build(counts: pd.DataFrame, cells: pd.Series, min_cells: int = 30, min_donors: int = 1,
          exclude_donors: set[str] = frozenset(), types: dict[str, str] | None = None) -> Reference:
    """Reference from pseudobulk columns named ``donor|cell type``.

    types       optional map from the atlas's cell type to a coarser name (unmapped types are dropped)
    """
    donor = pd.Series([c.split("|", 1)[0] for c in counts.columns], index=counts.columns)
    ctype = pd.Series([c.split("|", 1)[1] for c in counts.columns], index=counts.columns)
    if types is not None:
        ctype = ctype.map(types)
    keep = ~donor.isin(exclude_donors) & ctype.notna() & (cells >= 1)
    counts, cells, donor, ctype = counts.loc[:, keep], cells[keep], donor[keep], ctype[keep]
    # merge columns that now share donor and type
    key = donor + "|" + ctype
    counts = counts.T.groupby(key.to_numpy()).sum().T
    cells = cells.groupby(key.to_numpy()).sum()
    donor = pd.Series([c.split("|", 1)[0] for c in counts.columns], index=counts.columns)
    ctype = pd.Series([c.split("|", 1)[1] for c in counts.columns], index=counts.columns)
    ok = cells.reindex(counts.columns) >= min_cells
    profiles, content, n_cells, n_donors = {}, {}, {}, {}
    for t in sorted(set(ctype[ok])):
        cols = [c for c in counts.columns if ctype[c] == t and ok[c]]
        if len(set(donor[cols])) < min_donors:
            continue
        cpm = counts[cols] / counts[cols].sum() * 1e6
        profiles[t] = cpm.mean(axis=1)
        content[t] = float((counts[cols].sum() / cells[cols]).mean())
        n_cells[t] = int(cells[cols].sum())
        n_donors[t] = len(set(donor[cols]))
    if not profiles:
        raise ValueError("no cell type passes min_cells and min_donors")
    content = pd.Series(content)
    return Reference(profiles=pd.DataFrame(profiles), content=content / content.median(),
                     cells=pd.Series(n_cells), donors=pd.Series(n_donors))


def deconvolve_bulk(counts: pd.DataFrame, reference: Reference, per_type: int = 200,
                    use_content: bool = False) -> pd.DataFrame:
    """Libraries x cell types, as shares of RNA, or of cells with ``use_content=True``.

    Shares of RNA are the better-determined quantity: in held-out Tabula Sapiens donors their mean absolute error
    was 2.6-5.8 points, against 7-10 points for cell shares, because mRNA per cell estimated from single-cell UMIs
    varies between donors and capture conditions.

    counts: genes x libraries, raw read counts (or CPM; only ratios within a library matter for the fit, but counts
    keep the Poisson weights honest).
    """
    counts = counts.rename(index=_genes.current_symbol).groupby(level=0).sum()
    ref = reference.profiles
    chosen = [g for g in markers(ref, per_type) if g in counts.index]
    if len(chosen) < 2 * ref.shape[1]:
        raise ValueError(f"only {len(chosen)} marker genes are measured; check that the input uses gene symbols "
                         "or Ensembl IDs of the same species")
    Y = counts.loc[chosen].to_numpy(dtype=float)
    W = fit_rna_shares(Y, ref.loc[chosen].to_numpy(dtype=float), n_iter=2000, tol=1e-9)
    if use_content:
        W = W / reference.content.reindex(ref.columns).to_numpy()
        W = W / W.sum(axis=1, keepdims=True)
    return pd.DataFrame(W, index=counts.columns, columns=ref.columns)


def held_out_check(counts: pd.DataFrame, cells: pd.Series, types: dict[str, str] | None = None,
                   min_cells: int = 30, per_type: int = 200, share: str = "rna") -> pd.DataFrame:
    """Leave each donor out: fit its pseudobulk mixture against a reference built from the others.

    share is "rna" (truth: the donor's reads per type) or "cells" (truth: its cell counts).
    Returns long rows (donor, cell type, true fraction, estimate). Types the held-out donor has but the
    reference lacks count as missed.
    """
    donors = sorted({c.split("|", 1)[0] for c in counts.columns})
    rows = []
    for d in donors:
        ref = build(counts, cells, min_cells=min_cells, exclude_donors={d},
                    types=types)
        mine = [c for c in counts.columns if c.split("|", 1)[0] == d]
        tmap = {c: (types.get(c.split("|", 1)[1]) if types else c.split("|", 1)[1]) for c in mine}
        mine = [c for c in mine if tmap[c] is not None]
        if not mine:
            continue
        bulk = counts[mine].sum(axis=1).to_frame(d)
        amount = counts[mine].sum() if share == "rna" else cells[mine]
        truth = amount.groupby([tmap[c] for c in mine]).sum()
        truth = truth / truth.sum()
        est = deconvolve_bulk(bulk, ref, per_type=per_type, use_content=share == "cells").loc[d]
        for t in sorted(set(truth.index) | set(est.index)):
            rows.append((d, t, float(truth.get(t, 0.0)), float(est.get(t, np.nan))))
    return pd.DataFrame(rows, columns=["donor", "cell_type", "truth", "estimate"])


META = ["__content__", "__cells__", "__donors__", "__rmse__"]


def save(reference: Reference, path) -> None:
    """One CSV: genes x types, with rows __content__, __cells__, __donors__ and __rmse__ first."""
    rmse = reference.rmse if reference.rmse is not None else pd.Series(np.nan, index=reference.profiles.columns)
    meta = pd.DataFrame([reference.content, reference.cells, reference.donors, rmse], index=META)
    pd.concat([meta[reference.profiles.columns], reference.profiles]).to_csv(path, float_format="%.5g")


def load(path) -> Reference:
    t = pd.read_csv(path, index_col=0, compression="gzip" if str(getattr(path, "name", path)).endswith(".gz")
                    else "infer")
    return Reference(profiles=t.drop(index=[m for m in META if m in t.index]),
                     content=t.loc["__content__"], cells=t.loc["__cells__"].astype(int),
                     donors=t.loc["__donors__"].astype(int),
                     rmse=t.loc["__rmse__"] if "__rmse__" in t.index else None)


def _shipped() -> tuple[str, ...]:
    from .model import DATA

    folder = DATA / "tissue"
    return tuple(sorted(p.name[:-7] for p in folder.iterdir() if p.name.endswith(".csv.gz")))


ORGANS: tuple[str, ...] = _shipped()


def organ(name: str) -> Reference:
    """A reference shipped with ALBRECHT (see :data:`ORGANS`)."""
    from .model import DATA

    if name not in ORGANS:
        raise ValueError(f"no shipped reference for {name!r}; shipped: {', '.join(ORGANS) or 'none yet'}")
    with (DATA / "tissue" / f"{name}.csv.gz").open("rb") as fh:
        return load(fh)


MIN_DONORS_FOR_ERROR = 3


def calibrate(reference: Reference, check: pd.DataFrame) -> Reference:
    """Attach held-out RMSE per type from :func:`held_out_check` (types seen in fewer than
    ``MIN_DONORS_FOR_ERROR`` held-out donors get NaN)."""
    c = check.dropna(subset=["estimate"])
    err = (c["estimate"] - c["truth"]) ** 2
    rmse = np.sqrt(err.groupby(c["cell_type"]).mean())
    seen = c[c["truth"] > 0].groupby("cell_type")["donor"].nunique()
    rmse[seen.reindex(rmse.index).fillna(0) < MIN_DONORS_FOR_ERROR] = np.nan
    reference.rmse = rmse.reindex(reference.profiles.columns)
    return reference


def intervals(fit: pd.DataFrame, reference: Reference, level: float = 0.9) -> pd.DataFrame:
    """Long table: library, cell type, estimate, lower, upper, interval ("held-out" or "unvalidated").

    Bounds are the estimate plus or minus z times the type's held-out-donor RMSE. That error was measured on
    pseudobulk mixtures from the reference's own technology; on real bulk RNA-seq it will be larger.
    """
    from scipy.stats import norm

    z = norm.ppf(0.5 + level / 2)
    rmse = reference.rmse if reference.rmse is not None else pd.Series(np.nan, index=fit.columns)
    rows = []
    for lib, row in fit.iterrows():
        for t, est in row.items():
            r = rmse.get(t, np.nan)
            if np.isfinite(r):
                rows.append((lib, t, est, max(0.0, est - z * r), min(1.0, est + z * r), "held-out"))
            else:
                rows.append((lib, t, est, np.nan, np.nan, "unvalidated"))
    return pd.DataFrame(rows, columns=["library", "cell_type", "estimate", "lower", "upper", "interval"])
