"""Ligand-receptor communication potential between the leukocyte lineages of one library.

Status: experimental. Circulating leukocytes are not held in contact, so this ranks *potential* signalling
(which lineage is equipped to send a ligand and which to receive it), not observed communication.

Method, for each library on its own:

1. **Allocation.** A gene's bulk expression x_g is shared among lineages in proportion to f_t * c_t * E_t[g], where
   f_t is the lineage's estimated cell fraction, c_t its relative mRNA content per cell and E_t[g] the reference
   profile. The lineage's own expression of the gene in this library is then x_g * E_t[g] / sum_u(f_u c_u E_u[g]).
   This keeps the library's own level of every ligand and receptor (an interferon-driven rise in CXCL10 shows up),
   while the reference decides which lineage makes it. It is the expected value of the posterior allocation used by
   BayesPrism-style deconvolution, without the sampling.
2. **Interactions** come from CellPhoneDB v5.0.0 (curated ligand-receptor pairs, heteromeric complexes included).
   A complex is as expressed as its least expressed subunit. Ligand-receptor pairs between proteins only: small
   molecules represented by their biosynthetic enzymes are left out, and so are pairs whose ligand is a peptide of
   a mitochondrial rRNA (humanin, MT-RNR2), whose reads in bulk RNA-seq are rRNA, not ligand.
3. **Scores.** ``strength`` is the geometric mean of the sender's ligand and the receiver's receptor expression
   (zero when either is below ``min_expression``). ``potential`` multiplies it by the geometric mean of the two
   lineages' cell fractions, so abundant lineages weigh more.

CellPhoneDB data are downloaded on first use from the cellphonedb-data GitHub repository, tag v5.0.0, and cached;
they are not shipped with ALBRECHT. CellPhoneDB is developed by the Vento-Tormo and Teichmann groups (Garcia-Alonso
et al., 2023, arXiv:2311.04567); cite it when you use these scores.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

CPDB_VERSION = "v5.0.0"
CPDB_URL = "https://raw.githubusercontent.com/ventolab/cellphonedb-data/{tag}/data/{name}"
# sha256 of each table at tag v5.0.0, checked after download
CPDB_FILES = {
    "interaction_input.csv": "3cf0ceace45dcb42478f0e6a7be9a50104794eac68d731f7c82d4c13325175ab",
    "complex_input.csv": "c761b75f5438d5b23f9fefa5ddaac84acb127fe5dd72fe931d5c07d8a557b362",
    "gene_input.csv": "538fff62a77d9077e0307337552bed087817632da015c620f17666d088066623",
    "protein_input.csv": "322f277963ca2fc879c97660eb1409478603a3d2d7442c6606bce79a45f14ae2",
}
MIN_EXPRESSION = 1.0  # CPM within the lineage


def cache_dir() -> Path:
    root = os.environ.get("ALBRECHT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "albrecht")
    return Path(root) / f"cellphonedb-{CPDB_VERSION}"


def fetch_cellphonedb(directory: str | Path | None = None) -> Path:
    """The folder holding CellPhoneDB's input tables, downloading them on first use."""
    d = Path(directory) if directory else cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    for name, digest in CPDB_FILES.items():
        target = d / name
        if target.is_file() and target.stat().st_size > 0:
            continue
        if directory:
            raise FileNotFoundError(f"{target} is missing")
        url = CPDB_URL.format(tag=CPDB_VERSION, name=name)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        except OSError as exc:
            raise OSError(f"could not download CellPhoneDB {CPDB_VERSION} ({url}): {exc}. Download the four "
                          f"input tables from ventolab/cellphonedb-data yourself and pass their folder.") from exc
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError(f"{url} does not match the CellPhoneDB {CPDB_VERSION} release ALBRECHT was tested with")
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
    return d


@dataclass(frozen=True)
class Interaction:
    name: str
    ligand: tuple[str, ...]
    receptor: tuple[str, ...]
    pathway: str


@cache
def interactions(directory: str | None = None) -> tuple[Interaction, ...]:
    d = fetch_cellphonedb(directory)
    inter = pd.read_csv(d / "interaction_input.csv", dtype=str).fillna("")
    cplx = pd.read_csv(d / "complex_input.csv", dtype=str).fillna("")
    gene = pd.read_csv(d / "gene_input.csv", dtype=str).fillna("")
    prot = pd.read_csv(d / "protein_input.csv", dtype=str).fillna("")

    uni2gene: dict[str, str] = {}
    for u, s in zip(gene["uniprot"], gene["hgnc_symbol"]):
        if s and u not in uni2gene:
            uni2gene[u] = s
    receptor = {u: v.upper() == "TRUE" for u, v in zip(prot["uniprot"], prot["receptor"])}
    complexes: dict[str, tuple[tuple[str, ...], bool, bool]] = {}
    for _, row in cplx.iterrows():
        subunits = [row[f"uniprot_{i}"] for i in range(1, 6) if row.get(f"uniprot_{i}")]
        genes = tuple(uni2gene.get(u, "") for u in subunits)
        complexes[row["complex_name"]] = (genes, row["receptor"].upper() == "TRUE", row["other"].upper() == "TRUE")

    def partner(p: str) -> tuple[tuple[str, ...], bool, bool] | None:
        if p in complexes:
            return complexes[p]
        if p in uni2gene:
            return (uni2gene[p],), receptor.get(p, False), False
        return None

    out = []
    for _, row in inter.iterrows():
        if row["directionality"] != "Ligand-Receptor":
            continue
        a, b = partner(row["partner_a"]), partner(row["partner_b"])
        if a is None or b is None or a[2] or b[2] or "" in a[0] or "" in b[0]:
            continue
        if any(g.startswith("MT-") for g in a[0] + b[0]):
            continue  # humanin and other peptides of mitochondrial rRNA: bulk MT-RNR reads are not ligand
        # orient: the receptor side is the partner flagged as a receptor; CellPhoneDB lists the ligand first
        # otherwise
        if a[1] and not b[1]:
            a, b = b, a
        name = row["interactors"] or f"{'+'.join(a[0])}-{'+'.join(b[0])}"
        out.append(Interaction(name=name, ligand=a[0], receptor=b[0], pathway=row["classification"] or "unclassified"))
    return tuple(out)


def allocate(cpm: pd.Series, fractions: pd.Series, profiles: pd.DataFrame,
             content: pd.Series | None = None) -> pd.DataFrame:
    """Genes x lineages: the library's expression of each gene attributed to each lineage, as CPM within it."""
    genes = profiles.index.intersection(cpm.index)
    E = profiles.loc[genes, fractions.index].to_numpy(dtype=float)
    c = np.ones(len(fractions)) if content is None else content.reindex(fractions.index).fillna(1.0).to_numpy()
    w = fractions.to_numpy(dtype=float) * c
    denom = E @ w
    x = cpm.loc[genes].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.where(denom[:, None] > 0, x[:, None] * E / denom[:, None], 0.0)
    own = np.nan_to_num(own)
    return pd.DataFrame(own, index=genes, columns=fractions.index)


def score_library(own: pd.DataFrame, fractions: pd.Series, db: tuple[Interaction, ...],
                  min_expression: float = MIN_EXPRESSION) -> pd.DataFrame:
    types = list(own.columns)
    rows = []
    for it in db:
        if not all(g in own.index for g in it.ligand + it.receptor):
            continue
        lig = own.loc[list(it.ligand)].min(axis=0).to_numpy()
        rec = own.loc[list(it.receptor)].min(axis=0).to_numpy()
        for i, s in enumerate(types):
            if lig[i] < min_expression:
                continue
            for j, r in enumerate(types):
                if rec[j] < min_expression:
                    continue
                strength = float(np.sqrt(lig[i] * rec[j]))
                potential = strength * float(np.sqrt(fractions.iloc[i] * fractions.iloc[j]))
                rows.append((it.name, it.pathway, s, r, lig[i], rec[j], strength, potential))
    return pd.DataFrame(rows, columns=["interaction", "pathway", "sender", "receiver", "ligand_cpm",
                                       "receptor_cpm", "strength", "potential"])


def default_profiles() -> pd.DataFrame:
    """Lineage reference shipped with ALBRECHT: Monaco et al. 2019 (GSE107011) sorted-cell TPM, median over donors.

    CD4T is 92% conventional CD4 and 8% Treg, close to their ratio in blood. Ratios between lineages, which are all
    the allocation uses, do not depend on gene length, so TPM serves as well as CPM here.
    """
    from .model import DATA

    with (DATA / "lineage_profiles.csv.gz").open("rb") as fh:
        return pd.read_csv(fh, index_col=0, compression="gzip")


def communication(cpm: pd.DataFrame, fractions: pd.DataFrame, profiles: pd.DataFrame | None = None,
                  content: pd.Series | None = None, min_expression: float = MIN_EXPRESSION,
                  database: str | Path | None = None) -> pd.DataFrame:
    """Long table: library, interaction, pathway, sender, receiver, ligand and receptor CPM, strength, potential.

    cpm        genes x libraries (linear CPM)
    fractions  libraries x lineages, cell fractions (e.g. ``deconvolve(cpm).lineages``)
    profiles   genes x lineages, reference expression (CPM) with the same lineage names; default: Monaco lineages
    content    relative mRNA per cell for each lineage (defaults to equal)
    """
    if profiles is None:
        profiles = default_profiles()
    missing = [t for t in fractions.columns if t not in profiles.columns]
    if missing:
        raise ValueError(f"reference profiles lack lineages {missing}")
    db = interactions(str(database) if database else None)
    out = []
    for lib in cpm.columns:
        f = fractions.loc[lib]
        own = allocate(cpm[lib], f, profiles, content)
        table = score_library(own, f, db, min_expression)
        table.insert(0, "library", lib)
        out.append(table)
    return pd.concat(out, ignore_index=True).sort_values(["library", "potential"], ascending=[True, False])


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Sender x receiver total potential per library (long)."""
    return table.groupby(["library", "sender", "receiver"], as_index=False)["potential"].sum()
