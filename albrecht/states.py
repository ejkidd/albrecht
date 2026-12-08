"""Immune-state scores and sample checks, one library at a time.

**Scores** average, over a gene set, each gene's log2(CPM + 1) standardised against the whole-blood training
cohort's mean and standard deviation (frozen in the model). A score of 0 is the training cohort's average and 2 is
two standard deviations above it, whatever else is in the file. Gene sets are short, published and specific:

=================  ========================================================================================
interferon_type1   IFI27, IFI44L, IFIT1, ISG15, RSAD2, SIGLEC1: the six-gene interferon score (Rice et al.,
                   Lancet Neurol 2013), used for type I interferonopathies and SLE.
interferon_gamma   GBP1, GBP5, STAT1, CXCL10, IRF1: interferon-gamma response.
granule_proteins   LTF, LCN2, CAMP, MMP8, CEACAM8, DEFA4, OLFM4, BPI, CRISP3: secondary/tertiary granule
                   transcripts made by immature neutrophils; high in emergency granulopoiesis (sepsis, G-CSF).
acute_inflammation CD177, MMP8, HP, ARG1, OLFM4, FCGR1A, ANXA3: neutrophil activation in sepsis and trauma.
plasmablast        JCHAIN, TXNDC5, MZB1, TNFRSF17, IGHG1: antibody-secreting cells (vaccination, infection,
                   active autoimmunity).
proliferation      TOP2A, CDK1, CCNB1, TYMS: cycling cells (activated lymphocytes, blasts).
platelet           PPBP, PF4, ITGA2B, GP9, TUBB1, CLU, GNG11: platelet transcripts, from platelets left in the
                   sample or platelet-leukocyte aggregates.
erythroid          HBB, HBA1, HBA2, ALAS2, CA1, SLC4A1, AHSP, HBD: reticulocyte transcripts; depends on whether
                   globin was depleted, so compare libraries made the same way.
=================  ========================================================================================

Composition drives several scores (interferon genes are high in monocytes and pDC; granule genes in neutrophils),
so read a score next to the fractions, and compare like with like.

**Checks** use absolute expression and need no reference: the share of CPM from globin, mitochondrial and ribosomal
protein transcripts, and the sex the library's XIST and Y-chromosome genes indicate.
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .model import heads

GENE_SETS: dict[str, list[str]] = {
    "interferon_type1": ["IFI27", "IFI44L", "IFIT1", "ISG15", "RSAD2", "SIGLEC1"],
    "interferon_gamma": ["GBP1", "GBP5", "STAT1", "CXCL10", "IRF1"],
    "granule_proteins": ["LTF", "LCN2", "CAMP", "MMP8", "CEACAM8", "DEFA4", "OLFM4", "BPI", "CRISP3"],
    "acute_inflammation": ["CD177", "MMP8", "HP", "ARG1", "OLFM4", "FCGR1A", "ANXA3"],
    "plasmablast": ["JCHAIN", "TXNDC5", "MZB1", "TNFRSF17", "IGHG1"],
    "proliferation": ["TOP2A", "CDK1", "CCNB1", "TYMS"],
    "platelet": ["PPBP", "PF4", "ITGA2B", "GP9", "TUBB1", "CLU", "GNG11"],
    "erythroid": ["HBB", "HBA1", "HBA2", "ALAS2", "CA1", "SLC4A1", "AHSP", "HBD"],
}

GLOBIN = ["HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ", "HBE1"]
Y_GENES = ["RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "USP9Y", "ZFY"]
# CPM thresholds for the sex call, set well apart from both groups in whole blood
XIST_FEMALE = 5.0
Y_MALE = 5.0
GLOBIN_HIGH = 0.30  # share of CPM above which globin was likely not depleted
MITO_HIGH = 0.20


@cache
def reference() -> pd.DataFrame:
    """Training-cohort mean and SD of log2(CPM + 1) per gene, from the standardised ridge heads.

    The head with the most genes is taken first; others fill genes it lacks.
    """
    h = heads()
    every = h.neutrophils_lymphocytes + h.monocytes + [x for v in h.populations.values() for x in v]
    usable = [x for x in every if x.transform == "log2" and x.scaling == "z"]
    usable.sort(key=lambda x: -len(x.genes))
    ref: dict[str, tuple[float, float]] = {}
    for head in usable:
        for g, c, s in zip(head.genes, head.center, head.scale):
            if s > 1e-9 and g not in ref:
                ref[g] = (float(c), float(s))
    return pd.DataFrame.from_dict(ref, orient="index", columns=["mean", "sd"])


def scores(cpm: pd.DataFrame, gene_sets: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores, genes used): libraries x gene sets. A set needs at least half its genes measured."""
    gene_sets = gene_sets or GENE_SETS
    ref = reference()
    out, used = {}, {}
    for name, members in gene_sets.items():
        genes = [g for g in members if g in ref.index and g in cpm.index]
        used[name] = len(genes)
        if len(genes) < max(1, len(members) / 2):
            out[name] = pd.Series(np.nan, index=cpm.columns)
            continue
        L = np.log2(cpm.loc[genes].astype(float) + 1.0)
        Z = L.sub(ref.loc[genes, "mean"], axis=0).div(ref.loc[genes, "sd"], axis=0)
        out[name] = Z.mean(axis=0, skipna=True)
    table = pd.DataFrame(out)
    table.index.name = None
    return table, pd.DataFrame({"genes_used": used, "genes_in_set": {k: len(v) for k, v in gene_sets.items()}})


def _share(cpm: pd.DataFrame, mask) -> pd.Series:
    return cpm.loc[mask].sum(axis=0, min_count=1).fillna(0.0) / 1e6


def checks(cpm: pd.DataFrame) -> pd.DataFrame:
    """Per library: globin, mitochondrial and ribosomal shares, XIST and Y-gene CPM, sex call, and flags."""
    idx = cpm.index.astype(str)
    out = pd.DataFrame(index=cpm.columns)
    out["globin_share"] = _share(cpm, idx.isin(GLOBIN))
    out["mito_share"] = _share(cpm, idx.str.startswith("MT-"))
    out["ribosomal_share"] = _share(cpm, idx.str.match(r"^RP[SL]\d+[AXYL]?\d*$"))
    xist = cpm.loc["XIST"] if "XIST" in cpm.index else pd.Series(np.nan, index=cpm.columns)
    ys = [g for g in Y_GENES if g in cpm.index]
    y = cpm.loc[ys].sum(axis=0, min_count=1) if ys else pd.Series(np.nan, index=cpm.columns)
    out["xist_cpm"] = xist.astype(float)
    out["y_genes_cpm"] = y.astype(float)

    def call(x, yv):
        if np.isnan(x) or np.isnan(yv):
            return "unknown"
        female, male = x >= XIST_FEMALE, yv >= Y_MALE
        if female and not male:
            return "female"
        if male and not female:
            return "male"
        return "ambiguous"

    out["sex"] = [call(a, b) for a, b in zip(out["xist_cpm"], out["y_genes_cpm"])]
    flags = []
    for lib, row in out.iterrows():
        f = []
        if row["globin_share"] > GLOBIN_HIGH:
            f.append("globin not depleted")
        if row["mito_share"] > MITO_HIGH:
            f.append("high mitochondrial share")
        if row["sex"] == "ambiguous":
            f.append("XIST and Y genes both present or both absent (mixed sample, or a sex-chromosome variant)")
        flags.append("; ".join(f))
    out["flags"] = flags
    return out


def describe() -> dict[str, object]:
    return {
        "scores": {k: v for k, v in GENE_SETS.items()},
        "scale": "Mean z-score of the set's genes against the whole-blood training cohort: 0 is the cohort "
                 "average, 2 is two SD above it. Independent of the other libraries in the file.",
        "checks": {"globin_share": f"share of CPM from globin genes; above {GLOBIN_HIGH} suggests no globin "
                                   "depletion", "mito_share": f"share from MT- genes; above {MITO_HIGH} "
                                                               "suggests degraded RNA",
                   "sex": f"female if XIST >= {XIST_FEMALE} CPM and Y genes < {Y_MALE} CPM, male the other way "
                          "round, otherwise ambiguous"},
    }
