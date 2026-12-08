"""Leukocyte composition from whole-blood small RNA-seq (miRNA).

Status: experimental. The fit is reference-based and has not been compared with measured cell counts.

* **Input.** miRNA x libraries read counts, mature miRBase names (``hsa-miR-21-5p``), e.g. ``mature_counts`` from
  nf-core/smrnaseq, miRDeep2's ``miRNAs_expressed_all_samples`` or any table of the same shape.
* **Names.** The species prefix is dropped and arm-less names (``miR-21``) are matched to the reference's arm when
  only one arm is in the reference. Hairpin (``mir-``) rows are refused: count mature miRNAs.
* **Normalisation.** Reads per million miRNA reads. Small RNA libraries hold a variable share of other RNA (tRNA,
  YRNA, rRNA fragments), so a million over all small RNA would make composition depend on that share.
* **Red cells and platelets.** In whole blood most miRNA reads come from erythrocytes (miR-451a, miR-486-5p,
  miR-16-5p, miR-92a-3p) and platelets. They must be fitted as components (put them in the reference), or their
  miRNAs dropped, or they are credited to leukocytes. Without an erythrocyte column in the reference, the
  erythroid miRNAs below are excluded from the fit.
* **Fit.** Huber-reweighted non-negative least squares of log-free CPM on the reference's most specific miRNAs, the
  same robust fit the whole-blood mononuclear lineages use. Fractions are of miRNA *signal*; pass ``content``
  (relative miRNA per cell) to turn them into cell fractions.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .composition import huber_nnls

ERYTHROID = ["miR-451a", "miR-486-5p", "miR-486-3p", "miR-16-5p", "miR-92a-3p", "miR-144-3p", "miR-144-5p"]
_PREFIX = re.compile(r"^[a-z]{3}-")


def clean_name(name: str) -> str:
    n = _PREFIX.sub("", str(name).strip())
    if n.startswith("mir-"):
        raise ValueError(f"{name} is a hairpin (precursor) name; give mature miRNA counts")
    return n


def harmonise(table: pd.DataFrame, reference_names: pd.Index) -> pd.DataFrame:
    """Rename rows to the reference's mature names; sum rows that collapse together."""
    ref = set(reference_names)
    arms: dict[str, list[str]] = {}
    for r in ref:
        base = re.sub(r"-[35]p$", "", r)
        arms.setdefault(base, []).append(r)
    new = []
    for raw in table.index:
        n = clean_name(raw)
        if n not in ref and n in arms and len(arms[n]) == 1:
            n = arms[n][0]
        new.append(n)
    out = table.copy()
    out.index = new
    return out.groupby(level=0).sum()


def to_rpm(counts: pd.DataFrame) -> pd.DataFrame:
    totals = counts.sum(axis=0)
    if (totals <= 0).any():
        raise ValueError(f"libraries with no miRNA reads: {list(totals.index[totals <= 0])}")
    return counts / totals * 1e6


def markers(reference: pd.DataFrame, per_type: int = 15, min_rpm: float = 50.0) -> list[str]:
    ref = reference.clip(lower=0)
    spec = ref.div(ref.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    chosen: set[str] = set()
    for t in ref.columns:
        ok = ref[t] >= min_rpm
        chosen |= set(spec.loc[ok, t].sort_values(ascending=False).index[:per_type])
    return sorted(chosen)


def deconvolve_mirna(counts: pd.DataFrame, reference: pd.DataFrame, content: pd.Series | None = None,
                     per_type: int = 15) -> tuple[pd.DataFrame, dict]:
    """(libraries x reference types, details). Each library is fitted on its own."""
    reference = reference.copy()
    reference.index = [clean_name(i) for i in reference.index]
    reference = reference.groupby(level=0).sum()
    counts = harmonise(counts, reference.index)
    rpm = to_rpm(counts)
    has_rbc = any("eryth" in str(c).lower() or "rbc" in str(c).lower() for c in reference.columns)
    excluded = [] if has_rbc else [m for m in ERYTHROID if m in reference.index]
    ref = reference.drop(index=excluded)
    if excluded:
        # renormalise both sides over the miRNAs that remain
        rpm = to_rpm(counts.drop(index=[m for m in excluded if m in counts.index]))
        ref = ref / ref.sum(axis=0) * 1e6
    chosen = [m for m in markers(ref, per_type) if m in rpm.index]
    if len(chosen) < 2 * ref.shape[1]:
        raise ValueError(f"only {len(chosen)} marker miRNAs are measured; check the names (mature, miRBase)")
    S = ref.loc[chosen].to_numpy(dtype=float)
    w = 1.0 / np.sqrt(S.mean(axis=1) + 1.0)
    W = np.array([huber_nnls(rpm.loc[chosen, lib].to_numpy(dtype=float), S, w) for lib in rpm.columns])
    c = np.ones(ref.shape[1]) if content is None else content.reindex(ref.columns).fillna(1.0).to_numpy()
    cells = W / c
    cells = cells / cells.sum(axis=1, keepdims=True)
    out = pd.DataFrame(cells, index=rpm.columns, columns=ref.columns)
    details = {"markers_used": len(chosen), "erythroid_excluded": excluded,
               "erythroid_share": {lib: round(float(counts.reindex(ERYTHROID).fillna(0)[lib].sum() /
                                                    counts[lib].sum()), 4) for lib in counts.columns}}
    return out, details
