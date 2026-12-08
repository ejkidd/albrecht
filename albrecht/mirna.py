"""Leukocyte composition from whole-blood small RNA-seq (miRNA).

Status: experimental. Read the caveat below before using leukocyte fractions.

**Caveat, from the bundled reference.** Fitted to the 52 whole-blood libraries of miR-Blood itself, red cells,
platelets and plasma take about 96% of the miRNA signal, and the leukocyte split that remains depends strongly on
which marker miRNAs are used (neutrophils anywhere from 2% to 42% of leukocytes across reasonable settings, against
about 60% expected). Leukocyte miRNA profiles are too similar, and too small a share of whole-blood miRNA, for a
reliable split. :func:`summarise` therefore reports only what is stable: each component's share of the signal and
a myeloid:lymphoid index, log2 of miR-223-3p over miR-150-5p (miR-223 is myeloid and platelet, miR-150 lymphoid).
Leukocyte fractions from :func:`deconvolve_mirna` are for method development, not for results.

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

NON_LEUKOCYTE = ("Erythrocyte", "Thrombocyte", "Plasma")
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


def default_reference() -> pd.DataFrame:
    """miRNA x blood components, reads per million miRNA reads, from miR-Blood (GSE225872, CC BY 4.0).

    Median over donors of the sorted samples that passed the authors' purity and t-SNE filters: B, CD4T, CD8T, NK,
    Monocyte, Neutrophil, Eosinophil, Basophil, Erythrocyte, Thrombocyte and Plasma (cell-free). Juzenas et al. and
    the miR-Blood authors (Rahman et al., Sci Data 2024) should be cited when it is used.
    """
    from .model import DATA

    with (DATA / "mirna_blood_profiles.csv.gz").open("rb") as fh:
        return pd.read_csv(fh, index_col=0, compression="gzip")


def deconvolve_mirna(counts: pd.DataFrame, reference: pd.DataFrame | None = None, content: pd.Series | None = None,
                     per_type: int = 15) -> tuple[pd.DataFrame, dict]:
    """(libraries x reference types, details). Each library is fitted on its own.

    With the default reference, red cells, platelets and plasma are fitted as components; the leukocyte columns are
    then rescaled to sum to 1 and ``non_leukocyte_signal`` gives the share of miRNA signal they took.
    """
    if reference is None:
        reference = default_reference()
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
    other = [c for c in out.columns if c in NON_LEUKOCYTE]
    if other:
        signal = pd.DataFrame(W, index=rpm.columns, columns=ref.columns)
        leuk = out.drop(columns=other)
        out = leuk.div(leuk.sum(axis=1).replace(0, np.nan), axis=0)
        out["non_leukocyte_signal"] = signal[other].sum(axis=1)
    details = {"markers_used": len(chosen), "erythroid_excluded": excluded,
               "erythroid_share": {lib: round(float(counts.reindex(ERYTHROID).fillna(0)[lib].sum() /
                                                    counts[lib].sum()), 4) for lib in counts.columns}}
    return out, details


def summarise(counts: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per library: share of miRNA signal from leukocytes, red cells, platelets and plasma, the erythroid miRNA
    share, and the myeloid:lymphoid index. Platelets also carry miR-223, so compare the index between libraries with
    similar platelet share."""
    if reference is None:
        reference = default_reference()
    ref = reference.copy()
    ref.index = [clean_name(i) for i in ref.index]
    ref = ref.groupby(level=0).sum()
    table = harmonise(counts, ref.index)
    rpm = to_rpm(table)
    chosen = [m for m in markers(ref, 15) if m in rpm.index]
    S = ref.loc[chosen].to_numpy(dtype=float)
    w = 1.0 / np.sqrt(S.mean(axis=1) + 1.0)
    W = pd.DataFrame([huber_nnls(rpm.loc[chosen, lib].to_numpy(dtype=float), S, w) for lib in rpm.columns],
                     index=rpm.columns, columns=ref.columns)
    out = pd.DataFrame(index=rpm.columns)
    other = [c for c in W.columns if c in NON_LEUKOCYTE]
    out["leukocyte_signal"] = W.drop(columns=other).sum(axis=1)
    for c in other:
        out[f"{c.lower()}_signal"] = W[c]
    out["erythroid_mirna_share"] = rpm.reindex(ERYTHROID).fillna(0).sum(axis=0) / 1e6
    get = lambda m: rpm.loc[m] if m in rpm.index else pd.Series(0.0, index=rpm.columns)
    out["myeloid_lymphoid_index"] = np.log2((get("miR-223-3p") + 1) / (get("miR-150-5p") + 1))
    return out
