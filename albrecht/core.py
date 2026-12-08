from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import composition, heads


@dataclass
class Result:
    """Estimated composition of each library.

    leukocytes   fractions of all leukocytes: neutrophils, lymphocytes, monocytes, eosinophils, basophils and 22
                 lymphocyte and monocyte subsets. Each population is estimated on its own, so rows do not sum to 1.
    lineages     neutrophils and five mononuclear lineages, fractions of all leukocytes; rows sum to 1.
    subsets      sixteen mononuclear subsets, fractions of mononuclear cells; rows sum to 1. A subset near zero
                 can come out slightly negative (a few thousandths).
    genes_filled per library, the most model genes it was missing (filled with the reference value).
    """

    leukocytes: pd.DataFrame
    lineages: pd.DataFrame
    subsets: pd.DataFrame
    genes_filled: pd.Series

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"leukocytes": self.leukocytes, "lineages": self.lineages, "subsets": self.subsets}


def check_cpm(cpm: pd.DataFrame) -> None:
    if not isinstance(cpm, pd.DataFrame):
        raise TypeError("expected a pandas DataFrame of genes x libraries")
    if cpm.shape[1] == 0:
        raise ValueError("no libraries")
    if cpm.index.duplicated().any():
        dupes = cpm.index[cpm.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"duplicate gene symbols, e.g. {dupes}; aggregate them before deconvolving")
    if cpm.columns.duplicated().any():
        raise ValueError("duplicate library names")
    X = cpm.to_numpy(dtype=float)
    finite = X[np.isfinite(X)]
    if finite.size and finite.min() < 0:
        raise ValueError("negative expression values; ALBRECHT expects linear CPM")
    if (np.nansum(X, axis=0) > 1e6 * 1.001).any():
        raise ValueError("a library sums to more than one million; pass CPM computed over all genes, not counts")


def deconvolve(cpm: pd.DataFrame) -> Result:
    """Leukocyte composition of whole-blood bulk RNA-seq.

    cpm: genes x libraries, linear counts per million computed over all genes, HGNC symbols as the index.
    Each library is estimated from its own expression only.
    """
    check_cpm(cpm)
    cpm = cpm.astype(float)
    cpm.columns = cpm.columns.astype(str)
    leukocytes, filled = heads.predict(cpm)
    lineages, subsets = composition.predict(cpm)
    return Result(leukocytes=leukocytes, lineages=lineages, subsets=subsets, genes_filled=filled)
