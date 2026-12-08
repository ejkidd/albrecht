"""Reading expression tables and bringing them to counts per million."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

UNITS = ("auto", "counts", "cpm")
_ENSEMBL = re.compile(r"^ENS[A-Z]*G\d{6,}")


def read_expression(path: str | Path) -> pd.DataFrame:
    """A genes x libraries table: first column gene symbols, one column per library.

    Comma-separated unless the name ends in .tsv or .txt (optionally .gz).
    """
    path = Path(path)
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    sep = "\t" if suffixes and suffixes[-1] in (".tsv", ".txt", ".tab") else ","
    df = pd.read_csv(path, sep=sep, index_col=0)
    df.index = df.index.astype(str).str.strip()
    return df


def _check_symbols(index: pd.Index) -> None:
    hits = sum(bool(_ENSEMBL.match(g)) for g in index[:500])
    if hits > 0.5 * min(len(index), 500):
        raise ValueError("genes look like Ensembl IDs; to_cpm needs HGNC gene symbols as the row names. "
                         "albrecht.load() maps Ensembl IDs to symbols.")


def detect_units(df: pd.DataFrame) -> str:
    X = df.to_numpy(dtype=float)
    finite = X[np.isfinite(X)]
    if finite.size and np.all(finite == np.round(finite)):
        return "counts"
    sums = np.nansum(X, axis=0)
    if np.all(np.abs(sums - 1e6) <= 1e3):
        return "cpm"
    raise ValueError("cannot tell whether the table holds counts or CPM: values are not integers and libraries do "
                     "not sum to one million; pass units='counts' or units='cpm'")


def to_cpm(df: pd.DataFrame, units: str = "auto") -> tuple[pd.DataFrame, str]:
    """(cpm, units the table was read as). Counts are scaled by each library's total over all rows."""
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}")
    _check_symbols(df.index)
    df = df.apply(pd.to_numeric, errors="raise")
    if units == "auto":
        units = detect_units(df)
    if units == "cpm":
        return df, units
    totals = df.sum(axis=0)
    if (totals <= 0).any():
        raise ValueError(f"libraries with no reads: {list(totals.index[totals <= 0])}")
    return df / totals * 1e6, units
