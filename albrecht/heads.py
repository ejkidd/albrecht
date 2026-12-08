"""Leukocyte fractions from the ridge heads.

Each library is transformed on its own and compared against reference statistics frozen at training time, so a
library's estimate never depends on the other libraries passed alongside it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .model import Head, heads

MAJOR = ["Neutrophils", "Lymphocytes", "Monocytes"]


def _features(head: Head, X: np.ndarray) -> np.ndarray:
    if head.transform == "log2":
        L = np.log2(X + 1.0)
    else:  # centred log ratio
        L = np.log(X + 0.5)
        L = L - np.nanmean(L, axis=1, keepdims=True)
    # a gene the library lacks takes the reference value, so its feature is zero
    L = np.where(np.isfinite(L), L, head.center[None, :])
    if head.scaling == "none":
        return L
    G = L - head.center
    if head.scaling == "z":
        ok = head.scale > 1e-9
        G[:, ok] /= head.scale[ok]
        G[:, ~ok] = 0.0
    return G


def apply(head: Head, cpm: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Fractions for every library in `cpm`, and the number of the head's genes each library was missing."""
    X = cpm.reindex(head.genes).to_numpy(dtype=float).T
    missing = (~np.isfinite(X)).sum(axis=1)
    Z = _features(head, X) @ head.beta + head.intercept
    if head.link == "logit":
        P = expit(Z)
    else:
        P = np.clip(Z, 0.0, None) ** 2
    P = np.clip(P, 0.0, 1.0)
    return pd.DataFrame(P, index=cpm.columns, columns=head.outputs), missing


def predict(cpm: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """All leukocyte populations, each as a fraction of all leukocytes, plus genes filled per library."""
    model = heads()
    cache: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}

    def run(head):
        if id(head) not in cache:
            cache[id(head)] = apply(head, cpm)
        return cache[id(head)]

    nl = [run(h)[0] for h in model.neutrophils_lymphocytes]
    mono = [run(h)[0] for h in model.monocytes]
    out = (sum(nl) / len(nl))[MAJOR]
    out["Monocytes"] = (sum(mono) / len(mono))["Monocytes"]
    for pop, members in model.populations.items():
        out[pop] = np.mean([run(h)[0][pop].to_numpy() for h in members], axis=0)
    missing = np.max([m for _, m in cache.values()], axis=0)
    return out, pd.Series(missing, index=cpm.columns, name="genes_filled")
