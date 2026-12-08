"""Whole-blood lineages (neutrophils and five mononuclear lineages) and sixteen mononuclear subsets.

Three estimates are combined:

* a coarse fit of the neutrophil share against sorted-cell and single-cell reference profiles, with a per-gene
  platform correction computed from a frozen training mean;
* a robust fit against 28 sorted-cell profiles restricted to markers that are stable between donors;
* gradient-boosted regressors trained on simulated single-cell mixtures; new libraries are standardised with
  frozen bulk RNA-seq statistics.

With cohort=True (batch mode) the platform correction and the standardisation come from the libraries passed in
instead of the frozen statistics, and the simulated mixtures are aligned to the cohort's marker covariance (CORAL).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor

from .model import Engine, engine

LINEAGES = ["B", "CD4T", "CD8T", "NK", "Mono"]
SUBSETS = ["B_naive", "B_memory", "CD4_naive", "CD4_memory", "Treg", "CD8_naive", "CD8_memory", "CD8_effector",
           "MAIT", "gdT", "NK_dim", "NK_bright", "Mono_classical", "Mono_nonclassical", "cDC", "pDC"]
SUBSET_LINEAGE = {"B": ["B_naive", "B_memory"], "CD4T": ["CD4_naive", "CD4_memory", "Treg"],
                  "CD8T": ["CD8_naive", "CD8_memory", "CD8_effector"], "NK": ["NK_dim", "NK_bright"],
                  "Mono": ["Mono_classical", "Mono_nonclassical"]}

# typical whole-blood composition, in the order of Engine.coarse_types
WHOLE_BLOOD = np.array([0.05, 0.15, 0.10, 0.06, 0.06, 0.05, 0.02, 0.60, 0.01])
MAJOR_TYPES = {"Neutrophils": ["Neutrophil"], "Lymphocytes": ["B", "CD4T", "CD8T", "Treg", "NK"],
               "Monocytes": ["Monocyte"]}
# share of the single-cell-corrected fit in the coarse estimate
SINGLE_CELL_SHARE = np.array([0.82, 0.70, 0.40])

_boosters: dict[tuple[str, ...], list] = {}


def huber_nnls(y, S, weights, delta=1.345, n_iter=10):
    """Non-negative fit of y on the columns of S with Huber reweighting of the residuals, as proportions."""
    A = S * weights[:, None]
    b = y * weights
    x, _ = nnls(A, b)
    for _ in range(n_iter):
        r = b - A @ x
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        u = np.abs(r) / scale
        sw = np.sqrt(np.where(u <= delta, 1.0, delta / np.maximum(u, 1e-9)))
        x_new, _ = nnls(A * sw[:, None], b * sw)
        converged = np.abs(x_new - x).max() < 1e-9
        x = x_new
        if converged:
            break
    total = x.sum()
    return x / total if total > 0 else np.full(len(x), 1.0 / len(x))


def _fit_each(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Huber fit of every column of Y (genes x libraries); rows of the result are libraries."""
    w = 1.0 / np.sqrt(S.mean(axis=1) + 1.0)
    return np.array([huber_nnls(Y[:, j], S, w) for j in range(Y.shape[1])])


def _major_shares(W: np.ndarray, types: list[str]) -> np.ndarray:
    agg = np.column_stack([W[:, [types.index(t) for t in members]].sum(axis=1) for members in MAJOR_TYPES.values()])
    total = agg.sum(axis=1, keepdims=True)
    return np.where(total > 0, agg / np.where(total > 0, total, 1.0), 1.0 / agg.shape[1])


def neutrophil_share(cpm: pd.DataFrame, e: Engine, cohort: bool = False) -> np.ndarray:
    keep = [i for i, g in enumerate(e.coarse_genes) if g in cpm.index]
    genes = [e.coarse_genes[i] for i in keep]
    Y = cpm.loc[genes].fillna(0.0).to_numpy(dtype=float)
    hybrid = e.coarse_hybrid[keep]
    implied = hybrid @ (WHOLE_BLOOD / WHOLE_BLOOD.sum())
    bulk_mean = cpm.loc[genes].mean(axis=1).to_numpy(dtype=float) if cohort else e.coarse_bulk_mean[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = bulk_mean / np.where(implied > 1e-9, implied, np.nan)
    factor = np.clip(np.where(np.isfinite(factor), factor, 1.0), 0.1, 10.0)
    corrected = _major_shares(_fit_each(Y, hybrid * factor[:, None]), e.coarse_types)
    sorted_only = _major_shares(_fit_each(Y, e.coarse_sorted[keep]), e.coarse_types)
    blended = SINGLE_CELL_SHARE * corrected + (1 - SINGLE_CELL_SHARE) * sorted_only
    return blended[:, 0]


def marker_lineages(cpm: pd.DataFrame, e: Engine) -> pd.DataFrame:
    keep = [i for i, g in enumerate(e.fine_genes) if g in cpm.index]
    Y = cpm.loc[[e.fine_genes[i] for i in keep]].fillna(0.0).to_numpy(dtype=float)
    W = _fit_each(Y, e.fine_profiles[keep])
    lineage = np.array(e.fine_lineage)
    return pd.DataFrame({p: W[:, lineage == p].sum(axis=1) for p in LINEAGES}, index=cpm.columns)


def _log_z(X):
    L = np.log1p(np.clip(X, 0, None))
    return (L - L.mean(axis=0)) / (L.std(axis=0) + 1e-9)


def _coral(source, target, eps=1e-3):
    """Recolour standardised source features to the covariance of the standardised target features."""
    d = source.shape[1]
    cs = np.cov(source, rowvar=False) + eps * np.eye(d)
    ct = np.cov(target, rowvar=False) + eps * np.eye(d)
    return source @ fractional_matrix_power(cs, -0.5).real @ fractional_matrix_power(ct, 0.5).real


def _train_boosters(e: Engine, idx: list[int], Z: np.ndarray | None = None) -> list:
    if Z is None:
        Z = _log_z(e.sup_train_x[:, idx])
    models = []
    for j in range(e.sup_train_y.shape[1]):
        y = e.sup_train_y[:, j]
        if y.std() < 1e-9:
            models.append(None)
            continue
        m = HistGradientBoostingRegressor(max_iter=250, max_depth=3, learning_rate=0.05, l2_regularization=1.0,
                                          random_state=0)
        models.append(m.fit(Z, y))
    return models


def subsets(cpm: pd.DataFrame, e: Engine, cohort: bool = False) -> pd.DataFrame:
    """Sixteen mononuclear subsets as fractions of mononuclear cells.

    The regressors are trained on the markers the input measures, once per distinct marker set. In cohort mode they
    are retrained for every call, on mixtures aligned to the cohort.
    """
    if cohort:
        idx = [i for i, g in enumerate(e.sup_genes) if g in cpm.index]
        X = cpm.reindex([e.sup_genes[i] for i in idx]).fillna(0.0).to_numpy(dtype=float).T
        Z = _log_z(X)
        models = _train_boosters(e, idx, _coral(_log_z(e.sup_train_x[:, idx]), Z))
    else:
        idx = [i for i, g in enumerate(e.sup_genes) if g in cpm.index and np.isfinite(e.sup_mu[i])]
        key = tuple(e.sup_genes[i] for i in idx)
        if key not in _boosters:
            _boosters[key] = _train_boosters(e, idx)
        models = _boosters[key]
        X = cpm.reindex(list(key)).fillna(0.0).to_numpy(dtype=float).T
        Z = (np.log1p(np.clip(X, 0, None)) - e.sup_mu[idx]) / (e.sup_sd[idx] + 1e-9)
    P = np.zeros((X.shape[0], len(e.sup_types)))
    for j, m in enumerate(models):
        if m is not None:
            P[:, j] = m.predict(Z)
    P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
    out = pd.DataFrame(P, index=cpm.columns, columns=e.sup_types)
    return out[[s for s in SUBSETS if s in out.columns]]


def predict(cpm: pd.DataFrame, cohort: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lineages, subsets): lineages are fractions of all leukocytes; subsets are fractions of mononuclear cells."""
    e = engine()
    neut = np.clip(neutrophil_share(cpm, e, cohort), 0.0, 1.0)
    markers = marker_lineages(cpm, e)
    fine = subsets(cpm, e, cohort)
    mono = pd.DataFrame(index=cpm.columns)
    for p in LINEAGES:
        from_subsets = fine[[s for s in SUBSET_LINEAGE[p] if s in fine.columns]].sum(axis=1)
        w = e.lineage_weights[p]
        mono[p] = w["single_cell"] * from_subsets.to_numpy() + w["sorted"] * markers[p].to_numpy()
    mono = mono.clip(lower=0.0)
    mono = mono.div(mono.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(LINEAGES))
    lineages = pd.DataFrame({"Neutrophil": neut}, index=cpm.columns)
    for p in LINEAGES:
        lineages[p] = mono[p].to_numpy() * (1 - neut)
    return lineages, fine
