"""Batch mode: neutrophil, lymphocyte and monocyte fractions for a cohort of libraries processed together.

The single-sample heads estimate each library from its own expression. Batch mode instead normalises every gene
within the cohort and refits a ridge model on five public training cohorts each time it runs, so the model sees the
same within-cohort scale for the training data and the cohort being estimated. The cohort's level (its mean
fraction) is taken from the composition engine run in cohort mode; batch mode supplies the variation between
libraries around that level.

Two heads are fitted. The neutrophil/lymphocyte head averages two ridge models trained on the four RNA-seq cohorts
with measured blood counts. The monocyte head is one ridge model trained on those four plus an Affymetrix whole-blood
cohort (ECLIPSE, GSE324136), which only ever sits on the training side of the penalty search.

The training data (about 210 MB) is not part of the package. It is downloaded once from the project's GitHub release
and checked against its SHA-256 before use. Set ALBRECHT_BATCH_DATA to the path of a copy you already have, or
ALBRECHT_CACHE to choose where the download is kept (default ~/.cache/albrecht).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.utils.extmath import randomized_svd

from . import composition
from .model import DATA

MIN_LIBRARIES = 10
POPS = ["Neutrophils", "Lymphocytes", "Monocytes"]
LYMPHOID = ["B", "CD4T", "CD8T", "NK"]
LAMS = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]
COUPLE_W = (1.0, 0.85, 0.7, 0.55, 0.4)


@cache
def description() -> dict:
    return json.loads((DATA / "batch.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------- training data
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def training_file() -> Path:
    """Path to the verified training file, downloading it on first use."""
    info = description()["training_file"]
    given = os.environ.get("ALBRECHT_BATCH_DATA")
    if given:
        path = Path(given)
        if not path.is_file():
            raise FileNotFoundError(f"ALBRECHT_BATCH_DATA points to {path}, which is not a file")
        if _sha256(path) != info["sha256"]:
            raise ValueError(f"{path} is not the batch training file (SHA-256 mismatch)")
        return path
    folder = Path(os.environ.get("ALBRECHT_CACHE") or Path.home() / ".cache" / "albrecht")
    path = folder / info["name"]
    if path.is_file():
        if _sha256(path) == info["sha256"]:
            return path
        raise ValueError(f"{path} does not match the expected SHA-256; delete it and run again to download a fresh copy")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"albrecht: downloading the batch training data ({info['bytes'] / 1e6:.0f} MB) to {path}", flush=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(info["url"], timeout=60) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        got = _sha256(Path(tmp))
        if got != info["sha256"]:
            raise ValueError(f"downloaded file has SHA-256 {got}, expected {info['sha256']}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


class Cohort:
    def __init__(self, name: str, expr: pd.DataFrame, truth: np.ndarray, extra: bool):
        self.name, self.expr, self.truth, self.extra = name, expr, truth, extra


@cache
def training_cohorts() -> tuple[Cohort, ...]:
    d = description()
    z = np.load(training_file(), allow_pickle=False)
    out = []
    for co in d["cohorts"]:
        genes = [str(g) for g in z[f"{co}/genes"]]
        samples = [str(s) for s in z[f"{co}/samples"]]
        expr = pd.DataFrame(z[f"{co}/expression"], index=genes, columns=samples)
        truth = np.asarray(z[f"{co}/fractions"], dtype=float)
        if truth.shape != (len(samples), 3) or not np.isfinite(truth).all():
            raise ValueError(f"training cohort {co}: fractions are not a complete samples x 3 table")
        out.append(Cohort(co, expr, truth, co in set(d["extra_cohorts"])))
    return tuple(out)


# ------------------------------------------------------------------------------------------- procedure
def _present(expr: pd.DataFrame) -> set[str]:
    return set(expr.index[np.isfinite(expr.to_numpy(dtype=float)).all(axis=1)])


def _gene_list(cfg: dict, exprs: list[pd.DataFrame]) -> list[str]:
    genes = sorted(set.intersection(*[_present(e) for e in exprs]))
    if cfg["minlcpm"] > 0:
        keep = np.ones(len(genes), bool)
        for e in exprs:
            keep &= np.log2(e.loc[genes].to_numpy(dtype=float) + 1.0).mean(axis=1) >= cfg["minlcpm"]
        genes = [g for g, k in zip(genes, keep) if k]
    if len(genes) < 50:
        raise ValueError(f"only {len(genes)} genes are shared with the training data")
    d = description()
    k = int(cfg["gset"][3:])
    allowed = set(d["v16_genes"]) | set(d["ranked_genes"][:k])
    return [g for g in genes if g in allowed]


def _cohort_norm(L: np.ndarray, how: str) -> np.ndarray:
    mu = L.mean(axis=0)
    if how == "center":
        return L - mu
    if how == "z":
        sd = L.std(axis=0)
        out = np.zeros_like(L)
        ok = sd > 1e-9
        out[:, ok] = (L[:, ok] - mu[ok]) / sd[ok]
        return out
    if how == "rank":
        return ndtri((rankdata(L, axis=0) - 0.5) / L.shape[0])
    raise ValueError(f"unknown normalisation {how!r}")


def _features(expr: pd.DataFrame, genes: list[str], cfg: dict) -> np.ndarray:
    X = expr.loc[genes].to_numpy(dtype=float).T
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("expression has non-finite or negative CPM in the selected genes")
    return _cohort_norm(np.log2(X + 1.0), cfg["cnorm"])


def _filled_features(expr: pd.DataFrame, genes: list[str], cfg: dict, name: str) -> np.ndarray:
    """Features of a cohort that lacks some genes: the missing genes are set to zero (the cohort mean)."""
    have = [g for g in genes if g in expr.index]
    if len(have) < 0.5 * len(genes):
        raise ValueError(f"training cohort {name} has only {len(have)} of {len(genes)} genes")
    pos = {g: i for i, g in enumerate(genes)}
    G = np.zeros((expr.shape[1], len(genes)))
    G[:, [pos[g] for g in have]] = _features(expr, have, cfg)
    return G


def _logit(T: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    p = np.clip(T, eps, 1 - eps)
    return np.log(p / (1 - p))


def _weights(sizes: list[int], how: str) -> np.ndarray:
    if how == "sample":
        w = [np.ones(n) for n in sizes]
    elif how == "sqrt":
        w = [np.full(n, 1.0 / np.sqrt(n)) for n in sizes]
    elif how == "balanced":
        w = [np.full(n, 1.0 / n) for n in sizes]
    else:
        raise ValueError(f"unknown weighting {how!r}")
    w = np.concatenate(w)
    return w * (len(w) / w.sum())


def _within_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _ridge(X, Y, w, Xte, lams) -> dict:
    sw = w / w.sum()
    xm, ym = sw @ X, sw @ Y
    rw = np.sqrt(w)[:, None]
    U, s, Vt = np.linalg.svd((X - xm) * rw, full_matrices=False)
    UtY = U.T @ ((Y - ym) * rw)
    P = (Xte - xm) @ Vt.T
    n = w.sum()
    return {("lam", lam): P @ ((s / (s ** 2 + lam * n))[:, None] * UtY) + ym for lam in lams}


def _common_subspace(blocks: list[np.ndarray], k: int, m: int = 100) -> np.ndarray:
    """Directions shared by the leading patterns of every cohort (training and estimated)."""
    Vs = []
    for b in blocks:
        mm = min(m, min(b.shape) - 1)
        _, _, Vt = randomized_svd(b - b.mean(axis=0), n_components=mm, random_state=0)
        Vs.append(Vt.T)
    U, _, _ = np.linalg.svd(np.hstack(Vs), full_matrices=False)
    return U[:, :k]


def _couple(a, b, wt):
    if wt >= 1.0 or a.std() == 0 or b.std() == 0:
        return a
    c = wt * (a - a.mean()) / a.std() + (1.0 - wt) * (b - b.mean()) / b.std()
    return a.mean() + a.std() * (c - c.mean()) / (c.std() if c.std() > 0 else 1.0)


def _couple_all(P, wN, wL):
    out = P.copy()
    out[:, 0] = _couple(P[:, 0], -(P[:, 1] + P[:, 2]), wN)
    out[:, 1] = _couple(P[:, 1], -(P[:, 0] + P[:, 2]), wL)
    return out


def _choose(F, Y, T, sizes, cfg, n_folds):
    """Leave-one-cohort-out over the first n_folds training cohorts: the penalty, and the coupling weights."""
    k = len(F)
    scores, fold_preds = {}, []
    for j in range(n_folds):
        tr = [i for i in range(k) if i != j]
        w = _weights([sizes[i] for i in tr], cfg["weights"])
        preds = _ridge(np.vstack([F[i] for i in tr]), np.vstack([Y[i] for i in tr]), w, F[j], LAMS)
        fold_preds.append(preds)
        for s, P in preds.items():
            scores.setdefault(s, []).append(np.array([_within_r(P[:, p], T[j][:, p]) for p in range(3)]))
    mean = {s: np.mean(v, axis=0) for s, v in scores.items()}
    best = max(mean, key=lambda s: (mean[s].mean(), str(s)))
    wN = wL = 1.0
    if cfg["couple"]:
        Ps = [expit(fold_preds[j][best]) for j in range(n_folds)]

        def pick(p):
            return max(COUPLE_W, key=lambda wt: (np.mean([_within_r(_couple_all(P, *(
                (wt, 1.0) if p == 0 else (1.0, wt)))[:, p], T[j][:, p]) for j, P in enumerate(Ps)]), wt))
        wN, wL = pick(0), pick(1)
    return best[1], wN, wL


def _head(cfg: dict, train: list[Cohort], expr: pd.DataFrame, level: np.ndarray) -> np.ndarray:
    xfill = bool(cfg.get("xfill", False))
    xinner = bool(cfg.get("xinner", True))
    if cfg["model"] != "ridge" or cfg["target"] != "logit" or cfg["xform"] != "log2" or cfg["select"] != "mean3":
        raise ValueError("batch.json describes a head this version cannot fit")
    n_extra = sum(c.extra for c in train)
    if any(c.extra for c in train[:len(train) - n_extra]):
        raise ValueError("extra training cohorts must come last")
    genes = _gene_list(cfg, [c.expr for c in train if not (xfill and c.extra)] + [expr])
    F = [_filled_features(c.expr, genes, cfg, c.name) if (xfill and c.extra) else _features(c.expr, genes, cfg)
         for c in train]
    Fte = _features(expr, genes, cfg)
    T = [c.truth for c in train]
    Y = [_logit(t) for t in T]
    sizes = [len(t) for t in T]
    if int(cfg["csp"]) > 0:
        U = _common_subspace(F + [Fte], int(cfg["csp"]))
        F = [f @ U for f in F]
        Fte = Fte @ U
    lam, wN, wL = _choose(F, Y, T, sizes, cfg, len(train) if xinner else len(train) - n_extra)
    lam = lam / float(cfg["lamscale"])
    P = _ridge(np.vstack(F), np.vstack(Y), _weights(sizes, cfg["weights"]), Fte, [lam])[("lam", lam)]
    Z = _couple_all(expit(P), wN, wL)
    return np.clip(Z - Z.mean(axis=0) + level, 0.0, 1.0)


def cohort_level(cpm: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Mean N/L/M of the cohort from the composition engine in cohort mode, and its lineage table."""
    lineages, _ = composition.predict(cpm, cohort=True)
    V = np.column_stack([lineages["Neutrophil"].to_numpy(dtype=float), lineages[LYMPHOID].sum(axis=1).to_numpy(dtype=float),
                         lineages["Mono"].to_numpy(dtype=float)])
    return V.mean(axis=0), lineages


def predict(cpm: pd.DataFrame) -> pd.DataFrame:
    """Libraries x Neutrophils / Lymphocytes / Monocytes, fractions of all leukocytes, for one cohort."""
    if cpm.shape[1] < MIN_LIBRARIES:
        raise ValueError(f"batch mode normalises within the cohort and needs at least {MIN_LIBRARIES} libraries; "
                         f"got {cpm.shape[1]}")
    d = description()
    keep = set(d["input_genes"])
    expr = cpm.loc[[g for g in cpm.index if g in keep]].astype(float)
    level, _ = cohort_level(expr)
    train = list(training_cohorts())
    by_name = {c.name: c for c in train}
    dev = [c for c in train if not c.extra]
    heads = d["heads"]

    def run(members, extras):
        cohorts = dev + [by_name[n] for n in extras]
        return sum(_head(m, cohorts, expr, level) for m in members) / len(members)

    nl = run(heads["nl"], heads["nl_extra"])
    m = run(heads["m"], heads["m_extra"])
    out = pd.DataFrame(nl, index=expr.columns, columns=POPS)
    out["Monocytes"] = m[:, 2]
    return out
