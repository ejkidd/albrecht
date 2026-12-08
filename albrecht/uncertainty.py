"""Approximate uncertainty for every estimated fraction.

Two sources are resampled separately and their variances added:

* **counting noise**: when the read depth of a library is known, its counts are redrawn from a Poisson
  distribution at that depth and the library is estimated again;
* **marker choice**: a random 20% of the model's marker genes is withheld (the ridge heads then use the reference
  value, the reference fits drop the gene), and the library is estimated again. Withholding *d* of *n* genes is a
  delete-d jackknife, so the spread is scaled by (n - d) / d before it is added.

The interval is the estimate plus or minus z standard deviations, clipped to [0, 1].

For populations with a measured held-out error (``data/calibration.json``: neutrophils, lymphocytes and monocytes
from differential counts in four cohorts plus COMBAT mass cytometry; eosinophils, basophils, T, NK and B cells,
pDC, plasma cells, twelve T, NK, B and monocyte subsets as fractions of leukocytes (docs/validation-experimental.md)
and the Neutrophil, B, NK and Mono lineages from COMBAT), that error is added, which makes these
*prediction* intervals: where the measured value is likely to fall. Most of that error is an offset shared by a
whole cohort, so libraries from one study tend to sit on the same side of the truth.

Every other population (naive and memory CD4, CD14 and intermediate monocytes, cDC, the CD4T and CD8T lineages, and the whole subsets
table, whose shares are within each parent population) has a
*stability* interval: how much the estimate moves with sampling and with the marker panel. It leaves out the
model's error against measured composition, which is usually larger, because no held-out error is available for
them yet. The ``interval`` column of :meth:`Intervals.long` says which is which.

The subset regressors keep their full marker set in every replicate: they are retrained for each distinct marker
set, which would make resampling them slow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import genes
from .core import Result, deconvolve
from .model import DATA, engine


def default_calibration() -> dict[str, float]:
    import json

    return json.loads((DATA / "calibration.json").read_text())["residual_sd"]


@dataclass
class Intervals:
    """Per table: estimate, standard deviation, lower and upper bound (libraries x populations)."""

    estimate: Result
    sd: dict[str, pd.DataFrame]
    lower: dict[str, pd.DataFrame]
    upper: dict[str, pd.DataFrame]
    level: float
    replicates: int
    calibrated: frozenset[str]  # "table:population" with prediction intervals; the rest are stability intervals

    def kind(self, population: str, table: str = "leukocytes") -> str:
        return "prediction" if f"{table}:{population}" in self.calibrated else "stability"

    def long(self) -> pd.DataFrame:
        """One row per library, table and population."""
        rows = []
        for name, est in self.estimate.tables().items():
            for lib in est.index:
                for pop in est.columns:
                    rows.append((lib, name, pop, est.at[lib, pop], self.sd[name].at[lib, pop],
                                 self.lower[name].at[lib, pop], self.upper[name].at[lib, pop], self.kind(pop, name)))
        return pd.DataFrame(rows, columns=["library", "table", "population", "estimate", "sd", "lower", "upper",
                                           "interval"])


def _stack(results: list[Result]) -> dict[str, np.ndarray]:
    return {name: np.stack([r.tables()[name].to_numpy() for r in results]) for name in results[0].tables()}


def intervals(cpm: pd.DataFrame, depth: pd.Series | None = None, replicates: int = 100, withhold: float = 0.2,
              level: float = 0.9, seed: int = 0, calibration: dict[str, float] | None = None) -> Intervals:
    """Estimate with intervals.

    cpm        genes x libraries, linear CPM (as for :func:`albrecht.deconvolve`)
    depth      reads per library (the sum of its counts); without it only marker choice is resampled
    replicates resamples per source
    withhold   share of marker genes withheld per marker replicate
    level      coverage of the interval, e.g. 0.9
    calibration residual SD per population name (any table), added to that population's variance; None uses the
               held-out errors shipped with the model, {} gives stability intervals only
    """
    if not 0 < withhold < 1:
        raise ValueError("withhold must be between 0 and 1")
    rng = np.random.default_rng(seed)
    point = deconvolve(cpm)
    cpm = cpm.astype(float)
    cpm.columns = cpm.columns.astype(str)

    protected = set(engine().sup_genes)
    candidates = np.array(sorted(g for g in genes.model_genes() if g in cpm.index and g not in protected))
    d = max(1, int(round(withhold * len(candidates))))
    marker = []
    for _ in range(replicates):
        drop = rng.choice(candidates, size=d, replace=False)
        marker.append(deconvolve(cpm.drop(index=drop)))
    var = {k: v.var(axis=0, ddof=1) * (len(candidates) - d) / d for k, v in _stack(marker).items()}

    if depth is not None:
        depth = depth.reindex(cpm.columns).astype(float)
        if depth.isna().any() or (depth <= 0).any():
            raise ValueError("depth must give a positive read count for every library")
        scale = depth.to_numpy() / 1e6
        X = cpm.to_numpy()
        lam = np.where(np.isfinite(X), X * scale, 0.0)
        technical = []
        for _ in range(replicates):
            draw = rng.poisson(lam) / scale
            draw = np.where(np.isfinite(X), draw, np.nan)
            sums = np.nansum(draw, axis=0)
            draw = draw / np.where(sums > 0, sums, 1.0) * 1e6
            technical.append(deconvolve(pd.DataFrame(draw, index=cpm.index, columns=cpm.columns)))
        for k, v in _stack(technical).items():
            var[k] = var[k] + v.var(axis=0, ddof=1)

    z = norm.ppf(0.5 + level / 2)
    sd, lower, upper = {}, {}, {}
    if calibration is None:
        calibration = default_calibration()
    def cal(table: str, pop: str) -> float:
        # A bare name is a fraction of leukocytes (or a lineage share). The subsets table uses the same names in
        # other units (shares within the parent population), so it only takes "subsets:<name>" keys.
        if f"{table}:{pop}" in calibration:
            return calibration[f"{table}:{pop}"]
        return 0.0 if table == "subsets" else calibration.get(pop, 0.0)

    for name, est in point.tables().items():
        extra = np.array([cal(name, c) ** 2 for c in est.columns])
        s = pd.DataFrame(np.sqrt(var[name] + extra[None, :]), index=est.index, columns=est.columns)
        sd[name] = s
        # clipped to [0, 1], but never past the estimate itself (a subset estimate can sit just below zero)
        lower[name] = np.minimum((est - z * s).clip(lower=0.0, upper=1.0), est)
        upper[name] = np.maximum((est + z * s).clip(lower=0.0, upper=1.0), est)
    calibrated = frozenset(f"{n}:{c}" for n, t in point.tables().items() for c in t.columns if cal(n, c))
    return Intervals(estimate=point, sd=sd, lower=lower, upper=upper, level=level, replicates=replicates,
                     calibrated=calibrated)
