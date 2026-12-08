"""Loading the frozen model shipped in albrecht/data."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np

DATA = files("albrecht") / "data"


@dataclass(frozen=True)
class Head:
    """A ridge regression from per-library expression features to population fractions."""

    genes: list[str]
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    intercept: np.ndarray
    transform: str
    scaling: str
    link: str
    outputs: list[str]


@dataclass(frozen=True)
class Heads:
    neutrophils_lymphocytes: list[Head]
    monocytes: list[Head]
    populations: dict[str, list[Head]]


@dataclass(frozen=True)
class Engine:
    """Reference profiles and training data for the lineage and subset composition."""

    coarse_genes: list[str]
    coarse_types: list[str]
    coarse_sorted: np.ndarray
    coarse_hybrid: np.ndarray
    coarse_bulk_mean: np.ndarray
    fine_genes: list[str]
    fine_types: list[str]
    fine_lineage: list[str]
    fine_profiles: np.ndarray
    sup_genes: list[str]
    sup_types: list[str]
    sup_train_x: np.ndarray
    sup_train_y: np.ndarray
    sup_mu: np.ndarray
    sup_sd: np.ndarray
    lineage_weights: dict[str, dict[str, float]]


def _npz(name):
    with (DATA / name).open("rb") as fh:
        with np.load(fh, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def _json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@cache
def heads() -> Heads:
    arrays = _npz("heads.npz")
    meta = _json("heads.json")
    built = {}
    for hid, spec in meta["heads"].items():
        built[hid] = Head(
            genes=[str(g) for g in arrays[f"{hid}/genes"]],
            center=arrays[f"{hid}/m"],
            scale=arrays[f"{hid}/s"],
            beta=arrays[f"{hid}/beta"],
            intercept=arrays[f"{hid}/b0"],
            transform=spec["transform"],
            scaling=spec["scaling"],
            link=spec["link"],
            outputs=spec["outputs"],
        )
    return Heads(
        neutrophils_lymphocytes=[built[h] for h in meta["neutrophils_lymphocytes"]],
        monocytes=[built[h] for h in meta["monocytes"]],
        populations={pop: [built[h] for h in ids] for pop, ids in meta["populations"].items()},
    )


@cache
def engine() -> Engine:
    z = _npz("engine.npz")
    as_list = lambda key: [str(x) for x in z[key]]  # noqa: E731
    return Engine(
        coarse_genes=as_list("coarse_genes"),
        coarse_types=as_list("coarse_types"),
        coarse_sorted=z["coarse_sorted"],
        coarse_hybrid=z["coarse_hybrid"],
        coarse_bulk_mean=z["coarse_bulk_mean"],
        fine_genes=as_list("fine_genes"),
        fine_types=as_list("fine_types"),
        fine_lineage=as_list("fine_lineage"),
        fine_profiles=z["fine_profiles"],
        sup_genes=as_list("sup_genes"),
        sup_types=as_list("sup_types"),
        sup_train_x=z["sup_train_x"],
        sup_train_y=z["sup_train_y"],
        sup_mu=z["sup_mu"],
        sup_sd=z["sup_sd"],
        lineage_weights=_json("engine.json")["lineage_weights"],
    )
