"""Build shipped tissue references from Tabula Sapiens pseudobulks and record their held-out error.

Usage: python scripts/build_tissue_references.py PSEUDOBULK_DIR [tissue ...]
Reads PSEUDOBULK_DIR/ts_<tissue>_counts.csv.gz and ts_<tissue>_cells.csv (made by ts_pseudobulk.py), writes
albrecht/data/tissue/<tissue>.csv.gz (types collapsed by tissue.COARSE_RULES), <tissue>_fine.csv.gz (every Tabula
Sapiens type with at least 30 cells) and docs/tissue_errors.csv (one row per tissue and cell type).
Tissues with fewer than two donors are skipped: nothing can be held out.
"""
import gzip
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from albrecht import tissue
from albrecht.spatial import markers

ROOT = Path(__file__).resolve().parents[1]


def build_one(src: Path, name: str, fine: bool = False) -> pd.DataFrame | None:
    counts, cells = tissue.read_pseudobulk(src / f"ts_{name}_counts.csv.gz", src / f"ts_{name}_cells.csv")
    donors = {c.split("|", 1)[0] for c in counts.columns}
    if len(donors) < 2:
        print(f"{name}: {len(donors)} donor, skipped", file=sys.stderr)
        return None
    types = None if fine else {t: tissue.coarse_type(t) for t in {c.split("|", 1)[1] for c in counts.columns}}
    label = f"{name}_fine" if fine else name
    ref = tissue.build(counts, cells, types=types)
    check = tissue.held_out_check(counts, cells, types=types)
    ref = tissue.calibrate(ref, check)
    ref.profiles = ref.profiles.loc[markers(ref.profiles, 400)]
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "ref.csv"
        tissue.save(ref, plain)
        with open(plain, "rb") as a, gzip.open(ROOT / "albrecht" / "data" / "tissue" / f"{label}.csv.gz", "wb") as b:
            shutil.copyfileobj(a, b)
    c = check.dropna(subset=["estimate"])
    summary = pd.DataFrame({
        "tissue": label, "cell_type": ref.profiles.columns, "donors": ref.donors.reindex(ref.profiles.columns).to_numpy(),
        "cells": ref.cells.reindex(ref.profiles.columns).to_numpy(),
        "mean_rna_share": c.groupby("cell_type")["truth"].mean().reindex(ref.profiles.columns).to_numpy(),
        "rmse": ref.rmse.reindex(ref.profiles.columns).to_numpy()})
    print(f"{label}: {len(donors)} donors, {ref.profiles.shape[1]} types, mean RMSE {summary.rmse.mean():.3f}",
          file=sys.stderr)
    return summary


def main(argv):
    src = Path(argv[0])
    names = argv[1:] or sorted(p.name[3:-15] for p in src.glob("ts_*_counts.csv.gz"))
    out = ROOT / "docs" / "tissue_errors.csv"
    old = pd.read_csv(out) if out.is_file() else pd.DataFrame()
    rows = [s for n in names for fine in (False, True) if (s := build_one(src, n, fine)) is not None]
    if rows:
        new = pd.concat(rows)
        if not old.empty:
            old = old[~old["tissue"].isin(new["tissue"])]
        pd.concat([old, new]).sort_values(["tissue", "cell_type"]).to_csv(out, index=False, float_format="%.4g")


if __name__ == "__main__":
    main(sys.argv[1:])
