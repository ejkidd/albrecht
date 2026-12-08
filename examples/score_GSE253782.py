"""Score ALBRECHT against the flow-cytometry differentials of GEO GSE253782.

    python examples/score_GSE253782.py              # single-sample mode
    python examples/score_GSE253782.py batch        # batch mode
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import albrecht

HERE = Path(__file__).resolve().parent
POPULATIONS = ["Neutrophils", "Lymphocytes", "Monocytes"]

counts = albrecht.read_expression(HERE / "GSE253782_counts.csv.gz")
cpm, _ = albrecht.to_cpm(counts)
mode = sys.argv[1] if len(sys.argv) > 1 else "single"
estimates = albrecht.deconvolve(cpm, mode).leukocytes
flow = pd.read_csv(HERE / "GSE253782_flow_fractions.csv", index_col=0)

rows = []
for population in POPULATIONS:
    measured = flow[population].dropna()
    estimated = estimates.loc[measured.index, population]
    error = estimated - measured
    rows.append({
        "population": population,
        "n": len(measured),
        "pearson_r": np.corrcoef(estimated, measured)[0, 1],
        "mean_abs_error": error.abs().mean(),
        "mean_error": error.mean(),
    })
print(pd.DataFrame(rows).set_index("population").round(3).to_string())
