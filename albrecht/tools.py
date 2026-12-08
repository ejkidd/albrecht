"""Operations exposed to AI agents, shared by the MCP server and the provider harness.

Each tool takes JSON-friendly arguments and returns a JSON-serialisable dict.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .core import MODES, deconvolve
from .io import UNITS, read_expression, to_cpm
from .model import engine, heads

# Above this many libraries a call returns summaries; full tables go to output_dir.
PER_LIBRARY_LIMIT = 50

POPULATIONS = {
    "leukocytes": "Fractions of all leukocytes. Neutrophils, Lymphocytes, Monocytes, Eosinophils, Basophils and 22 "
                  "lymphocyte and monocyte subsets, each estimated separately, so a row does not sum to 1.",
    "lineages": "Neutrophil, B, CD4T, CD8T, NK and Mono as fractions of all leukocytes; each row sums to 1.",
    "subsets": "Sixteen mononuclear subsets as fractions of mononuclear cells; each row sums to 1. A subset near "
               "zero can come out slightly negative.",
}

LIMITATIONS = [
    "Input is whole-blood bulk RNA-seq. PBMC, sorted cells and other tissues are outside what the models were "
    "trained on.",
    "Eosinophil and basophil levels sit near the training mean; their variation between samples is more "
    "informative than their absolute level.",
    "In single mode (the default) each library is estimated from its own expression only, so results do not "
    "depend on which other libraries are in the file. Batch mode treats the file as one cohort of at least 10 "
    "libraries processed together; it changes only Neutrophils, Lymphocytes and Monocytes in the leukocytes table, "
    "and its results do depend on the other libraries in the file.",
    "Genes the input lacks are filled with reference values; genes_filled reports how many per library.",
]


def _round(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {lib: {k: round(float(v), 4) for k, v in row.items()} for lib, row in df.iterrows()}


def _summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {c: {"mean": round(float(df[c].mean()), 4), "sd": round(float(df[c].std(ddof=1)), 4),
                "min": round(float(df[c].min()), 4), "max": round(float(df[c].max()), 4)} for c in df.columns}


def _load(path: str, units: str) -> tuple[pd.DataFrame, str]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")
    return to_cpm(read_expression(p), units)


def run_deconvolution(path: str, units: str = "auto", output_dir: str | None = None,
                      mode: str = "single") -> dict[str, Any]:
    cpm, read_as = _load(path, units)
    result = deconvolve(cpm, mode)
    out: dict[str, Any] = {
        "mode": result.mode,
        "libraries": int(cpm.shape[1]),
        "genes_in_input": int(cpm.shape[0]),
        "units_read_as": read_as,
        "max_genes_filled": int(result.genes_filled.max()),
        "tables": POPULATIONS,
    }
    if output_dir:
        d = Path(output_dir).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        for name, table in result.tables().items():
            table.to_csv(d / f"{name}.csv")
        result.genes_filled.to_csv(d / "genes_filled.csv")
        out["written"] = sorted(str(f) for f in d.glob("*.csv"))
    if cpm.shape[1] <= PER_LIBRARY_LIMIT:
        out["per_library"] = {name: _round(t) for name, t in result.tables().items()}
    else:
        out["summary"] = {name: _summary(t) for name, t in result.tables().items()}
        if not output_dir:
            out["note"] = (f"{cpm.shape[1]} libraries: per-library values are not returned above "
                           f"{PER_LIBRARY_LIMIT}; pass output_dir to write the full tables")
    return out


def inspect_expression(path: str, units: str = "auto") -> dict[str, Any]:
    cpm, read_as = _load(path, units)
    genes = set(cpm.index)
    coverage = {}
    for hid, head in enumerate(heads().neutrophils_lymphocytes + heads().monocytes):
        coverage[f"major_model_{hid}"] = round(sum(g in genes for g in head.genes) / len(head.genes), 3)
    e = engine()
    for name, needed in (("neutrophil_markers", e.coarse_genes), ("lineage_markers", e.fine_genes),
                         ("subset_markers", e.sup_genes)):
        coverage[name] = round(sum(g in genes for g in needed) / len(needed), 3)
    sums = cpm.sum(axis=0)
    return {
        "libraries": int(cpm.shape[1]),
        "library_names": [str(c) for c in cpm.columns[:20]],
        "genes": int(cpm.shape[0]),
        "units_read_as": read_as,
        "cpm_column_sums": {"min": float(sums.min()), "max": float(sums.max())},
        "missing_values": int(np.isnan(cpm.to_numpy(dtype=float)).sum()),
        "model_gene_coverage": coverage,
    }


def describe_model() -> dict[str, Any]:
    h = heads()
    return {
        "method": "ALBRECHT: leukocyte composition of whole-blood bulk RNA-seq",
        "input": "Genes x libraries table, HGNC gene symbols as row names; raw counts or CPM over all genes.",
        "tables": POPULATIONS,
        "leukocyte_populations": ["Neutrophils", "Lymphocytes", "Monocytes", *h.populations],
        "modes": {"single": "Each library from its own expression (default).",
                  "batch": "One cohort of at least 10 libraries processed together; Neutrophils, Lymphocytes and "
                           "Monocytes from a model normalised within the cohort. Downloads about 210 MB of "
                           "training data on first use."},
        "limitations": LIMITATIONS,
    }


_UNITS_SCHEMA = {"type": "string", "enum": list(UNITS),
                 "description": "How to read the values: raw counts, CPM, or auto-detect (default)."}

TOOLS = [
    {
        "name": "deconvolve",
        "description": "Estimate leukocyte composition for every library in a whole-blood bulk RNA-seq table on "
                       "disk. Returns per-library fractions (or summaries for large files) for three tables: "
                       "leukocytes, lineages and subsets.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "CSV or TSV file, genes as rows, libraries as columns."},
                "units": _UNITS_SCHEMA,
                "output_dir": {"type": "string", "description": "Optional folder to write the full result "
                                                                "tables to as CSV."},
                "mode": {"type": "string", "enum": list(MODES),
                         "description": "single (default): each library on its own. batch: the file is one cohort "
                                        "of at least 10 libraries processed together; changes Neutrophils, "
                                        "Lymphocytes and Monocytes only."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "function": run_deconvolution,
    },
    {
        "name": "inspect_expression",
        "description": "Check an expression table before deconvolving it: size, units, missing values and how "
                       "many of the model's genes it contains.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "CSV or TSV file to check."},
                           "units": _UNITS_SCHEMA},
            "required": ["path"],
            "additionalProperties": False,
        },
        "function": inspect_expression,
    },
    {
        "name": "describe_model",
        "description": "Describe what ALBRECHT estimates, the input it expects and its limitations.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "function": describe_model,
    },
]

_BY_NAME = {t["name"]: t for t in TOOLS}


def call(name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool by name. Returns (JSON text, is_error); errors are reported to the model, not raised."""
    tool = _BY_NAME.get(name)
    if tool is None:
        return json.dumps({"error": f"unknown tool {name!r}"}), True
    try:
        return json.dumps(tool["function"](**arguments)), False
    except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True
