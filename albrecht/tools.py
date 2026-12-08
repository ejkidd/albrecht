"""Operations exposed to AI agents, shared by the MCP server and the provider harness.

Each tool takes JSON-friendly arguments and returns a JSON-serialisable dict.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .core import deconvolve
from .ingest import FORMATS, STRANDEDNESS, UNITS, Loaded, load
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
    "Each library is estimated from its own expression only, so results do not depend on which other libraries "
    "are in the file.",
    "Genes the input lacks are filled with reference values; genes_filled reports how many per library.",
]


def _round(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {lib: {k: round(float(v), 4) for k, v in row.items()} for lib, row in df.iterrows()}


def _summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {c: {"mean": round(float(df[c].mean()), 4), "sd": round(float(df[c].std(ddof=1)), 4),
                "min": round(float(df[c].min()), 4), "max": round(float(df[c].max()), 4)} for c in df.columns}


def _load(path: str, units: str = "auto", format: str = "auto", strandedness: str = "auto",
          tx2gene: str | None = None) -> Loaded:
    return load(Path(path).expanduser(), format=format, units=units, strandedness=strandedness, tx2gene=tx2gene)


def _input_report(loaded: Loaded) -> dict[str, Any]:
    qc = loaded.qc
    if len(qc) > PER_LIBRARY_LIMIT:
        qc = {k: qc[k] for k in list(qc)[:PER_LIBRARY_LIMIT]}
    return {"format": loaded.source, "units_read_as": loaded.units, "identifiers": loaded.ids,
            "notes": loaded.notes, "pipeline_qc": qc}


def run_deconvolution(path: str, units: str = "auto", output_dir: str | None = None, format: str = "auto",
                      strandedness: str = "auto", tx2gene: str | None = None,
                      intervals: bool = False) -> dict[str, Any]:
    loaded = _load(path, units, format, strandedness, tx2gene)
    cpm = loaded.cpm
    bounds = None
    if intervals:
        from .uncertainty import intervals as _intervals

        bounds = _intervals(cpm, loaded.depth, replicates=50)
        result = bounds.estimate
    else:
        result = deconvolve(cpm)
    out: dict[str, Any] = {
        "libraries": int(cpm.shape[1]),
        "genes_in_input": int(cpm.shape[0]),
        "units_read_as": loaded.units,
        "input": _input_report(loaded),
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
    if bounds is not None:
        out["intervals"] = {"level": bounds.level,
                            "prediction_intervals_for": sorted(bounds.calibrated),
                            "meaning": "Populations listed in prediction_intervals_for include the error measured "
                                       "against differential counts or mass cytometry in held-out cohorts, mostly "
                                       "a cohort-level offset. Every other population's SD is stability under "
                                       "resampling of reads and marker genes only and leaves out model error."}
        if output_dir:
            d = Path(output_dir).expanduser()
            bounds.long().to_csv(d / "intervals.csv", index=False)
            out["written"] = sorted(str(f) for f in d.glob("*.csv"))
    if cpm.shape[1] <= PER_LIBRARY_LIMIT:
        out["per_library"] = {name: _round(t) for name, t in result.tables().items()}
        if bounds is not None:
            out["per_library_sd"] = {name: _round(t) for name, t in bounds.sd.items()}
    else:
        out["summary"] = {name: _summary(t) for name, t in result.tables().items()}
        if not output_dir:
            out["note"] = (f"{cpm.shape[1]} libraries: per-library values are not returned above "
                           f"{PER_LIBRARY_LIMIT}; pass output_dir to write the full tables")
    return out


def inspect_expression(path: str, units: str = "auto", format: str = "auto", strandedness: str = "auto",
                       tx2gene: str | None = None) -> dict[str, Any]:
    loaded = _load(path, units, format, strandedness, tx2gene)
    cpm, read_as = loaded.cpm, loaded.units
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
        "input": _input_report(loaded),
        "cpm_column_sums": {"min": float(sums.min()), "max": float(sums.max())},
        "missing_values": int(np.isnan(cpm.to_numpy(dtype=float)).sum()),
        "model_gene_coverage": coverage,
    }


def immune_states(path: str, units: str = "auto", format: str = "auto", strandedness: str = "auto",
                  tx2gene: str | None = None) -> dict[str, Any]:
    from . import states

    loaded = _load(path, units, format, strandedness, tx2gene)
    sc, used = states.scores(loaded.cpm)
    ck = states.checks(loaded.cpm)
    out: dict[str, Any] = {"libraries": int(loaded.cpm.shape[1]), "input": _input_report(loaded),
                           "how_to_read": states.describe(), "genes_used": used["genes_used"].to_dict()}
    if loaded.cpm.shape[1] <= PER_LIBRARY_LIMIT:
        out["scores"] = _round(sc)
        out["checks"] = {lib: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                               for k, v in row.items()} for lib, row in ck.iterrows()}
    else:
        out["scores_summary"] = _summary(sc)
        out["sex_calls"] = ck["sex"].value_counts().to_dict()
        out["flagged_libraries"] = {lib: f for lib, f in ck["flags"].items() if f}
    return out


def describe_model() -> dict[str, Any]:
    h = heads()
    return {
        "method": "ALBRECHT: leukocyte composition of whole-blood bulk RNA-seq",
        "input": "A genes x libraries table (HGNC symbols or Ensembl gene IDs; raw counts or CPM over all genes), or "
                 "the output of Salmon, kallisto, STAR (ReadsPerGene), featureCounts, htseq-count, RSEM or Cell "
                 "Ranger, as a file or a folder holding one output per library.",
        "tables": POPULATIONS,
        "leukocyte_populations": ["Neutrophils", "Lymphocytes", "Monocytes", *h.populations],
        "limitations": LIMITATIONS,
    }


_UNITS_SCHEMA = {"type": "string", "enum": list(UNITS),
                 "description": "How to read a plain table: raw counts, CPM, or auto-detect (default). 'tpm' is "
                                "refused with an explanation; pipeline outputs always use their read counts."}
_INPUT_PROPS = {
    "path": {"type": "string", "description": "A table file, a pipeline output file, or a folder of pipeline "
                                              "outputs (one per library)."},
    "units": _UNITS_SCHEMA,
    "format": {"type": "string", "enum": list(FORMATS),
               "description": "Input format; auto-detected by default. Set it when a folder mixes pipelines."},
    "strandedness": {"type": "string", "enum": list(STRANDEDNESS),
                     "description": "STAR only: which ReadsPerGene column to use; inferred by default."},
    "tx2gene": {"type": "string", "description": "Salmon/kallisto only: transcript-to-gene table or the GTF the "
                                                 "index was built from, needed when transcript names carry no gene."},
}

TOOLS = [
    {
        "name": "deconvolve",
        "description": "Estimate leukocyte composition for every library in whole-blood bulk RNA-seq on disk (a "
                       "table or Salmon/kallisto/STAR/featureCounts/htseq/RSEM/Cell Ranger output). Returns per-library fractions (or summaries for large files) for three tables: "
                       "leukocytes, lineages and subsets.",
        "parameters": {
            "type": "object",
            "properties": {
                **_INPUT_PROPS,
                "intervals": {"type": "boolean", "description": "Also return a standard deviation for every "
                                                                "fraction (slower: about 100 extra runs)."},
                "output_dir": {"type": "string", "description": "Optional folder to write the full result "
                                                                "tables to as CSV."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "function": run_deconvolution,
    },
    {
        "name": "inspect_expression",
        "description": "Check expression input before deconvolving it: detected format, units, pipeline QC "
                       "(mapping rate, strandedness, cells), identifier mapping, and how many of the model's genes "
                       "it contains.",
        "parameters": {
            "type": "object",
            "properties": dict(_INPUT_PROPS),
            "required": ["path"],
            "additionalProperties": False,
        },
        "function": inspect_expression,
    },
    {
        "name": "immune_states",
        "description": "Score each library for immune states (type I and II interferon, neutrophil granule "
                       "proteins/emergency granulopoiesis, acute inflammation, plasmablasts, proliferation, "
                       "platelet and erythroid signal) against the whole-blood training cohort, and check it "
                       "(globin and mitochondrial share, sex from XIST and Y genes).",
        "parameters": {"type": "object", "properties": dict(_INPUT_PROPS), "required": ["path"],
                       "additionalProperties": False},
        "function": immune_states,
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
