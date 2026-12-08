"""Gene identifiers: Ensembl IDs to HGNC symbols, and renamed symbols to the names the model was trained with.

The map is the HGNC complete set (downloaded 2026-12-08, last modified 2026-12-04), reduced to approved symbols,
Ensembl gene IDs, previous symbols and aliases. HGNC data are freely available without restriction.

Rules, in order of trust:

1. an approved symbol is itself;
2. an Ensembl gene ID (version and GENCODE ``_PAR_Y`` suffix removed) maps to the approved symbol HGNC links it to;
3. a previous symbol maps to its current symbol only when exactly one approved gene lists it;
4. an alias maps only when exactly one approved gene lists it and it is not also a previous or approved symbol.

Anything else keeps its label. Ambiguous previous symbols and aliases are never guessed.
"""
from __future__ import annotations

import re
from functools import cache

import pandas as pd

from .model import DATA

ENSEMBL_GENE = re.compile(r"^(ENSG\d{11})(\.\d+)?(_PAR_Y)?$")
ENSEMBL_TRANSCRIPT = re.compile(r"^ENST\d{11}")


@cache
def _table() -> pd.DataFrame:
    with (DATA / "hgnc_genes.tsv.gz").open("rb") as fh:
        return pd.read_csv(fh, sep="\t", dtype=str, compression="gzip").fillna("")


@cache
def _maps() -> tuple[dict[str, str], dict[str, str], dict[str, str], set[str]]:
    t = _table()
    approved = set(t["symbol"])
    ensembl = {e: s for e, s in zip(t["ensembl_gene_id"], t["symbol"]) if e}

    def unique(column: str, exclude: set[str]) -> dict[str, str]:
        seen: dict[str, set[str]] = {}
        for s, field in zip(t["symbol"], t[column]):
            for old in field.split("|"):
                if old and old not in approved:
                    seen.setdefault(old, set()).add(s)
        return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1 and k not in exclude}

    any_prev = {old for field in t["prev_symbol"] for old in field.split("|") if old}
    prev = unique("prev_symbol", set())
    alias = unique("alias_symbol", any_prev)
    return ensembl, prev, alias, approved


def is_ensembl(label: str) -> bool:
    return bool(ENSEMBL_GENE.match(label))


def strip_version(label: str) -> str:
    m = ENSEMBL_GENE.match(label)
    return m.group(1) if m else label


def looks_like_ensembl(index: pd.Index, n: int = 500) -> bool:
    sample = [str(g) for g in index[:n]]
    return sum(bool(ENSEMBL_GENE.match(g)) for g in sample) > 0.5 * max(len(sample), 1)


def looks_like_transcripts(index: pd.Index, n: int = 500) -> bool:
    sample = [str(g) for g in index[:n]]
    return sum(bool(ENSEMBL_TRANSCRIPT.match(g)) for g in sample) > 0.5 * max(len(sample), 1)


def current_symbol(label: str) -> str:
    """The approved HGNC symbol for a label, or the label itself (Ensembl IDs lose their version)."""
    ensembl, prev, alias, approved = _maps()
    if label in approved:
        return label
    m = ENSEMBL_GENE.match(label)
    if m:
        return ensembl.get(m.group(1), m.group(1))
    return prev.get(label) or alias.get(label) or label


def to_symbols(df: pd.DataFrame, keep: frozenset[str] | set[str] = frozenset()) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rename rows to approved symbols and sum rows that land on the same symbol.

    Call on linear values (counts or CPM) only: summing logs is wrong. Returns the table and counts of how rows
    were resolved. Labels in ``keep`` (the model's own gene labels) are left as they are.
    """
    _, prev, alias, approved = _maps()
    labels = [str(g) for g in df.index]
    new = [g if g in keep else current_symbol(g) for g in labels]
    stats = {"rows": len(labels),
             "approved_symbol": sum(g in approved for g in labels),
             "from_ensembl": sum(bool(ENSEMBL_GENE.match(g)) and n != strip_version(g) for g, n in zip(labels, new)),
             "unmapped_ensembl": sum(bool(ENSEMBL_GENE.match(g)) and n == strip_version(g)
                                     for g, n in zip(labels, new)),
             "renamed_symbol": sum(g not in approved and not ENSEMBL_GENE.match(g) and n != g
                                   for g, n in zip(labels, new))}
    out = df.copy()
    out.index = pd.Index(new, name=df.index.name)
    if out.index.duplicated().any():
        stats["rows_merged"] = int(out.index.duplicated().sum())
        out = out.groupby(level=0, sort=False).sum(min_count=1)
    return out, stats


def align_to_model(cpm: pd.DataFrame, model_genes: set[str] | list[str]) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Rename rows to the model's training label when the input has a model gene under another name.

    The model was trained with gene labels from an older annotation (some symbols have since been renamed, a few
    genes are labelled by versioned Ensembl ID). Rows already named as the model expects are never touched, so an
    input that matches the training annotation gives exactly the same result as before. Returns the table and the
    (input label, model label) pairs renamed.
    """
    have = set(map(str, cpm.index))
    by_key: dict[str, str] = {}
    for g in have:
        by_key.setdefault(current_symbol(g), g)
    renames: dict[str, str] = {}
    for mg in sorted(model_genes):
        if mg in have:
            continue
        src = by_key.get(current_symbol(mg))
        if src is not None and src != mg and src not in model_genes and src not in renames:
            renames[src] = mg
    if not renames:
        return cpm, []
    return cpm.rename(index=renames), sorted(renames.items())


@cache
def model_genes() -> frozenset[str]:
    from .model import engine, heads

    e, h = engine(), heads()
    genes = set(e.coarse_genes) | set(e.fine_genes) | set(e.sup_genes)
    for head in h.neutrophils_lymphocytes + h.monocytes:
        genes |= set(head.genes)
    for hs in h.populations.values():
        for head in hs:
            genes |= set(head.genes)
    return frozenset(genes)


def locus_groups(symbols: list[str]) -> pd.Series:
    t = _table().set_index("symbol")["locus_group"]
    return pd.Series([t.get(s, "") for s in symbols], index=symbols)


__all__ = ["current_symbol", "to_symbols", "align_to_model", "model_genes", "looks_like_ensembl",
           "looks_like_transcripts", "is_ensembl", "strip_version"]
