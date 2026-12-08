"""Reading the outputs of common RNA-seq pipelines into counts per million over HGNC symbols.

Supported, detected from the path and the file contents:

=============  ======================================================================================================
table          CSV/TSV, genes x libraries, raw counts or CPM; HGNC symbols or Ensembl gene IDs as row names. nf-core
               merged tables (``gene_id``, ``gene_name`` columns) are recognised.
salmon         ``quant.sf`` (transcripts) or ``quant.genes.sf``; one directory per library.
kallisto       ``abundance.tsv``; one directory per library.
star           ``ReadsPerGene.out.tab`` from ``--quantMode GeneCounts``; strandedness is inferred.
featurecounts  featureCounts output (``#`` command line, then Geneid, Chr, Start, End, Strand, Length, libraries).
htseq          htseq-count output (gene, count; ``__no_feature`` and other ``__`` rows at the end).
rsem           ``*.genes.results``.
cellranger     ``filtered_feature_bc_matrix`` (directory or ``.h5``) from Cell Ranger ``count`` or ``multi``;
               summed over cells to one pseudobulk library per sample.
=============  ======================================================================================================

The choices made on the way, each a common source of silent error:

* Counts per million are computed over every feature the quantifier assigned reads to, *before* identifiers are
  mapped to symbols, so genes without an HGNC symbol still count towards the library size.
* Transcript-level estimates (Salmon, kallisto) are summed to genes as estimated read counts (``NumReads``,
  ``est_counts``), never as TPM: TPM divides by transcript length and is not CPM.
* STAR writes three count columns. The stranded columns are compared over all genes: a library is called stranded
  when one column holds at least 80% of the stranded reads (dUTP / TruSeq Stranded is ``reverse``), unstranded
  when neither holds more than 60%, and the unstranded column is used with a warning in between.
* Cell Ranger matrices are summed over the cells Cell Ranger called (the filtered matrix). Raw matrices include
  empty droplets and are refused unless asked for. Only "Gene Expression" features are kept, so antibody and
  CRISPR features do not inflate the library size.
* Ensembl IDs lose their version and GENCODE ``_PAR_Y`` copies are merged into their gene before mapping.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import genes

FORMATS = ("auto", "table", "salmon", "kallisto", "star", "featurecounts", "htseq", "rsem", "cellranger")
STRANDEDNESS = ("auto", "unstranded", "forward", "reverse")
UNITS = ("auto", "counts", "cpm", "tpm")

STAR_SPECIAL = ("N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous")
STRANDED_CALL = 0.80
UNSTRANDED_CALL = 0.60
MIN_MAPPED_PERCENT = 50.0


@dataclass
class Loaded:
    """Expression ready for :func:`albrecht.deconvolve`.

    cpm      linear CPM, HGNC symbols x libraries, computed over all features the quantifier reported
    source   the format read
    units    what the values were before conversion (counts, cpm, estimated counts)
    notes    decisions and warnings worth showing the user
    qc       per-library details from the pipeline (mapping rate, strandedness, cells, ...)
    ids      how row identifiers were resolved
    depth    reads (or UMIs) per library when the input held counts, else None
    """

    cpm: pd.DataFrame
    source: str
    units: str
    notes: list[str] = field(default_factory=list)
    qc: dict[str, dict] = field(default_factory=dict)
    ids: dict[str, int] = field(default_factory=dict)
    depth: pd.Series | None = None


# ------------------------------------------------------------------------------------------------ helpers

def _open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def _head(path: Path, n: int = 5) -> list[str]:
    with _open_text(path) as fh:
        return [fh.readline().rstrip("\n") for _ in range(n)]


def _library_name(path: Path, generic: tuple[str, ...] = ()) -> str:
    """A library name from a pipeline output path: the nearest directory that is not a generic one."""
    for parent in [path.parent, *path.parent.parents]:
        name = parent.name
        if name and name.lower() not in generic:
            return name
    return path.stem


def _cpm(counts: pd.DataFrame) -> pd.DataFrame:
    totals = counts.sum(axis=0, min_count=1)
    empty = totals.index[~(totals > 0)]
    if len(empty):
        raise ValueError(f"libraries with no assigned reads: {list(map(str, empty))}")
    return counts / totals * 1e6


def _combine(parts: list[pd.Series]) -> pd.DataFrame:
    names = [p.name for p in parts]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"two inputs give the same library name {dupes}; rename the folders so each is unique")
    return pd.concat(parts, axis=1)


def _units_of(df: pd.DataFrame) -> str:
    X = df.to_numpy(dtype=float)
    finite = X[np.isfinite(X)]
    if finite.size and np.all(finite == np.round(finite)):
        return "counts"
    sums = np.nansum(X, axis=0)
    if np.all(np.abs(sums - 1e6) <= 1e3):
        return "cpm"  # TPM also sums to a million; the caller must say so
    raise ValueError("cannot tell whether the table holds counts or CPM: values are not integers and libraries do "
                     "not sum to one million; pass units='counts' or units='cpm'")


def read_tx2gene(path: str | Path) -> pd.Series:
    """Transcript to gene map from a two- or three-column table (transcript, gene[, symbol]) or a GTF."""
    path = Path(path)
    name = path.name.lower().removesuffix(".gz")
    if name.endswith((".gtf", ".gff", ".gff3")):
        pat = re.compile(r'(transcript_id|gene_id|gene_name)[ =]"?([^";]+)"?')
        rows = {}
        with _open_text(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                cols = line.split("\t", 9)
                if len(cols) < 9 or cols[2] != "transcript":
                    continue
                attrs = dict(pat.findall(cols[8]))
                if "transcript_id" in attrs and "gene_id" in attrs:
                    rows[attrs["transcript_id"]] = attrs["gene_id"]
        s = pd.Series(rows)
    else:
        sep = "," if name.endswith(".csv") else "\t"
        df = pd.read_csv(path, sep=sep, header=None, dtype=str, comment="#")
        if not str(df.iloc[0, 0]).startswith(("ENST", "ENSMUST")) and df.shape[0] > 1:
            df = df.iloc[1:]  # header row
        s = pd.Series(df.iloc[:, 1].to_numpy(), index=df.iloc[:, 0].to_numpy())
    if s.empty:
        raise ValueError(f"no transcript-to-gene pairs in {path}")
    s.index = s.index.str.replace(r"\.\d+$", "", regex=True)
    return s[~s.index.duplicated()]


def _transcripts_to_genes(names: pd.Index, tx2gene: pd.Series | None) -> tuple[pd.Index, str]:
    """Gene label for each transcript name and how it was found."""
    names = names.astype(str)
    if names.str.contains("|", regex=False).mean() > 0.5:
        # GENCODE FASTA headers kept whole: ENST|ENSG|OTTHUMG|OTTHUMT|tx name|gene name|length|biotype|
        parts = names.str.split("|")
        return pd.Index([p[1] if len(p) > 1 and p[1] else p[0] for p in parts]), "GENCODE transcript headers"
    if tx2gene is not None:
        key = names.str.replace(r"\.\d+$", "", regex=True)
        mapped = key.map(tx2gene)
        if pd.isna(mapped).mean() > 0.5:
            raise ValueError("the transcript-to-gene map covers fewer than half of the transcripts; check it was "
                             "built from the same annotation as the index")
        return pd.Index(np.where(pd.isna(mapped), key, mapped)), "transcript-to-gene map"
    if genes.looks_like_transcripts(names):
        raise ValueError(
            "transcript IDs without gene IDs: pass a transcript-to-gene map (tx2gene, or the GTF the index was "
            "built from), or index a GENCODE transcriptome without --gencode so the headers carry the gene")
    return names, "gene-level names"


# ------------------------------------------------------------------------------------------------ formats

def _read_salmon(path: Path, tx2gene: pd.Series | None, notes: list[str]) -> tuple[pd.Series, dict]:
    df = pd.read_csv(path, sep="\t", index_col=0)
    if "NumReads" not in df.columns:
        raise ValueError(f"{path} has no NumReads column; is it Salmon output?")
    name = _library_name(path, ("quant", "quants", "salmon", "salmon_quant"))
    if path.name.startswith("quant.genes"):
        gene_ids, how = df.index.astype(str), "gene-level names"
    else:
        gene_ids, how = _transcripts_to_genes(df.index, tx2gene)
    counts = pd.Series(df["NumReads"].to_numpy(dtype=float), index=gene_ids).groupby(level=0).sum()
    counts.name = name
    qc: dict = {"file": str(path), "transcripts_to_genes": how}
    meta = path.parent / "aux_info" / "meta_info.json"
    if meta.is_file():
        m = json.loads(meta.read_text())
        qc["percent_mapped"] = round(float(m.get("percent_mapped", np.nan)), 2)
        qc["reads_processed"] = m.get("num_processed")
        if qc["percent_mapped"] < MIN_MAPPED_PERCENT:
            notes.append(f"{name}: Salmon mapped only {qc['percent_mapped']}% of reads")
    lib = path.parent / "lib_format_counts.json"
    if lib.is_file():
        f = json.loads(lib.read_text())
        qc["library_type"] = f.get("expected_format")
        qc["compatible_fragment_ratio"] = f.get("compatible_fragment_ratio")
    return counts, qc


def _read_kallisto(path: Path, tx2gene: pd.Series | None, notes: list[str]) -> tuple[pd.Series, dict]:
    df = pd.read_csv(path, sep="\t", index_col=0)
    if "est_counts" not in df.columns:
        raise ValueError(f"{path} has no est_counts column; is it kallisto output?")
    gene_ids, how = _transcripts_to_genes(df.index, tx2gene)
    counts = pd.Series(df["est_counts"].to_numpy(dtype=float), index=gene_ids).groupby(level=0).sum()
    counts.name = _library_name(path, ("kallisto", "quant"))
    qc: dict = {"file": str(path), "transcripts_to_genes": how}
    run = path.parent / "run_info.json"
    if run.is_file():
        r = json.loads(run.read_text())
        qc["percent_mapped"] = r.get("p_pseudoaligned")
        if qc["percent_mapped"] is not None and qc["percent_mapped"] < MIN_MAPPED_PERCENT:
            notes.append(f"{counts.name}: kallisto pseudoaligned only {qc['percent_mapped']}% of reads")
    return counts, qc


def star_strandedness(tab: pd.DataFrame) -> tuple[str, float]:
    """('forward' | 'reverse' | 'unstranded' | 'unclear', share of stranded reads in the forward column)."""
    g = tab.loc[~tab.index.isin(STAR_SPECIAL)]
    fwd, rev = float(g.iloc[:, 1].sum()), float(g.iloc[:, 2].sum())
    share = fwd / (fwd + rev) if fwd + rev > 0 else 0.5
    if share >= STRANDED_CALL:
        return "forward", share
    if share <= 1 - STRANDED_CALL:
        return "reverse", share
    if max(share, 1 - share) <= UNSTRANDED_CALL:
        return "unstranded", share
    return "unclear", share


def _read_star(path: Path, strandedness: str, notes: list[str]) -> tuple[pd.Series, dict]:
    tab = pd.read_csv(path, sep="\t", header=None, index_col=0)
    if tab.shape[1] != 3:
        raise ValueError(f"{path} does not have STAR's four ReadsPerGene columns")
    stem = path.name.split("ReadsPerGene")[0].rstrip("._-")
    name = stem or _library_name(path, ("star", "align", "aligned"))
    called, share = star_strandedness(tab)
    use = strandedness if strandedness != "auto" else ("unstranded" if called == "unclear" else called)
    if strandedness == "auto" and called == "unclear":
        notes.append(f"{name}: strandedness unclear ({share:.0%} of stranded reads on the forward strand); "
                     "used the unstranded column. Pass strandedness to choose.")
    elif strandedness != "auto" and called not in (strandedness, "unclear"):
        notes.append(f"{name}: told {strandedness} but the counts look {called} ({share:.0%} forward)")
    column = {"unstranded": 1, "forward": 2, "reverse": 3}[use]
    g = tab.loc[~tab.index.isin(STAR_SPECIAL)].iloc[:, column - 1]
    counts = g.astype(float)
    counts.name = name
    qc = {"file": str(path), "strandedness_inferred": called, "forward_share": round(share, 3),
          "column_used": use,
          "reads_assigned": int(g.sum()),
          "reads_no_feature": int(tab.loc["N_noFeature"].iloc[column - 1]) if "N_noFeature" in tab.index else None}
    log = path.with_name(path.name.replace("ReadsPerGene.out.tab", "Log.final.out"))
    if log.is_file() and log != path:
        for line in log.read_text().splitlines():
            if "Uniquely mapped reads %" in line:
                qc["uniquely_mapped_percent"] = float(line.split("|")[1].strip().rstrip("%"))
                if qc["uniquely_mapped_percent"] < MIN_MAPPED_PERCENT:
                    notes.append(f"{name}: STAR uniquely mapped only {qc['uniquely_mapped_percent']}% of reads")
    return counts, qc


_BAM_SUFFIX = re.compile(r"(\.Aligned\.sortedByCoord\.out|Aligned\.sortedByCoord\.out|\.sorted|\.markdup|\.dedup)*"
                         r"\.bam$")


def _read_featurecounts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", comment="#", index_col=0)
    meta = ["Chr", "Start", "End", "Strand", "Length"]
    df = df.drop(columns=[c for c in meta if c in df.columns])
    df.columns = [_BAM_SUFFIX.sub("", Path(c).name) for c in df.columns]
    return df.astype(float)


def _read_htseq(path: Path) -> pd.Series:
    df = pd.read_csv(path, sep="\t", header=None, index_col=0)
    s = df.iloc[:, 0]
    s = s[~s.index.astype(str).str.startswith("__")].astype(float)
    s.name = re.sub(r"(\.htseq)?(\.counts?)?(\.txt|\.tsv)?(\.gz)?$", "", path.name) or _library_name(path)
    return s


def _read_rsem(path: Path) -> pd.Series:
    df = pd.read_csv(path, sep="\t", index_col=0)
    if "expected_count" not in df.columns:
        raise ValueError(f"{path} has no expected_count column; is it RSEM output?")
    s = df["expected_count"].astype(float)
    s.name = path.name.split(".genes.results")[0]
    return s


def _cellranger_name(path: Path) -> str:
    parts = path.parts
    if "per_sample_outs" in parts:
        return parts[parts.index("per_sample_outs") + 1]
    if "outs" in parts:
        return parts[parts.index("outs") - 1]
    return _library_name(path, ("outs", "filtered_feature_bc_matrix", "sample_filtered_feature_bc_matrix",
                                "count"))


def _read_cellranger_matrix(path: Path):
    """(features x barcodes sparse counts, Gene Expression only; labels; barcodes; features dropped).

    Labels are Ensembl IDs where HGNC knows them, the feature name otherwise.
    """
    from scipy import sparse

    path = Path(path)
    if path.is_dir() or path.suffix != ".h5":
        from scipy.io import mmread

        d = path if path.is_dir() else path.parent

        def find(*names):
            for n in names:
                for ext in ("", ".gz"):
                    if (d / (n + ext)).is_file():
                        return d / (n + ext)
            raise ValueError(f"{d} lacks {names[0]}")

        mtx = find("matrix.mtx")
        with (gzip.open(mtx, "rb") if mtx.suffix == ".gz" else open(mtx, "rb")) as fh:
            M = (mmread(fh, spmatrix=False) if "spmatrix" in mmread.__code__.co_varnames else mmread(fh))
        M = sparse.csr_matrix(M)
        feats = pd.read_csv(find("features.tsv", "genes.tsv"), sep="\t", header=None, dtype=str)
        ids, symbols = feats.iloc[:, 0].to_numpy(), feats.iloc[:, 1].to_numpy()
        ftype = feats.iloc[:, 2].to_numpy() if feats.shape[1] > 2 else np.array(["Gene Expression"] * len(feats))
        barcodes = pd.read_csv(find("barcodes.tsv"), header=None, dtype=str).iloc[:, 0].tolist()
    else:
        try:
            import h5py
        except ImportError as exc:
            raise ValueError("reading Cell Ranger .h5 needs h5py (pip install 'albrecht[h5]'), or point at the "
                             "filtered_feature_bc_matrix directory instead") from exc
        with h5py.File(path, "r") as f:
            g = f["matrix"]
            shape = tuple(g["shape"][()])
            M = sparse.csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=shape).tocsr()
            ids = g["features/id"][()].astype(str)
            symbols = g["features/name"][()].astype(str)
            ftype = g["features/feature_type"][()].astype(str)
            barcodes = g["barcodes"][()].astype(str).tolist() if "barcodes" in g else [str(i) for i in
                                                                                       range(shape[1])]
    keep = ftype == "Gene Expression"
    labels = [i if genes.current_symbol(i) != genes.strip_version(i) else s
              for i, s in zip(ids[keep], symbols[keep])]
    return M[np.flatnonzero(keep)], labels, barcodes, int((~keep).sum())


def _read_cellranger(path: Path, allow_raw: bool, notes: list[str]) -> tuple[pd.Series, dict]:
    raw = "raw_feature_bc_matrix" in str(path)
    if raw and not allow_raw:
        raise ValueError(f"{path} is a raw matrix: it includes empty droplets, whose ambient RNA would be counted "
                         "as cells. Use filtered_feature_bc_matrix, or pass allow_raw to sum it anyway.")
    M, labels, barcodes, dropped = _read_cellranger_matrix(path)
    totals = np.asarray(M.sum(axis=1)).ravel()
    n_cells = M.shape[1]
    name = _cellranger_name(path)
    counts = pd.Series(totals.astype(float), index=labels).groupby(level=0).sum()
    counts.name = name
    qc = {"file": str(path), "cells": int(n_cells), "umis": int(totals.sum()),
          "median_umis_per_cell": float(np.median(np.asarray(M.sum(axis=0)).ravel())) if n_cells else None,
          "non_gene_expression_features_dropped": dropped}
    if n_cells < 500:
        notes.append(f"{name}: only {n_cells} cells; the pseudobulk is noisy")
    return counts, qc


CELLRANGER_NOTE = ("Cell Ranger pseudobulk: droplet single-cell RNA-seq captures neutrophils poorly (little RNA, "
                   "high RNase), and PBMC preparations remove them, so neutrophil fractions from a pseudobulk are "
                   "biased low and the whole-blood model is outside its training domain. Treat mononuclear subsets "
                   "as the more reliable output.")


# ------------------------------------------------------------------------------------------------ discovery

def _kind_of_file(p: Path) -> str | None:
    n = p.name.lower()
    if n in ("quant.sf", "quant.sf.gz", "quant.genes.sf", "quant.genes.sf.gz"):
        return "salmon"
    if n in ("abundance.tsv", "abundance.tsv.gz"):
        return "kallisto"
    if n.endswith(("readspergene.out.tab", "readspergene.out.tab.gz")):
        return "star"
    if n.endswith((".genes.results", ".genes.results.gz")):
        return "rsem"
    if n.endswith(".h5") and "feature_bc_matrix" in n:
        return "cellranger"
    if n.startswith(("matrix.mtx",)) and "feature_bc_matrix" in str(p.parent):
        return "cellranger"
    head = _head(p, 2)
    if head[0].startswith("# Program:featureCounts") or head[0].startswith("Geneid\tChr\tStart"):
        return "featurecounts"
    cols = head[0].split("\t")
    if len(cols) == 2 and cols[1].isdigit() and not head[0].startswith("gene"):
        return "htseq"
    return None


def discover(path: str | Path, fmt: str = "auto") -> tuple[str, list[Path]]:
    """(format, files) for a file or a folder of pipeline outputs."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"no such file or folder: {path}")
    if path.is_file():
        kind = _kind_of_file(path) if fmt == "auto" else fmt
        if kind == "cellranger" and path.suffix != ".h5":
            return kind, [path.parent]
        return kind or "table", [path]
    if (path / "matrix.mtx.gz").is_file() or (path / "matrix.mtx").is_file():
        return "cellranger", [path]
    found: dict[str, list[Path]] = {}
    for p in sorted(path.rglob("*")):
        if len(p.relative_to(path).parts) > 7 or not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(path).parts):
            continue
        n = p.name.lower()
        kind = None
        if n in ("quant.sf", "quant.sf.gz"):
            kind = "salmon"
        elif n in ("quant.genes.sf", "quant.genes.sf.gz") and not (p.parent / "quant.sf").exists():
            kind = "salmon"
        elif n in ("abundance.tsv", "abundance.tsv.gz"):
            kind = "kallisto"
        elif "readspergene.out.tab" in n:
            kind = "star"
        elif n.endswith((".genes.results", ".genes.results.gz")):
            kind = "rsem"
        elif n.startswith("matrix.mtx") and p.parent.name.endswith("filtered_feature_bc_matrix"):
            kind = "cellranger"
            p = p.parent
        elif n.endswith("filtered_feature_bc_matrix.h5") and not (p.parent / p.name[:-3]).is_dir():
            kind = "cellranger"
        if kind and (fmt == "auto" or fmt == kind):
            found.setdefault(kind, []).append(p)
    if not found:
        raise ValueError(f"found no Salmon, kallisto, STAR, RSEM or Cell Ranger output under {path}; pass a table "
                         "file instead")
    if len(found) > 1:
        summary = ", ".join(f"{k} ({len(v)})" for k, v in found.items())
        raise ValueError(f"{path} holds outputs of several pipelines: {summary}; pass format to choose one")
    kind, files = next(iter(found.items()))
    return kind, sorted(set(files))


# ------------------------------------------------------------------------------------------------ entry point

def _table(path: Path, units: str, notes: list[str]) -> tuple[pd.DataFrame, str]:
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    sep = "\t" if suffixes and suffixes[-1] in (".tsv", ".txt", ".tab") else ","
    df = pd.read_csv(path, sep=sep, index_col=0)
    df.index = df.index.astype(str).str.strip()
    lower = [str(c).lower() for c in df.columns]
    if df.index.name and str(df.index.name).lower() in ("gene_id", "geneid") and lower and lower[0] in (
            "gene_name", "gene_symbol", "symbol"):
        # nf-core style: gene_id, gene_name, libraries. Keep the ID where HGNC knows it, else the name.
        names = df.iloc[:, 0].astype(str)
        df = df.iloc[:, 1:]
        df.index = [i if genes.current_symbol(i) != genes.strip_version(i) else n for i, n in zip(df.index, names)]
        notes.append("nf-core style table: gene_id used, gene_name where HGNC has no match for the ID")
    df = df.apply(pd.to_numeric, errors="raise")
    if units == "tpm":
        raise ValueError(
            "TPM is not CPM: it divides each gene by its transcript length, which shifts every marker by a "
            "different factor. Give the read counts the TPM came from (Salmon quant.sf, RSEM genes.results and "
            "kallisto abundance.tsv carry them) or a counts table.")
    read_as = _units_of(df) if units == "auto" else units
    return df, read_as


def load(paths: str | Path | list[str | Path], format: str = "auto", units: str = "auto",
         strandedness: str = "auto", tx2gene: str | Path | None = None, allow_raw: bool = False) -> Loaded:
    """Read one or more pipeline outputs (files or folders) into CPM over HGNC symbols."""
    if format not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    if strandedness not in STRANDEDNESS:
        raise ValueError(f"strandedness must be one of {STRANDEDNESS}")
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}")
    if isinstance(paths, (str, Path)):
        paths = [paths]
    t2g = read_tx2gene(tx2gene) if tx2gene else None
    notes: list[str] = []
    qc: dict[str, dict] = {}
    frames: list[pd.DataFrame] = []
    depths: list[pd.Series | None] = []
    kinds = set()
    read_as = "counts"
    for path in paths:
        kind, files = discover(path, format)
        kinds.add(kind)
        if kind == "table":
            df, read_as = _table(files[0], units, notes)
            frames.append(df if read_as == "cpm" else _cpm(df))
            depths.append(None if read_as == "cpm" else df.sum(axis=0))
            continue
        if kind == "featurecounts":
            df = _read_featurecounts(files[0])
            frames.append(_cpm(df))
            depths.append(df.sum(axis=0))
            continue
        parts = []
        for f in files:
            if kind == "salmon":
                s, q = _read_salmon(f, t2g, notes)
            elif kind == "kallisto":
                s, q = _read_kallisto(f, t2g, notes)
            elif kind == "star":
                s, q = _read_star(f, strandedness, notes)
            elif kind == "cellranger":
                s, q = _read_cellranger(f, allow_raw, notes)
            elif kind == "htseq":
                s, q = _read_htseq(f), {"file": str(f)}
            elif kind == "rsem":
                s, q = _read_rsem(f), {"file": str(f)}
            else:
                raise ValueError(f"unknown format {kind}")
            qc[str(s.name)] = q
            parts.append(s)
        combined = _combine(parts)
        frames.append(_cpm(combined))
        depths.append(combined.sum(axis=0))
        read_as = "estimated counts" if kind in ("salmon", "kallisto", "rsem") else "counts"
    if len(kinds) > 1:
        notes.append(f"libraries come from different pipelines ({', '.join(sorted(kinds))}); compare them with care")
    if "cellranger" in kinds:
        notes.append(CELLRANGER_NOTE)
    stranded = {q.get("column_used") for q in qc.values() if "column_used" in q}
    if len(stranded) > 1:
        notes.append(f"STAR libraries differ in strandedness ({', '.join(sorted(stranded))})")
    cpm = frames[0] if len(frames) == 1 else pd.concat(frames, axis=1)
    if cpm.columns.duplicated().any():
        raise ValueError(f"duplicate library names: {sorted(set(cpm.columns[cpm.columns.duplicated()]))}")
    cpm, ids = genes.to_symbols(cpm, keep=genes.model_genes())
    cpm, aligned = genes.align_to_model(cpm, genes.model_genes())
    ids["supplied_under_training_name"] = len(aligned)
    if ids.get("unmapped_ensembl"):
        notes.append(f"{ids['unmapped_ensembl']} Ensembl IDs have no HGNC symbol (mostly novel lncRNAs and "
                     "pseudogenes); they still count towards library size")
    cpm.columns = cpm.columns.astype(str)
    depth = None if any(d is None for d in depths) else pd.concat(depths)
    if depth is not None:
        depth.index = depth.index.astype(str)
    return Loaded(cpm=cpm, source="+".join(sorted(kinds)), units=read_as, notes=notes, qc=qc, ids=ids, depth=depth)
