"""Command line: albrecht run | states | comms | inspect | info | mcp | ask."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, agent, tools
from .core import deconvolve
from .ingest import FORMATS, STRANDEDNESS, UNITS, load


def _load(args):
    loaded = load(args.input, format=args.format, units=args.units, strandedness=args.strandedness,
                  tx2gene=args.tx2gene, allow_raw=args.allow_raw)
    cpm = loaded.cpm
    print(f"{cpm.shape[1]} libraries, {cpm.shape[0]} genes, {loaded.source}, read as {loaded.units}",
          file=sys.stderr)
    for note in loaded.notes:
        print(f"note: {note}", file=sys.stderr)
    return loaded


def _provenance(loaded) -> dict:
    return {"albrecht": __version__, "format": loaded.source, "units_read_as": loaded.units,
            "identifiers": loaded.ids, "notes": loaded.notes, "pipeline_qc": loaded.qc}


def _run(args) -> int:
    loaded = _load(args)
    bounds = None
    if args.intervals:
        from .uncertainty import intervals

        print(f"resampling {args.intervals} times per source for {args.level:.0%} intervals",
              file=sys.stderr)
        bounds = intervals(loaded.cpm, loaded.depth, replicates=args.intervals, level=args.level)
        result = bounds.estimate
    else:
        result = deconvolve(loaded.cpm)
    if args.output is None:
        result.tables()[args.table].to_csv(sys.stdout, float_format="%.6g")
        return 0
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in result.tables().items():
        table.to_csv(out / f"{name}.csv", float_format="%.6g")
    result.genes_filled.to_csv(out / "genes_filled.csv")
    if bounds is not None:
        bounds.long().to_csv(out / "intervals.csv", index=False, float_format="%.6g")
    from . import states

    states.scores(loaded.cpm)[0].to_csv(out / "states.csv", float_format="%.4g")
    states.checks(loaded.cpm).to_csv(out / "checks.csv", float_format="%.4g")
    (out / "input.json").write_text(json.dumps(_provenance(loaded), indent=2, default=str))
    print(f"wrote input.json and {', '.join(sorted(p.name for p in out.glob('*.csv')))} to {out}", file=sys.stderr)
    return 0


def _states(args) -> int:
    from . import states

    loaded = _load(args)
    table = states.scores(loaded.cpm)[0].join(states.checks(loaded.cpm))
    table.to_csv(sys.stdout, float_format="%.4g")
    return 0


def _comms(args) -> int:
    import pandas as pd

    from . import comms

    loaded = _load(args)
    profiles = pd.read_csv(args.reference, sep=None, engine="python", index_col=0)
    fractions = deconvolve(loaded.cpm).lineages
    table = comms.communication(loaded.cpm, fractions, profiles, min_expression=args.min_expression,
                                database=args.database)
    if args.output is None:
        table.groupby("library").head(args.top).to_csv(sys.stdout, index=False, float_format="%.4g")
        return 0
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "interactions.csv", index=False, float_format="%.4g")
    comms.summary(table).to_csv(out / "sender_receiver.csv", index=False, float_format="%.4g")
    print(f"wrote interactions.csv and sender_receiver.csv to {out}", file=sys.stderr)
    return 0


def _inspect(args) -> int:
    loaded = _load(args)
    print(json.dumps(_provenance(loaded), indent=2, default=str))
    return 0


def _info(args) -> int:
    print(json.dumps(tools.describe_model(), indent=2))
    return 0


def _mcp(args) -> int:
    from .mcp_server import main

    main()
    return 0


def _ask(args) -> int:
    def show(name, arguments, is_error):
        status = "failed" if is_error else "ok"
        print(f"[{name}({json.dumps(arguments)}) {status}]", file=sys.stderr)

    print(agent.run(args.question, args.provider, args.model, base_url=args.base_url, on_tool=show))
    return 0


def _input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("input", nargs="+",
                   help="a table (genes x libraries; HGNC symbols or Ensembl IDs), or Salmon, kallisto, STAR, "
                        "featureCounts, htseq-count, RSEM or Cell Ranger output: files, or folders holding one "
                        "output per library")
    p.add_argument("--format", choices=FORMATS, default="auto", help="input format (default: detect)")
    p.add_argument("--units", choices=UNITS, default="auto",
                   help="for plain tables: raw counts, CPM, or detect (default). TPM is refused with a reason.")
    p.add_argument("--strandedness", choices=STRANDEDNESS, default="auto",
                   help="STAR ReadsPerGene column to use (default: infer from the counts)")
    p.add_argument("--tx2gene", help="Salmon/kallisto: transcript-to-gene table or the GTF the index was built from")
    p.add_argument("--allow-raw", action="store_true",
                   help="Cell Ranger: sum a raw matrix (empty droplets included) instead of refusing it")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="albrecht", description="Leukocyte composition of whole-blood bulk RNA-seq.")
    p.add_argument("--version", action="version", version=f"albrecht {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="deconvolve an expression table")
    _input_args(r)
    r.add_argument("-o", "--output", help="folder for leukocytes.csv, lineages.csv, subsets.csv, genes_filled.csv, "
                                          "states.csv, checks.csv and input.json")
    r.add_argument("--intervals", type=int, nargs="?", const=100, default=0, metavar="N",
                   help="add stability intervals from N resamples of reads and marker genes (default 100); "
                        "written to intervals.csv")
    r.add_argument("--level", type=float, default=0.9, help="interval coverage (default 0.9)")
    r.add_argument("--table", choices=("leukocytes", "lineages", "subsets"), default="leukocytes",
                   help="table to print when no output folder is given")
    r.set_defaults(func=_run)

    st = sub.add_parser("states", help="immune-state scores (interferon, granulopoiesis, plasmablasts, ...) and "
                                       "sample checks (globin, mitochondrial share, sex)")
    _input_args(st)
    st.set_defaults(func=_states)

    c = sub.add_parser("comms", help="experimental: ligand-receptor communication potential between lineages "
                                      "(CellPhoneDB v5, downloaded on first use)")
    _input_args(c)
    c.add_argument("--reference", required=True,
                   help="genes x lineages reference profiles (CPM) with columns Neutrophil, B, CD4T, CD8T, NK, Mono")
    c.add_argument("--database", help="folder with CellPhoneDB input tables (default: download and cache)")
    c.add_argument("--min-expression", type=float, default=1.0, help="CPM within a lineage to count a gene")
    c.add_argument("--top", type=int, default=20, help="interactions per library to print without -o")
    c.add_argument("-o", "--output", help="folder for interactions.csv and sender_receiver.csv")
    c.set_defaults(func=_comms)

    n = sub.add_parser("inspect", help="read input and report its format, pipeline QC and identifier mapping")
    _input_args(n)
    n.set_defaults(func=_inspect)

    i = sub.add_parser("info", help="describe the populations and the input the model expects")
    i.set_defaults(func=_info)

    m = sub.add_parser("mcp", help="serve the tools to an MCP client over stdio")
    m.set_defaults(func=_mcp)

    a = sub.add_parser("ask", help="ask a language model a question it answers with ALBRECHT's tools")
    a.add_argument("question")
    a.add_argument("--provider", choices=agent.PROVIDERS, default="anthropic")
    a.add_argument("--model", help="model name; required for every provider except anthropic")
    a.add_argument("--base-url", help="OpenAI-compatible server address (openai and ollama providers)")
    a.set_defaults(func=_ask)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"albrecht: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
