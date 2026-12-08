"""Command line: albrecht run | info | mcp | ask."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, agent, tools
from .core import MODES, deconvolve
from .io import UNITS, read_expression, to_cpm


def _run(args) -> int:
    cpm, units = to_cpm(read_expression(args.input), args.units)
    print(f"{cpm.shape[1]} libraries, {cpm.shape[0]} genes, read as {units}", file=sys.stderr)
    result = deconvolve(cpm, args.mode)
    if args.output is None:
        result.tables()[args.table].to_csv(sys.stdout, float_format="%.6g")
        return 0
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in result.tables().items():
        table.to_csv(out / f"{name}.csv", float_format="%.6g")
    result.genes_filled.to_csv(out / "genes_filled.csv")
    print(f"wrote {', '.join(sorted(p.name for p in out.glob('*.csv')))} to {out}", file=sys.stderr)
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


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="albrecht", description="Leukocyte composition of whole-blood bulk RNA-seq.")
    p.add_argument("--version", action="version", version=f"albrecht {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="deconvolve an expression table")
    r.add_argument("input", help="CSV or TSV, genes as rows (HGNC symbols), libraries as columns")
    r.add_argument("-o", "--output", help="folder for leukocytes.csv, lineages.csv, subsets.csv, genes_filled.csv")
    r.add_argument("--units", choices=UNITS, default="auto", help="raw counts, CPM, or detect (default)")
    r.add_argument("--mode", choices=MODES, default="single",
                   help="single: each library on its own (default). batch: the file is one cohort of at least 10 "
                        "libraries processed together; neutrophils, lymphocytes and monocytes use the batch model")
    r.add_argument("--table", choices=("leukocytes", "lineages", "subsets"), default="leukocytes",
                   help="table to print when no output folder is given")
    r.set_defaults(func=_run)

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
