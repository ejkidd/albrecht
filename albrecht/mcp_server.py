"""MCP server exposing ALBRECHT to any MCP client (Claude Desktop, Claude Code, Cursor and others)."""
from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from . import tools

Units = Literal["auto", "counts", "cpm", "tpm"]
Format = Literal["auto", "table", "salmon", "kallisto", "star", "featurecounts", "htseq", "rsem", "cellranger"]
Strandedness = Literal["auto", "unstranded", "forward", "reverse"]

server = MCPServer(
    name="albrecht",
    instructions="Leukocyte composition of whole-blood bulk RNA-seq. Reads plain tables and the output of Salmon, "
                 "kallisto, STAR, featureCounts, htseq-count, RSEM and Cell Ranger (a file, or a folder with one "
                 "output per library). Call inspect_expression on new input first and relay its notes, then "
                 "deconvolve. Values are fractions; report them with their table's meaning (see "
                 "describe_model). For the major leukocyte types, quote the leukocytes table.",
)


@server.tool(description=tools.TOOLS[0]["description"])
def deconvolve(path: str, units: Units = "auto", output_dir: str | None = None, format: Format = "auto",
               strandedness: Strandedness = "auto", tx2gene: str | None = None,
               intervals: bool = False) -> dict[str, Any]:
    return tools.run_deconvolution(path, units, output_dir, format, strandedness, tx2gene, intervals)


@server.tool(description=tools.TOOLS[1]["description"])
def inspect_expression(path: str, units: Units = "auto", format: Format = "auto",
                       strandedness: Strandedness = "auto", tx2gene: str | None = None) -> dict[str, Any]:
    return tools.inspect_expression(path, units, format, strandedness, tx2gene)


@server.tool(description=tools.TOOLS[2]["description"])
def describe_model() -> dict[str, Any]:
    return tools.describe_model()


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
