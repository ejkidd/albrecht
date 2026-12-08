"""MCP server exposing ALBRECHT to any MCP client (Claude Desktop, Claude Code, Cursor and others)."""
from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from . import tools

Units = Literal["auto", "counts", "cpm"]
Mode = Literal["single", "batch"]

server = MCPServer(
    name="albrecht",
    instructions="Leukocyte composition of whole-blood bulk RNA-seq. Call inspect_expression on a new file first, "
                 "then deconvolve. Values are fractions; report them with their table's meaning (see "
                 "describe_model). For the major leukocyte types, quote the leukocytes table.",
)


@server.tool(description=tools.TOOLS[0]["description"])
def deconvolve(path: str, units: Units = "auto", output_dir: str | None = None,
               mode: Mode = "single") -> dict[str, Any]:
    return tools.run_deconvolution(path, units, output_dir, mode)


@server.tool(description=tools.TOOLS[1]["description"])
def inspect_expression(path: str, units: Units = "auto") -> dict[str, Any]:
    return tools.inspect_expression(path, units)


@server.tool(description=tools.TOOLS[2]["description"])
def describe_model() -> dict[str, Any]:
    return tools.describe_model()


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
