import asyncio
import json
from types import SimpleNamespace

import pytest

from albrecht import agent, cli, tools
from conftest import EXAMPLE


def test_cli_writes_all_tables(tmp_path):
    assert cli.main(["run", str(EXAMPLE), "-o", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.csv"))
    assert names == ["genes_filled.csv", "leukocytes.csv", "lineages.csv", "subsets.csv"]


def test_cli_reports_bad_input(tmp_path, capsys):
    assert cli.main(["run", str(tmp_path / "missing.csv")]) == 1
    assert "albrecht:" in capsys.readouterr().err


def test_tool_returns_per_library_values(tmp_path, counts):
    path = tmp_path / "six.csv"
    counts.iloc[:, :6].to_csv(path)
    text, is_error = tools.call("deconvolve", {"path": str(path)})
    out = json.loads(text)
    assert not is_error
    assert out["libraries"] == 6
    assert set(out["per_library"]) == {"leukocytes", "lineages", "subsets"}


def test_tool_summarises_large_inputs():
    text, is_error = tools.call("deconvolve", {"path": str(EXAMPLE)})
    out = json.loads(text)
    assert not is_error
    assert out["libraries"] == 77
    assert "per_library" not in out and set(out["summary"]) == {"leukocytes", "lineages", "subsets"}


def test_tool_errors_go_back_to_the_model(tmp_path):
    text, is_error = tools.call("deconvolve", {"path": str(tmp_path / "missing.csv")})
    assert is_error and "FileNotFoundError" in json.loads(text)["error"]
    assert tools.call("no_such_tool", {})[1]


def test_mcp_server_serves_the_tools():
    mcp = pytest.importorskip("mcp")
    from albrecht.mcp_server import server

    async def session():
        async with mcp.Client(server) as client:
            listed = {t.name for t in (await client.list_tools()).tools}
            result = await client.call_tool("inspect_expression", {"path": str(EXAMPLE)})
            return listed, result

    listed, result = asyncio.run(session())
    assert listed == {t["name"] for t in tools.TOOLS}
    assert not result.is_error


class FakeChat:
    """Stands in for an OpenAI-compatible server: asks for one tool call, then answers."""

    def __init__(self):
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        if len(self.requests) == 1:
            call = SimpleNamespace(id="call_1", function=SimpleNamespace(
                name="inspect_expression", arguments=json.dumps({"path": str(EXAMPLE)})))
            call.model_dump = lambda: {"id": "call_1", "type": "function",
                                       "function": {"name": call.function.name, "arguments": call.function.arguments}}
            message = SimpleNamespace(content=None, tool_calls=[call])
        else:
            message = SimpleNamespace(content="77 libraries.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_agent_loop_runs_requested_tools(monkeypatch):
    openai = pytest.importorskip("openai")
    chat = FakeChat()
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=chat)))
    seen = []
    answer = agent.run("How many libraries?", provider="ollama", model="any",
                       on_tool=lambda name, args, err: seen.append((name, err)))
    assert answer == "77 libraries."
    assert seen == [("inspect_expression", False)]
    tool_message = chat.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["libraries"] == 77


def test_agent_needs_a_model_for_other_providers():
    with pytest.raises(ValueError, match="name a model"):
        agent.run("hi", provider="openai")
