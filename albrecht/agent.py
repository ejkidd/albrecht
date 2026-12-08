"""Let a language model from any provider answer questions by calling ALBRECHT's tools.

Each provider runs the same loop in its own message format: send the conversation with the tool definitions, run
whatever tools the model asks for, send the results back, and stop when the model answers in text.

    from albrecht.agent import run
    print(run("What fraction of leukocytes are neutrophils in counts.csv?", provider="anthropic"))

Providers and the credentials they read:
    anthropic  ANTHROPIC_API_KEY or an `ant auth login` profile
    openai     OPENAI_API_KEY; base_url points it at any OpenAI-compatible server (vLLM, LM Studio, OpenRouter)
    ollama     a local Ollama server, http://localhost:11434 by default
    gemini     GEMINI_API_KEY or GOOGLE_API_KEY
"""
from __future__ import annotations

import json
from typing import Callable

from . import tools

SYSTEM = (
    "You analyse whole-blood bulk RNA-seq with ALBRECHT, a leukocyte deconvolution method. Use the tools to "
    "inspect and deconvolve the files the user names; never estimate a composition yourself. For neutrophils, "
    "lymphocytes, monocytes, eosinophils and basophils quote the leukocytes table unless the user asks for "
    "lineages. Report fractions as percentages with the table they come from, and pass on any limitation that "
    "applies to the input."
)
PROVIDERS = ("anthropic", "openai", "ollama", "gemini")
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5"}
OLLAMA_URL = "http://localhost:11434/v1"

Log = Callable[[str, dict, bool], None]


class TurnLimit(RuntimeError):
    pass


def _quiet(name: str, arguments: dict, is_error: bool) -> None:
    pass


def run(prompt: str, provider: str = "anthropic", model: str | None = None, *, base_url: str | None = None,
        max_turns: int = 10, on_tool: Log = _quiet) -> str:
    """The model's final answer to `prompt`. on_tool(name, arguments, is_error) is called after each tool call."""
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}")
    model = model or DEFAULT_MODELS.get(provider)
    if not model:
        raise ValueError(f"name a model for provider {provider!r}")
    if provider == "anthropic":
        return _anthropic(prompt, model, max_turns, on_tool)
    if provider == "gemini":
        return _gemini(prompt, model, max_turns, on_tool)
    if provider == "ollama":
        base_url = base_url or OLLAMA_URL
    return _openai(prompt, model, base_url, max_turns, on_tool)


def _call(name: str, arguments: dict, on_tool: Log) -> tuple[str, bool]:
    text, is_error = tools.call(name, arguments)
    on_tool(name, arguments, is_error)
    return text, is_error


def _anthropic(prompt, model, max_turns, on_tool):
    import anthropic

    client = anthropic.Anthropic()
    specs = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
             for t in tools.TOOLS]
    messages = [{"role": "user", "content": prompt}]
    for _ in range(max_turns):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            tools=specs,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"the model declined the request ({response.stop_details})")
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            return "".join(b.text for b in response.content if b.type == "text")
        results = []
        for block in calls:
            text, is_error = _call(block.name, block.input, on_tool)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    raise TurnLimit(f"no answer after {max_turns} turns")


def _openai(prompt, model, base_url, max_turns, on_tool):
    from openai import OpenAI

    # Ollama and most local servers ignore the key but the client requires one
    client = OpenAI(base_url=base_url, api_key="local") if base_url == OLLAMA_URL else OpenAI(base_url=base_url)
    specs = [{"type": "function",
              "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
             for t in tools.TOOLS]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    for _ in range(max_turns):
        message = client.chat.completions.create(model=model, messages=messages, tools=specs).choices[0].message
        if not message.tool_calls:
            return message.content or ""
        messages.append({"role": "assistant", "content": message.content,
                         "tool_calls": [c.model_dump() for c in message.tool_calls]})
        for c in message.tool_calls:
            try:
                arguments = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                text = json.dumps({"error": f"arguments are not valid JSON: {exc}"})
            else:
                text, _ = _call(c.function.name, arguments, on_tool)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
    raise TurnLimit(f"no answer after {max_turns} turns")


def _gemini(prompt, model, max_turns, on_tool):
    from google import genai
    from google.genai import types

    client = genai.Client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["parameters"])
            for t in tools.TOOLS])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    for _ in range(max_turns):
        response = client.models.generate_content(model=model, contents=contents, config=config)
        calls = response.function_calls
        if not calls:
            return response.text or ""
        contents.append(response.candidates[0].content)
        parts = []
        for c in calls:
            text, is_error = _call(c.name, dict(c.args or {}), on_tool)
            payload = json.loads(text)
            parts.append(types.Part.from_function_response(
                name=c.name, id=c.id, response=payload if is_error else {"output": payload}))
        contents.append(types.Content(role="user", parts=parts))
    raise TurnLimit(f"no answer after {max_turns} turns")
