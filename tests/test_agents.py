"""Runs both agents against a scripted Ollama client, no server needed."""

import asyncio
import json
import logging
from types import SimpleNamespace

import ollama
import pytest
from pydantic import BaseModel

from pyagentkit import (
    Agent,
    AgentDependencies,
    AsyncAgent,
    ExceptionEnvironmentError,
    ExceptionMaxStepsExceeded,
    ExceptionToolRetriesExhausted,
    ToolResult,
    ToolReturnValue,
)
from pyagentkit._helpers import coerce_params, is_model_available, strip_code_fence

FINAL = json.dumps({"response": {"type": "final", "message": "done"}})


def call(name, **params):
    return json.dumps(
        {
            "response": {
                "type": "tool_call",
                "message": "calling",
                "tool_call": {
                    "name": name,
                    "params": [{"name": k, "value": v} for k, v in params.items()],
                },
            }
        }
    )


def success(content="ok"):
    return ToolResult(return_value=ToolReturnValue.success, content=content)


def add(a: int, b: int) -> ToolResult:
    """Add two integers."""
    return success(str(a + b))


class Harness:
    """Drives either agent class through the same synchronous interface"""

    def __init__(self, cls):
        self.cls = cls
        self.replies = [FINAL]
        self.calls = 0
        self.models = ["m:latest"]
        self.agents = []

    def _chat(self, **_):
        # The last reply repeats; the cap keeps a regression from hanging the tests
        self.calls += 1
        assert self.calls < 500, "runaway agent loop"
        content = self.replies[min(self.calls, len(self.replies)) - 1]
        return SimpleNamespace(
            prompt_eval_count=1,
            eval_count=1,
            message=SimpleNamespace(content=content, thinking=None),
        )

    def client(self, host=None):
        def list_models():
            return {"models": [{"model": m} for m in self.models]}

        if self.cls is Agent:
            return SimpleNamespace(list=list_models, chat=self._chat)

        async def async_list():
            return list_models()

        async def async_chat(**kwargs):
            return self._chat(**kwargs)

        return SimpleNamespace(list=async_list, chat=async_chat)

    def agent(self, *replies, tool=None, approval=False, **kwargs):
        self.replies = list(replies) or [FINAL]
        kwargs = {"llm_name": "m", **kwargs}
        if self.cls is Agent:
            agent = Agent(**kwargs)
        else:
            agent = asyncio.run(AsyncAgent.create(**kwargs))
        self.agents.append(agent)
        if tool:
            agent.add_tool(tool, requires_approval=approval)
        return agent

    def ask(self, agent, **kwargs):
        result = agent.handle_response("task", **kwargs)
        return result if self.cls is Agent else asyncio.run(result)


@pytest.fixture(params=[Agent, AsyncAgent], ids=["sync", "async"])
def harness(request, monkeypatch):
    h = Harness(request.param)
    name = "Client" if request.param is Agent else "AsyncClient"
    monkeypatch.setattr(ollama, name, h.client)
    yield h
    for agent in h.agents:
        agent.dispose()


# --- Code fences ---


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        '```json\r\n{"a": 1}\r\n```',
        '```json {"a": 1}```',
        '```{"a": 1}```',
        '  ```json\n{"a": 1}\n```  ',
        '```json\n{"a": 1}',
        '{"a": 1}',
    ],
)
def test_strip_code_fence(text):
    assert strip_code_fence(text) == '{"a": 1}'


def test_strip_code_fence_keeps_inner_content():
    inner = '{"code": "```py\\nx\\n```",\n "b": 2}'
    assert strip_code_fence(inner) == inner
    assert strip_code_fence(f"```json\n{inner}\n```") == inner


def test_fenced_response_is_accepted_first_time(harness):
    agent = harness.agent(f"```json\n{FINAL}\n```")
    assert harness.ask(agent).response.message == "done"
    assert harness.calls == 1


# --- Loop limits ---


def test_max_steps_stops_successful_tool_loop(harness):
    agent = harness.agent(call("add", a=1, b=2), tool=add, max_steps=5)
    with pytest.raises(ExceptionMaxStepsExceeded) as exc:
        harness.ask(agent)
    assert exc.value.max_steps == 5
    assert harness.calls == 5


def test_default_max_steps_is_bounded(harness):
    agent = harness.agent(call("add", a=1, b=2), tool=add)
    with pytest.raises(ExceptionMaxStepsExceeded):
        harness.ask(agent)
    assert harness.calls == 50


def test_finishing_on_the_last_step_is_allowed(harness):
    agent = harness.agent(call("add", a=1, b=2), FINAL, tool=add, max_steps=2)
    assert harness.ask(agent).response.message == "done"


def test_max_steps_none_is_unlimited(harness):
    replies = [call("add", a=1, b=2)] * 60 + [FINAL]
    agent = harness.agent(*replies, tool=add, max_steps=None)
    assert harness.ask(agent).response.message == "done"


def test_max_steps_applies_per_request(harness):
    agent = harness.agent(FINAL, max_steps=1)
    harness.ask(agent)
    harness.ask(agent)


def test_rejected_calls_use_up_tool_retries(harness, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    agent = harness.agent(call("add", a=1, b=2), tool=add, approval=True)
    with pytest.raises(ExceptionToolRetriesExhausted):
        harness.ask(agent)
    assert harness.calls == 3


# --- Argument conversion ---


def test_string_arguments_are_converted(harness):
    agent = harness.agent(call("add", a="20", b="22"), FINAL, tool=add)
    harness.ask(agent)
    assert "Tool Response: 42" in agent.message_history[-2]["content"]


def test_invalid_argument_is_reported_and_retried(harness):
    retries = []
    agent = harness.agent(
        call("add", a="many", b=1),
        call("add", a=1, b=1),
        FINAL,
        tool=add,
        on_tool_retry=lambda *args: retries.append(args),
    )
    harness.ask(agent)
    assert len(retries) == 1
    assert any("parameter `a`" in m["content"] for m in agent.message_history[1:])


def test_coerce_params_types():
    class Point(BaseModel):
        x: int

    def tool(s: str, flag: bool, p: Point, items: list[int], raw, opt: int | None):
        pass

    result, errors = coerce_params(
        tool,
        {
            "s": 42,
            "flag": "true",
            "p": {"x": "1"},
            "items": ["1", 2],
            "raw": "7",
            "opt": None,
        },
    )
    assert errors == []
    assert result == {
        "s": "42",
        "flag": True,
        "p": Point(x=1),
        "items": [1, 2],
        "raw": "7",
        "opt": None,
    }


def test_coerce_params_with_unresolvable_annotation():
    def tool(a: int, b: "Missing"):  # noqa: F821
        pass

    assert coerce_params(tool, {"a": "1", "b": "x"}) == ({"a": 1, "b": "x"}, [])


# --- Dependencies ---


class Deps(AgentDependencies):
    api_key: str


def test_deps_reach_the_tool_but_nothing_else(harness):
    received, hooked, records = [], [], []

    def fetch(deps: Deps, user: int) -> ToolResult:
        """Fetch a user."""
        received.append(deps.api_key)
        if user == 1:
            raise TypeError("internal")
        return success()

    agent = harness.agent(
        call("fetch", wrong=1),
        call("fetch", user=1),
        call("fetch", user=2),
        FINAL,
        tool=fetch,
        log_level=logging.DEBUG,
        on_tool_call=lambda name, params: hooked.append(params),
        on_tool_retry=lambda name, params, error: hooked.append(params),
        on_tool_success=lambda name, params: hooked.append(params),
    )
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    agent.logger.addHandler(handler)

    harness.ask(agent, deps=Deps(api_key="SECRET"))

    assert received == ["SECRET", "SECRET"]
    assert hooked == [{"wrong": 1}, {"user": 1}, {"user": 1}, {"user": 2}, {"user": 2}]
    assert records and "SECRET" not in "\n".join(records)
    history = json.dumps(agent.message_history)
    assert "SECRET" not in history
    assert "deps" not in history


def test_model_cannot_supply_deps(harness):
    received = []

    def fetch(deps: Deps) -> ToolResult:
        """Fetch."""
        received.append(deps)
        return success()

    agent = harness.agent(call("fetch", deps="fake"), FINAL, tool=fetch)
    harness.ask(agent, deps=Deps(api_key="real"))
    assert received == []
    assert "Unknown parameters" in agent.message_history[-2]["content"]


# --- Model names ---


@pytest.mark.parametrize(
    ("name", "available", "expected"),
    [
        ("llama3.2", ["llama3.2:latest"], True),
        ("llama3.2:latest", ["llama3.2:latest"], True),
        ("llama3.2", ["llama3.2:3b"], False),
        ("llama3.2:3b", ["llama3.2:latest"], False),
        ("host:5000/team/model", ["host:5000/team/model:latest"], True),
    ],
)
def test_is_model_available(name, available, expected):
    assert is_model_available(name, available) is expected


def test_missing_model_is_rejected(harness):
    harness.models = ["other:latest"]
    with pytest.raises(ExceptionEnvironmentError):
        harness.agent()
