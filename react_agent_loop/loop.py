from __future__ import annotations

import ast
import inspect
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol

SYSTEM_PROMPT = """You answer questions by interleaving reasoning with tool calls.

Tools:
{tools}

Reply with exactly one step per turn:

Thought: <one sentence of reasoning about what to do next>
Action: <tool_name>(<keyword arguments>)

When you have the answer:

Action: finish(answer="<short answer>")

The harness appends the observation for your action. Never write an observation yourself.
"""


class ToolError(Exception):
    pass


class Model(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


class Stop(str, Enum):
    FINISH = "finish"
    MAX_STEPS = "max_steps"
    NO_ACTION = "no_action"
    NO_TOOLS = "no_tools"


@dataclass(frozen=True)
class Action:
    name: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


@dataclass
class Step:
    index: int
    thought: str | None
    action: Action | None
    observation: str | None = None
    error: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class Run:
    question: str
    steps: list[Step]
    answer: str | None
    stopped: Stop


@dataclass(frozen=True)
class Tool:
    name: str
    params: list[str]
    description: str
    run: Callable[..., object]


class Registry:
    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        lines = []
        for tool in self._tools.values():
            params = ", ".join(tool.params) or "no arguments"
            lines.append(f"- {tool.name}({params}): {tool.description}")
        return "\n".join(lines)

    def call(self, action: Action) -> str:
        tool = self._tools.get(action.name)
        if tool is None:
            raise ToolError(f"no tool named {action.name!r}; available: {', '.join(self.names())}")
        if len(action.args) > len(tool.params):
            raise ToolError(f"{tool.name} takes {len(tool.params)} argument(s), got {len(action.args)}")
        bound = dict(zip(tool.params, action.args))
        for key in action.kwargs:
            if key not in tool.params:
                raise ToolError(f"{tool.name} has no argument named {key!r}")
            if key in bound:
                raise ToolError(f"{tool.name} got {key!r} twice")
        bound.update(action.kwargs)
        sig_params = inspect.signature(tool.run).parameters
        missing = [
            name for name in tool.params
            if name not in bound
            and (name not in sig_params or sig_params[name].default is inspect.Parameter.empty)
        ]
        if missing:
            raise ToolError(f"{tool.name} is missing {', '.join(missing)}")
        try:
            return str(tool.run(**bound))
        except ToolError:
            raise
        except Exception as exc:
            # a tool that raises is an observation, not a crash
            raise ToolError(f"{tool.name} failed: {exc}") from exc


def _parse_call(source: str) -> Action:
    try:
        node = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"not a call: {source!r}") from exc
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError(f"not a call to a named tool: {source!r}")
    if any(kw.arg is None for kw in node.keywords):
        raise ValueError(f"no ** unpacking in tool calls: {source!r}")
    try:
        args = tuple(ast.literal_eval(arg) for arg in node.args)
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"arguments must be literals: {source!r}") from exc
    return Action(node.func.id, args, kwargs)


def parse_action(text: str) -> tuple[str | None, Action | None]:
    thought = None
    action = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Thought:"):
            thought = stripped[len("Thought:"):].strip()
        elif stripped.startswith("Action:"):
            action = _parse_call(stripped[len("Action:"):].strip())
    return thought, action


class Agent:
    def __init__(
        self,
        model: Model,
        registry: Registry,
        max_steps: int = 8,
        allow_tools: bool = True,
        system_prompt: str | None = None,
    ):
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.allow_tools = allow_tools
        self.system_prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
        self.messages: list[dict] = []
        self.steps: list[Step] = []
        self.answer: str | None = None
        self.stopped: Stop | None = None

    @property
    def done(self) -> bool:
        return self.stopped is not None

    def start(self, question: str) -> None:
        prompt = (
            self.system_prompt.format(tools=self.registry.describe())
            if "{tools}" in self.system_prompt
            else self.system_prompt
        )
        self.messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Question: {question}"},
        ]
        self.steps = []
        self.answer = None
        self.stopped = Stop.MAX_STEPS if self.max_steps <= 0 else None

    def step(self) -> Step:
        if self.stopped is not None:
            raise RuntimeError("the episode already stopped")
        if len(self.steps) >= self.max_steps:
            self.stopped = Stop.MAX_STEPS
            raise RuntimeError("no steps left; check done before stepping")

        t0 = time.perf_counter()
        step = self._run_step(len(self.steps))
        step.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return step

    def _run_step(self, index: int) -> Step:
        reply = self.model.complete(self.messages)
        self.messages.append({"role": "assistant", "content": reply})

        try:
            thought, action = parse_action(reply)
        except ValueError as exc:
            step = Step(index, None, None, None, str(exc))
            self.steps.append(step)
            self.stopped = Stop.NO_ACTION
            return step

        if action is None:
            step = Step(index, thought, None, None, "no Action line in the reply")
            self.steps.append(step)
            self.stopped = Stop.NO_ACTION
            return step

        if action.name == "finish":
            answer = action.kwargs.get("answer", action.args[0] if action.args else None)
            self.answer = None if answer is None else str(answer)
            step = Step(index, thought, action)
            self.steps.append(step)
            self.stopped = Stop.FINISH
            return step

        if not self.allow_tools:
            step = Step(index, thought, action, None, "tools are disabled in this mode")
            self.steps.append(step)
            self.stopped = Stop.NO_TOOLS
            return step

        try:
            observation = self.registry.call(action)
            step = Step(index, thought, action, observation)
        except ToolError as exc:
            observation = f"error: {exc}"
            step = Step(index, thought, action, observation, str(exc))
        self.steps.append(step)
        self.messages.append({"role": "user", "content": f"Observation: {observation}"})
        if len(self.steps) >= self.max_steps:
            self.stopped = Stop.MAX_STEPS
        return step

    def run(self, question: str) -> Run:
        self.start(question)
        while not self.done:
            self.step()
        return Run(question, self.steps, self.answer, self.stopped)
