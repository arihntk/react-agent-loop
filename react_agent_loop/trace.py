from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .loop import Action, Run, Step

DEFAULT_TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"


def _format_action(action: Action | None) -> str | None:
    if action is None:
        return None
    parts = [repr(arg) for arg in action.args]
    parts.extend(f"{k}={v!r}" for k, v in action.kwargs.items())
    return f"{action.name}({', '.join(parts)})"


def _action_record(action: Action | None) -> dict | None:
    if action is None:
        return None
    return {"name": action.name, "args": list(action.args), "kwargs": dict(action.kwargs)}


class TraceWriter:
    def __init__(self, path: Path | str | None = None, trace_dir: Path | str = DEFAULT_TRACES_DIR):
        if path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.path = Path(trace_dir) / f"trace-{stamp}.jsonl"
        else:
            self.path = Path(path)

    def write_step(self, step: Step) -> dict:
        record = {
            "index": step.index,
            "thought": step.thought,
            "action": _action_record(step.action),
            "observation": step.observation,
            "error": step.error,
            "elapsed_ms": round(step.elapsed_ms, 3),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    def write_run(self, run: Run, overwrite: bool = True) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.path.exists():
            self.path.unlink()
        for step in run.steps:
            self.write_step(step)
        return self.path

    @staticmethod
    def render_step(step: Step) -> str:
        lines = [f"[{step.index}] ({step.elapsed_ms:.2f} ms)"]
        if step.thought is not None:
            lines.append(f"  Thought: {step.thought}")
        action_text = _format_action(step.action)
        if action_text is not None:
            lines.append(f"  Action: {action_text}")
        if step.observation is not None:
            obs = step.observation.replace("\n", "\n    ")
            lines.append(f"  Observation: {obs}")
        if step.error is not None:
            lines.append(f"  Error: {step.error}")
        return "\n".join(lines)

    @classmethod
    def render_run(cls, run: Run) -> str:
        parts = [f"Question: {run.question}"]
        parts.extend(cls.render_step(step) for step in run.steps)
        parts.append(f"Stopped: {run.stopped.value} | Answer: {run.answer}")
        return "\n".join(parts)
