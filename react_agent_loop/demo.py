from __future__ import annotations

from pathlib import Path

from .loop import Agent
from .tools import build_registry
from .trace import DEFAULT_TRACES_DIR, TraceWriter


class ScriptedModel:
    def __init__(self, replies: list[str]):
        self._replies = list(replies)

    def complete(self, messages: list[str | dict]) -> str:
        if not self._replies:
            raise RuntimeError("scripted demo ran out of replies")
        return self._replies.pop(0)


def run_demo(trace_path: Path | None = None) -> int:
    question = "What is the combined payload limit in kg of the primary and secondary submersibles used in the 2025 Brine Pool Survey?"
    model = ScriptedModel([
        'Thought: First find which submersibles were used in the 2025 Brine Pool Survey.\nAction: search(query="2025 Brine Pool Survey submersible")',
        'Thought: Nautilus-4 and Skua-2 were used; read the submersibles file for their payload limits.\nAction: read_doc(doc_id="submersibles", start_line=1, end_line=5)',
        'Thought: Skua-2 has a 45 kg payload limit and Nautilus-4 has a 120 kg payload limit, so add them.\nAction: calculator(expression="120 + 45")',
        'Thought: The combined payload limit is 165 kg.\nAction: finish(answer="165")',
    ])
    agent = Agent(model, build_registry(), max_steps=6)
    run = agent.run(question)
    writer = TraceWriter(path=DEFAULT_TRACES_DIR / "demo.jsonl" if trace_path is None else trace_path)
    out_file = writer.write_run(run)
    print(TraceWriter.render_run(run))
    print(f"Trace written to: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
