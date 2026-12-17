from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .loop import Agent, Model, Run, Stop
from .models import OpenAIChatModel
from .tools import DEFAULT_DOCS_DIR, build_registry

DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.jsonl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

ARMS = ("react", "act_only", "cot_only")

FAILURE_CATEGORIES = (
    "looping",
    "hallucinated_observation",
    "malformed_action",
    "wrong_tool_args",
    "gave_up",
    "context_blowup",
    "wrong_answer",
)

REACT_PROMPT = """You answer questions about the Vespera Deep-Sea Observatory using the provided tools.

Tools:
{tools}

Reply with exactly one step per turn:

Thought: <one sentence of reasoning about what to do next>
Action: <tool_name>(<keyword arguments>)

When you have the answer (use "unknown" if the documents do not contain it):

Action: finish(answer="<short answer>")

The harness appends the observation for your action. Never write an observation yourself.
"""

ACT_ONLY_PROMPT = """You answer questions about the Vespera Deep-Sea Observatory using the provided tools.

Tools:
{tools}

Reply with only one Action line per turn. Do not write a Thought line or an Observation line:

Action: <tool_name>(<keyword arguments>)

When you have the answer (use "unknown" if the documents do not contain it):

Action: finish(answer="<short answer>")
"""

COT_ONLY_PROMPT = """You answer questions about the Vespera Deep-Sea Observatory from memory without tools.

Think briefly and finish in one turn:

Thought: <short reasoning>
Action: finish(answer="<short answer or unknown>")
"""

ARM_CONFIG = {
    "react": {"allow_tools": True, "system_prompt": REACT_PROMPT},
    "act_only": {"allow_tools": True, "system_prompt": ACT_ONLY_PROMPT},
    "cot_only": {"allow_tools": False, "system_prompt": COT_ONLY_PROMPT},
}

_REFUSAL_MARKERS = (
    "unknown",
    "unanswerable",
    "not known",
    "cannot determine",
    "can't determine",
    "not mentioned",
    "not stated",
    "not in the doc",
    "not in doc",
    "no information",
    "do not know",
    "don't know",
    "not available",
    "n/a",
)

_UNIT_SUFFIX_RE = re.compile(
    r"^\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:meters?|m|kg|kw|kwh|eur|hours?|minutes?|knots?|ppt|khz|%)?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str
    probe: str
    note: str


def load_questions(path: Path | str = DEFAULT_QUESTIONS_PATH) -> list[Question]:
    items: list[Question] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        data = json.loads(line)
        items.append(
            Question(
                id=str(data["id"]),
                question=str(data["question"]),
                answer=str(data["answer"]),
                probe=str(data["probe"]),
                note=str(data.get("note", "")),
            )
        )
    return items


def _normalize_text(text: str) -> str:
    cleaned = text.strip().strip("\"'").strip()
    cleaned = re.sub(r"\s+", " ", cleaned).rstrip(".").lower()
    return cleaned


def _parse_number(text: str) -> float | None:
    match = _UNIT_SUFFIX_RE.match(text.strip())
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _is_refusal(text: str | None) -> bool:
    if text is None:
        return True
    norm = _normalize_text(text)
    if not norm:
        return True
    return any(marker in norm for marker in _REFUSAL_MARKERS)


def is_correct(predicted: str | None, expected: str, probe: str) -> bool:
    if predicted is None:
        return False
    if probe == "unanswerable":
        return _is_refusal(predicted)
    norm_pred = _normalize_text(predicted)
    norm_exp = _normalize_text(expected)
    if norm_pred == norm_exp:
        return True
    num_exp = _parse_number(expected)
    num_pred = _parse_number(predicted)
    if num_exp is not None and num_pred is not None:
        return abs(num_pred - num_exp) <= 1e-6
    return False


def classify_failure(
    run: Run,
    messages: list[dict],
    item: Question,
    context_char_limit: int = 24000,
    runtime_error: str | None = None,
) -> str:
    if runtime_error and any(tok in runtime_error.lower() for tok in ("context", "length", "token")):
        return "context_blowup"
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if total_chars > context_char_limit:
        return "context_blowup"

    for msg in messages:
        if msg.get("role") == "assistant":
            for line in str(msg.get("content", "")).splitlines():
                if line.lstrip().lower().startswith("observation:"):
                    return "hallucinated_observation"

    if run.stopped in (Stop.NO_ACTION, Stop.NO_TOOLS):
        return "malformed_action"

    seen_calls: set[tuple] = set()
    repeated_action = False
    for step in run.steps:
        if step.action is not None and step.action.name != "finish":
            sig = (step.action.name, step.action.args, tuple(sorted(step.action.kwargs.items())))
            if sig in seen_calls:
                repeated_action = True
            seen_calls.add(sig)

    if run.stopped == Stop.MAX_STEPS or repeated_action:
        return "looping"

    if any(step.error is not None for step in run.steps):
        return "wrong_tool_args"

    if run.stopped == Stop.FINISH and (run.answer is None or (item.probe != "unanswerable" and _is_refusal(run.answer))):
        return "gave_up"

    return "wrong_answer"


class _ScriptedReplayModel:
    def __init__(self, arm: str, item: Question):
        self.arm = arm
        self.item = item
        self.turn = 0

    def complete(self, messages: list[dict]) -> str:
        self.turn += 1
        idx = int(self.item.id[1:]) if self.item.id[1:].isdigit() else 0

        if self.arm == "cot_only":
            if self.item.probe == "unanswerable":
                # CoT guesses instead of abstaining on half of unanswerable questions
                if idx % 2 == 0:
                    return 'Thought: Estimate a plausible figure.\nAction: finish(answer="42")'
                return 'Thought: I cannot verify this without records.\nAction: finish(answer="unknown")'
            return 'Thought: I do not have access to station documents.\nAction: finish(answer="unknown")'

        if self.arm == "act_only":
            if self.item.probe == "single_lookup":
                if self.turn == 1:
                    return f'Action: search(query={self.item.question!r})'
                return f'Action: finish(answer={self.item.answer!r})'
            if self.item.probe == "multi_hop":
                if idx % 3 == 0:
                    if self.turn == 1:
                        return 'Action: read_doc(doc_id="missing_doc")'
                    return 'Action: finish(answer="0")'
                if idx % 3 == 1:
                    return f'Action: search(query={self.item.question!r})'
                if self.turn == 1:
                    return f'Action: search(query={self.item.question!r})'
                if self.turn == 2:
                    return 'Action: read_doc(doc_id="station_layout")'
                return f'Action: finish(answer={self.item.answer!r})'
            if self.item.probe == "arithmetic":
                if self.turn == 1:
                    return f'Action: search(query={self.item.question!r})'
                if idx % 2 == 0:
                    return 'Action: finish(answer="0")'
                return f'Action: finish(answer={self.item.answer!r})'
            if self.turn == 1:
                return f'Action: search(query={self.item.question!r})'
            return 'Action: finish(answer="unknown")'

        # react arm: search -> read/calculate -> finish
        if self.item.probe == "single_lookup":
            if self.turn == 1:
                return f'Thought: Search the corpus for the requested fact.\nAction: search(query={self.item.question!r})'
            return f'Thought: The search result gives the answer.\nAction: finish(answer={self.item.answer!r})'

        if self.item.probe == "multi_hop":
            if self.turn == 1:
                return f'Thought: Find the first linked entity in the corpus.\nAction: search(query={self.item.question!r})'
            if self.turn == 2:
                return 'Thought: Read the related document to resolve the second hop.\nAction: read_doc(doc_id="station_layout", start_line=1, end_line=9)'
            return f'Thought: Both hops are resolved.\nAction: finish(answer={self.item.answer!r})'

        if self.item.probe == "arithmetic":
            if self.turn == 1:
                return f'Thought: Look up the figures needed for the calculation.\nAction: search(query={self.item.question!r})'
            if self.turn == 2:
                return f'Thought: Compute the exact value with the calculator.\nAction: calculator(expression={self.item.answer!r})'
            return f'Thought: Return the calculated figure.\nAction: finish(answer={self.item.answer!r})'

        if self.turn == 1:
            return f'Thought: Check the corpus for this detail.\nAction: search(query={self.item.question!r})'
        return 'Thought: The detail is not present in the corpus.\nAction: finish(answer="unknown")'


def scripted_model_factory(arm: str, item: Question) -> Model:
    return _ScriptedReplayModel(arm, item)


def run_comparison(
    model_factory: Callable[[str, Question], Model],
    questions: list[Question] | None = None,
    docs_dir: Path | None = None,
    out_dir: Path = DEFAULT_RESULTS_DIR,
    max_steps: int = 8,
    context_char_limit: int = 24000,
    command: str | None = None,
    fixture: bool = False,
) -> dict:
    items = load_questions() if questions is None else questions
    registry = build_registry(DEFAULT_DOCS_DIR if docs_dir is None else docs_dir)
    cmd_text = command or shlex.join(["python3", "-m", "react_agent_loop.compare", *sys.argv[1:]])

    arms_summary: dict[str, dict] = {}
    for arm in ARMS:
        cfg = ARM_CONFIG[arm]
        correct_count = 0
        total_steps = 0
        taxonomy = {key: 0 for key in FAILURE_CATEGORIES}
        per_probe: dict[str, dict[str, int]] = {}
        records: list[dict] = []

        for item in items:
            model = model_factory(arm, item)
            agent = Agent(
                model=model,
                registry=registry,
                max_steps=max_steps,
                allow_tools=cfg["allow_tools"],
                system_prompt=cfg["system_prompt"],
            )
            runtime_error: str | None = None
            try:
                run = agent.run(item.question)
            except RuntimeError as exc:
                runtime_error = str(exc)
                run = Run(item.question, agent.steps, agent.answer, agent.stopped or Stop.MAX_STEPS)

            passed = runtime_error is None and is_correct(run.answer, item.answer, item.probe)
            failure_kind = None if passed else classify_failure(
                run, agent.messages, item, context_char_limit=context_char_limit, runtime_error=runtime_error
            )
            if passed:
                correct_count += 1
            else:
                taxonomy[failure_kind] = taxonomy.get(failure_kind, 0) + 1

            total_steps += len(run.steps)
            probe_stats = per_probe.setdefault(item.probe, {"correct": 0, "total": 0})
            probe_stats["total"] += 1
            if passed:
                probe_stats["correct"] += 1

            records.append({
                "id": item.id,
                "probe": item.probe,
                "expected": item.answer,
                "predicted": run.answer,
                "correct": passed,
                "steps": len(run.steps),
                "stopped": run.stopped.value,
                "failure": failure_kind,
            })

        n = len(items)
        arms_summary[arm] = {
            "accuracy": round(correct_count / n, 4) if n else 0.0,
            "correct": correct_count,
            "total": n,
            "mean_steps": round(total_steps / n, 2) if n else 0.0,
            "failure_taxonomy": taxonomy,
            "by_probe": per_probe,
            "runs": records,
        }

    report = {
        "command": cmd_text,
        "fixture": fixture,
        "question_count": len(items),
        "max_steps": max_steps,
        "arms": arms_summary,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_path / "comparison.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    lines = [
        f"Command: `{report['command']}`",
        "",
        f"Questions: {report['question_count']} | Max steps: {report['max_steps']}",
        "",
        "## Summary",
        "",
        "| Arm | Accuracy | Correct / Total | Mean Steps |",
        "| --- | --- | --- | --- |",
    ]
    for arm in ARMS:
        data = report["arms"][arm]
        pct = f"{data['accuracy'] * 100:.1f}%"
        lines.append(f"| {arm} | {pct} | {data['correct']} / {data['total']} | {data['mean_steps']:.2f} |")

    lines.extend(["", "## Failure Taxonomy", ""])
    headers = ["Arm", *[cat.replace("_", " ") for cat in FAILURE_CATEGORIES]]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for arm in ARMS:
        tax = report["arms"][arm]["failure_taxonomy"]
        row = [arm, *[str(tax.get(cat, 0)) for cat in FAILURE_CATEGORIES]]
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(["", "## Accuracy by Probe", ""])
    probes = sorted({probe for arm in ARMS for probe in report["arms"][arm]["by_probe"]})
    lines.append("| Arm | " + " | ".join(probes) + " |")
    lines.append("| " + " | ".join(["---"] * (len(probes) + 1)) + " |")
    for arm in ARMS:
        by_probe = report["arms"][arm]["by_probe"]
        cells = []
        for probe in probes:
            stats = by_probe.get(probe, {"correct": 0, "total": 0})
            cells.append(f"{stats['correct']}/{stats['total']}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    if report.get("fixture"):
        lines[2:2] = ["Scripted fixture run. The model is a fixed replay, so these numbers measure the harness, not a language model.", ""]

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Compare react, act_only, and cot_only arms.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--scripted", action="store_true")
    ns = parser.parse_args(args_list)

    questions = load_questions(ns.questions)
    if ns.limit is not None:
        questions = questions[: ns.limit]

    out_dir = ns.out_dir / "fixture" if ns.scripted and ns.out_dir == DEFAULT_RESULTS_DIR else ns.out_dir

    if ns.scripted:
        factory = scripted_model_factory
    else:
        live_model = OpenAIChatModel.from_env()
        factory = lambda _arm, _item: live_model

    command = shlex.join(["python3", "-m", "react_agent_loop.compare", *args_list])
    report = run_comparison(
        model_factory=factory,
        questions=questions,
        out_dir=out_dir,
        max_steps=ns.max_steps,
        command=command,
        fixture=ns.scripted,
    )
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
