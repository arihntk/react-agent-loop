from __future__ import annotations

import ast
import math
import operator
import re
from pathlib import Path

from .loop import Registry, Tool, ToolError

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        # bool subclasses int in Python, so reject it explicitly
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(f"unsupported literal: {node.value!r}")
        if not math.isfinite(node.value):
            raise ToolError("non-finite number")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ToolError(f"unsupported operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ToolError("division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolError("exponent too large")
        try:
            result = op(left, right)
        except OverflowError as exc:
            raise ToolError("arithmetic overflow") from exc
        if isinstance(result, complex) or not math.isfinite(result):
            raise ToolError("invalid arithmetic result")
        return result
    raise ToolError(f"disallowed expression node: {type(node).__name__}")


def calculator(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression must be a non-empty string")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc
    value = _eval_node(tree)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _load_corpus(docs_dir: Path) -> dict[str, Path]:
    if not docs_dir.is_dir():
        raise ToolError(f"docs directory not found: {docs_dir}")
    docs = {path.stem: path for path in sorted(docs_dir.glob("*.txt"))}
    if not docs:
        raise ToolError(f"no documents in {docs_dir}")
    return docs


def make_tools(docs_dir: Path | None = None) -> list[Tool]:
    root = DEFAULT_DOCS_DIR if docs_dir is None else Path(docs_dir)

    def search(query: str, limit: int = 5) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 50:
            raise ToolError("limit must be an integer between 1 and 50")
        terms = re.findall(r"[a-z0-9]+", query.lower())
        if not terms:
            raise ToolError("query must contain alphanumeric keywords")
        unique_terms = list(dict.fromkeys(terms))
        phrase = " ".join(terms)

        docs = _load_corpus(root)
        scored: list[tuple[int, int, int, str, int, str]] = []
        for doc_id, path in docs.items():
            for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                lower = line.lower()
                tokens = re.findall(r"[a-z0-9]+", lower)
                token_set = set(tokens)
                distinct_hits = sum(1 for term in unique_terms if term in token_set or term in lower)
                if distinct_hits == 0:
                    continue
                total_hits = sum(tokens.count(term) for term in unique_terms)
                phrase_hit = 1 if phrase in lower else 0
                scored.append((distinct_hits, phrase_hit, total_hits, doc_id, line_no, line))

        if not scored:
            return "no matches found"
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4]))
        return "\n".join(f"[{doc_id}:{line_no}] {line}" for _, _, _, doc_id, line_no, line in scored[:limit])

    def read_doc(doc_id: str, start_line: int = 1, end_line: int | None = None) -> str:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ToolError("doc_id must be a non-empty string")
        if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
            raise ToolError("start_line must be an integer >= 1")
        if end_line is not None and (isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < start_line):
            raise ToolError("end_line must be an integer >= start_line")

        docs = _load_corpus(root)
        key = doc_id.strip()
        if key.endswith(".txt"):
            key = key[:-4]
        path = docs.get(key)
        if path is None:
            raise ToolError(f"unknown document {doc_id!r}; available: {', '.join(sorted(docs))}")

        lines = path.read_text(encoding="utf-8").splitlines()
        if start_line > len(lines):
            raise ToolError(f"start_line {start_line} exceeds {key} length ({len(lines)} lines)")
        stop = len(lines) if end_line is None else min(end_line, len(lines))
        body = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start_line, stop + 1))
        return f"[{key}] lines {start_line}-{stop} of {len(lines)}\n{body}"

    return [
        Tool("calculator", ["expression"], "evaluate arithmetic with +, -, *, /, %, **, parentheses, and unary -", calculator),
        Tool("search", ["query", "limit"], "keyword search over the local docs corpus; limit is optional", search),
        Tool("read_doc", ["doc_id", "start_line", "end_line"], "read a doc by id with optional start_line and end_line", read_doc),
    ]


def build_registry(docs_dir: Path | None = None) -> Registry:
    return Registry(make_tools(docs_dir))
