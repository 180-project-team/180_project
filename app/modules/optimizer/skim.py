"""The only editable part of Skim's research task is its plain guidance."""

from __future__ import annotations

import difflib
from pathlib import Path


SKIM_PROMPT = Path("agent_search/tasks/research/prompt.md")
_HEADER = f"===== FILE: {SKIM_PROMPT.as_posix()} =====\n\n"


def skim_prompt(snapshot: str) -> str | None:
    """Extract the Markdown file from the orchestrator's text snapshot."""
    if _HEADER not in snapshot:
        return None
    if snapshot.count(_HEADER) != 1:
        raise ValueError("Ambiguous research prompt in source snapshot")
    return snapshot.split(_HEADER, 1)[1].split("\n\n\n===== FILE: ", 1)[0]


def editable_rules(prompt: str) -> list[str]:
    _, heading, tail = ("\n" + prompt).partition("\n# How to work\n")
    body, end, _ = tail.partition("\n# ")
    if not heading or not end:
        raise ValueError("Missing or incomplete Skim guidance section")
    return [
        line for line in body.splitlines()
        if line.startswith("- ") and not any(c in line for c in "{}<>")
    ]


def validate_rule(prompt: str, before: str, after: str) -> None:
    if before not in editable_rules(prompt):
        raise ValueError("Only a complete plain bullet in 'How to work' can change")
    if (not after.startswith("- ") or not after[2:].strip() or not after.isprintable()
            or any(c in after for c in "{}<>") or after.strip() == before.strip()):
        raise ValueError("Expected one changed bullet without tags or template expressions")


def prompt_diff(source: str, candidate: str) -> str:
    path = SKIM_PROMPT.as_posix()
    lines = difflib.unified_diff(
        source.splitlines(keepends=True), candidate.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}",
    )
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in lines
    )
