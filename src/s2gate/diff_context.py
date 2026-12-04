"""Unified diff parsing and bounded pre-patch context extraction for attempt evaluation."""

from __future__ import annotations

import re
from collections.abc import Callable

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def extract_diff_hunks(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse unified diff hunks into original-file 1-based `(start, end)` line spans per path."""
    hunks: dict[str, list[tuple[int, int]]] = {}
    current_old: str | None = None
    current_path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            current_old = None if raw == "/dev/null" else raw.removeprefix("a/")
            current_path = current_old
        elif line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if current_old is not None and raw != "/dev/null":
                current_path = raw.removeprefix("b/")
            elif raw == "/dev/null":
                current_path = current_old
        elif line.startswith("@@ ") and current_path is not None:
            match = _HUNK_RE.match(line)
            if not match:
                continue
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            if start <= 0:
                continue
            end = start + max(count, 1) - 1
            hunks.setdefault(current_path, []).append((start, end))
    return hunks


def extract_changed_files(diff_text: str) -> list[str]:
    """Return ordered unique file paths touched by a unified diff."""
    files: list[str] = []
    seen: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                path = raw.removeprefix("b/")
                if path not in seen:
                    seen.add(path)
                    files.append(path)
        elif line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                path = raw.removeprefix("a/")
                if path not in seen:
                    seen.add(path)
                    files.append(path)
    return files


def build_context_from_sources(
    diff_text: str,
    read_original: Callable[[str], str | None],
    *,
    context_lines: int = 60,
    max_context_chars: int = 40_000,
) -> str:
    """Extract merged `+-context_lines` slices from pre-patch sources around changed hunks."""
    hunks = extract_diff_hunks(diff_text)
    sections: list[str] = []
    total_chars = 0
    for path, spans in hunks.items():
        source = read_original(path)
        if not source:
            continue
        lines = source.splitlines()
        if not lines:
            continue
        expanded = sorted(
            (max(1, s - context_lines), min(len(lines), e + context_lines)) for s, e in spans
        )
        merged: list[list[int]] = []
        for s, e in expanded:
            if merged and s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            body = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
            block = f"### {path} (lines {s}-{e})\n{body}"
            if total_chars + len(block) > max_context_chars:
                remaining = max_context_chars - total_chars
                if remaining > 120:
                    sections.append(block[:remaining] + "\n[context truncated]")
                return "\n\n".join(sections)
            sections.append(block)
            total_chars += len(block) + 2
    return "\n\n".join(sections)
