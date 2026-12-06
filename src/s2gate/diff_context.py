"""Unified diff parsing and bounded pre-patch context extraction for attempt evaluation."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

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


def build_context_from_git(
    diff_text: str,
    repo_dir: str | Path,
    *,
    rev: str = "HEAD",
    context_lines: int = 60,
    max_context_chars: int = 40_000,
) -> str:
    """Build the source context for a patch from a git checkout.

    Reads each changed file as it is at `rev` (the commit the agent started from, so the
    agent's uncommitted edits are left out) and returns the lines around every hunk. This is
    the context the benchmark gave the decision model; pass the result as
    `AgentAttempt(context=...)`. Files that do not exist at `rev` are skipped.
    """
    root = Path(repo_dir)

    def read_original(rel_path: str) -> str | None:
        try:
            res = subprocess.run(
                ["git", "show", f"{rev}:{rel_path}"],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return res.stdout if res.returncode == 0 else None

    return build_context_from_sources(
        diff_text, read_original, context_lines=context_lines, max_context_chars=max_context_chars
    )
