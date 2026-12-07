"""Unified diff parsing and bounded pre-patch context extraction for attempt evaluation."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Literal

ContextMode = Literal["pre_patch", "post_patch", "full_file"]

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_CTX_HEADER_RE = re.compile(r"^### (.+?)(?: \(lines \d+-\d+\))?$")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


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


def _parse_file_hunk_replacements(file_diff: str) -> list[tuple[int, int, list[str]]]:
    """Parse `(old_start_1, old_count, post_patch_lines)` hunks from one file diff."""
    hunks: list[tuple[int, int, list[str]]] = []
    cur_start: int | None = None
    cur_old_count = 0
    cur_new: list[str] = []
    for raw in file_diff.splitlines():
        match = _HUNK_RE.match(raw)
        if match:
            if cur_start is not None:
                hunks.append((cur_start, cur_old_count, cur_new))
            cur_start = int(match.group(1))
            cur_old_count = int(match.group(2)) if match.group(2) is not None else 1
            cur_new = []
        elif cur_start is not None:
            if raw.startswith("+") or raw.startswith(" "):
                cur_new.append(raw[1:])
            elif raw.startswith("\\ No newline") or raw.startswith("-"):
                continue
    if cur_start is not None:
        hunks.append((cur_start, cur_old_count, cur_new))
    return hunks


def build_post_patch_context_from_sources(
    diff_text: str,
    read_original: Callable[[str], str | None],
    *,
    context_lines: int = 60,
    max_context_chars: int = 40_000,
) -> str:
    """Apply `diff_text` hunks onto pre-patch files and slice `+-context_lines` around edits."""
    if max_context_chars <= 0:
        return ""
    sections: list[str] = []
    total_chars = 0
    for path, file_diff in split_diff_by_file(diff_text):
        hunks = _parse_file_hunk_replacements(file_diff)
        if not hunks:
            continue
        source = read_original(path)
        if source is not None and "\x00" in source:
            continue
        if source is not None:
            orig_lines = source.splitlines()
            new_lines: list[str] = []
            edit_spans: list[tuple[int, int]] = []
            cursor_0 = 0
            for old_s1, old_c, repl in sorted(hunks, key=lambda h: h[0]):
                old_idx0 = max(0, (old_s1 - 1) if old_s1 > 0 else 0)
                if old_idx0 > cursor_0:
                    new_lines.extend(orig_lines[cursor_0:old_idx0])
                new_s1 = len(new_lines) + 1
                new_lines.extend(repl)
                new_e1 = max(new_s1, len(new_lines))
                edit_spans.append((new_s1, new_e1))
                cursor_0 = max(cursor_0, old_idx0 + old_c)
            if cursor_0 < len(orig_lines):
                new_lines.extend(orig_lines[cursor_0:])
        else:
            new_lines = [line for _, _, repl in hunks for line in repl]
            edit_spans = [(1, len(new_lines))] if new_lines else []

        if not new_lines or not edit_spans:
            continue
        expanded = sorted(
            (max(1, s - context_lines), min(len(new_lines), e + context_lines))
            for s, e in edit_spans
        )
        merged: list[list[int]] = []
        for s, e in expanded:
            if merged and s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            body = "\n".join(f"{idx}: {new_lines[idx - 1]}" for idx in range(s, e + 1))
            block = f"### {path} (post-patch lines {s}-{e})\n{body}"
            if total_chars + len(block) > max_context_chars:
                remaining = max_context_chars - total_chars
                if remaining > 120:
                    sections.append(block[:remaining] + "\n[context truncated]")
                return "\n\n".join(sections)
            sections.append(block)
            total_chars += len(block) + 2
    return "\n\n".join(sections)


def build_full_file_context_from_sources(
    diff_text: str,
    read_original: Callable[[str], str | None],
    *,
    max_file_chars: int = 120_000,
    max_context_chars: int = 68_000,
) -> str:
    """Build complete pre-patch file listings for every text file touched by `diff_text`."""
    if max_context_chars <= 0:
        return ""
    sections: list[str] = []
    total_chars = 0
    for path in extract_changed_files(diff_text):
        source = read_original(path)
        if not source or "\x00" in source or len(source) > max_file_chars:
            continue
        lines = source.splitlines()
        if not lines:
            continue
        body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, 1))
        block = f"### {path} (full file, {len(lines)} lines)\n{body}"
        if total_chars + len(block) > max_context_chars:
            remaining = max_context_chars - total_chars
            if remaining > 120:
                sections.append(block[:remaining] + "\n[file truncated]")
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
    mode: ContextMode = "pre_patch",
) -> str:
    """Build the source context for a patch from a git checkout.

    Reads each changed file as it is at `rev` (the commit the agent started from) and returns
    `pre_patch` windows (default), reconstructed `post_patch` windows, or `full_file` listings.
    Files that do not exist at `rev` are skipped in pre-patch modes.
    """
    if max_context_chars <= 0:
        return ""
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

    if mode == "post_patch":
        return build_post_patch_context_from_sources(
            diff_text, read_original, context_lines=context_lines, max_context_chars=max_context_chars
        )
    if mode == "full_file":
        return build_full_file_context_from_sources(
            diff_text, read_original, max_context_chars=max_context_chars
        )
    return build_context_from_sources(
        diff_text, read_original, context_lines=context_lines, max_context_chars=max_context_chars
    )


def _chunk_file_path(chunk: str, fallback_index: int) -> str:
    """Resolve the canonical path for one single-file unified diff chunk."""
    files = extract_changed_files(chunk)
    if files:
        return files[0]
    first_line = chunk.splitlines()[0] if chunk else ""
    match = _DIFF_GIT_RE.match(first_line)
    if match:
        return match.group(2) or match.group(1)
    return f"file_{fallback_index}"


def split_diff_by_file(diff_text: str) -> list[tuple[str, str]]:
    """Split a multi-file unified diff into `(path, file_diff)` chunks preserving order."""
    if not diff_text.strip():
        return []
    lines = diff_text.splitlines()
    raw_chunks: list[list[str]] = []
    current: list[str] = []
    has_git_headers = any(line.startswith("diff --git ") for line in lines)

    for idx, line in enumerate(lines):
        is_git_start = line.startswith("diff --git ")
        is_plain_start = (
            not has_git_headers
            and line.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith("+++ ")
        )
        if is_git_start or is_plain_start:
            if current:
                raw_chunks.append(current)
                current = []
        current.append(line)
    if current:
        raw_chunks.append(current)

    result: list[tuple[str, str]] = []
    for idx, chunk_lines in enumerate(raw_chunks):
        chunk = "\n".join(chunk_lines).strip("\n")
        if not chunk.strip():
            continue
        result.append((_chunk_file_path(chunk, idx), chunk + "\n"))
    return result


def _split_context_sections(context_text: str) -> list[tuple[str, str]]:
    """Split formatted context into `(path, full_block_text)` sections."""
    sections: list[tuple[str, str]] = []
    current_path: str | None = None
    current_lines: list[str] = []
    for line in context_text.splitlines():
        match = _CTX_HEADER_RE.match(line)
        if match:
            if current_path is not None and current_lines:
                sections.append((current_path, "\n".join(current_lines).strip()))
            current_path = match.group(1).strip()
            current_lines = [line]
        elif current_path is not None:
            current_lines.append(line)
    if current_path is not None and current_lines:
        sections.append((current_path, "\n".join(current_lines).strip()))
    return sections


def extract_context_by_file(context_text: str) -> dict[str, str]:
    """Group formatted `### <path> ...` pre-patch context blocks by file path."""
    if not context_text.strip():
        return {}
    grouped: dict[str, list[str]] = {}
    for path, block in _split_context_sections(context_text):
        grouped.setdefault(path, []).append(block)
    return {path: "\n\n".join(blocks) for path, blocks in grouped.items()}


def merge_dual_context(context_a: str, context_b: str, *, max_chars: int = 6000) -> str:
    """Deduplicate and interleave two attempt context strings within `max_chars`."""
    if max_chars <= 0:
        return ""
    a_clean = context_a.strip()
    b_clean = context_b.strip()
    if not a_clean and not b_clean:
        return ""
    if a_clean == b_clean:
        if len(a_clean) <= max_chars:
            return a_clean
        suffix = "\n[context truncated]"
        keep = max(0, max_chars - len(suffix))
        return (a_clean[:keep] + suffix)[:max_chars]

    secs_a = _split_context_sections(a_clean)
    secs_b = _split_context_sections(b_clean)
    ordered: list[str] = []
    if secs_a or secs_b:
        max_len = max(len(secs_a), len(secs_b))
        for i in range(max_len):
            if i < len(secs_a):
                ordered.append(secs_a[i][1])
            if i < len(secs_b):
                ordered.append(secs_b[i][1])
        if not secs_a and a_clean:
            ordered.append(a_clean)
        if not secs_b and b_clean:
            ordered.append(b_clean)
    else:
        if a_clean:
            ordered.append(a_clean)
        if b_clean:
            ordered.append(b_clean)

    seen: set[str] = set()
    kept: list[str] = []
    total = 0
    suffix = "\n[context truncated]"
    for block in ordered:
        if block in seen:
            continue
        seen.add(block)
        sep = 2 if kept else 0
        if total + sep + len(block) <= max_chars:
            kept.append(block)
            total += sep + len(block)
            continue
        remaining = max_chars - total - sep
        if remaining > len(suffix) + 40:
            kept.append(block[: remaining - len(suffix)] + suffix)
        elif not kept:
            kept.append((block[: max(0, max_chars - len(suffix))] + suffix)[:max_chars])
        break
    return "\n\n".join(kept)

