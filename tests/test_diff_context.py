"""Offline tests for the source-context builders."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from s2gate.diff_context import (
    build_context_from_git,
    build_context_from_sources,
    extract_changed_files,
)

DIFF = (
    "diff --git a/pkg/mod.py b/pkg/mod.py\n"
    "--- a/pkg/mod.py\n"
    "+++ b/pkg/mod.py\n"
    "@@ -2,2 +2,2 @@\n"
    "-old\n"
    "+new\n"
)
SOURCE = "\n".join(f"line {i}" for i in range(1, 20))


def test_context_builder_extracts_bounded_hunks() -> None:
    assert extract_changed_files(DIFF) == ["pkg/mod.py"]
    ctx = build_context_from_sources(
        DIFF, lambda p: SOURCE if p == "pkg/mod.py" else None, context_lines=1
    )
    assert "### pkg/mod.py (lines 1-4)" in ctx
    assert "2: line 2" in ctx


def test_context_builder_stops_at_the_size_limit() -> None:
    ctx = build_context_from_sources(DIFF, lambda _p: SOURCE, context_lines=60, max_context_chars=150)
    assert ctx.endswith("[context truncated]")
    assert len(ctx) < 200


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_context_from_git_reads_the_committed_file_not_the_agents_edit(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    (tmp_path / "pkg").mkdir()
    target = tmp_path / "pkg" / "mod.py"
    target.write_text(SOURCE + "\n", encoding="utf-8", newline="\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    # The agent's uncommitted edit: the context must still show the committed text.
    target.write_text(SOURCE.replace("line 2", "EDITED") + "\n", encoding="utf-8", newline="\n")

    ctx = build_context_from_git(DIFF, tmp_path, context_lines=1)
    assert "### pkg/mod.py (lines 1-4)" in ctx
    assert "2: line 2" in ctx and "EDITED" not in ctx

    missing_file = DIFF.replace("pkg/mod.py", "pkg/new.py")
    assert build_context_from_git(missing_file, tmp_path) == ""
    assert build_context_from_git(DIFF, tmp_path / "not-a-repo") == ""
