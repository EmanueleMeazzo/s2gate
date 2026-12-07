"""Execution-backed verification gate for local patches and repository checks."""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from s2gate.orchestrator import AgentAttempt


class CheckResult(BaseModel):
    """Result of one local verification command (tests, linter, typechecker)."""

    command: str
    returncode: int
    passed: bool
    timed_out: bool = False
    seconds: float = 0.0
    stdout: str = ""
    stderr: str = ""


class VerificationResult(BaseModel):
    """Aggregated outcome of running verification checks on a candidate attempt."""

    passed: bool
    checks: list[CheckResult] = Field(default_factory=list)
    seconds: float = 0.0
    summary: str = ""
    error: str = ""

    def failure_report(self, *, max_chars: int = 4000) -> str:
        """Render failed checks and errors for System 2 handoff diagnostics."""
        parts: list[str] = []
        if self.error.strip():
            parts.append(f"Verification error: {self.error.strip()}")
        for chk in self.checks:
            if chk.passed:
                continue
            status = "TIMEOUT" if chk.timed_out else f"exit {chk.returncode}"
            lines = [f"$ {chk.command}  [{status}, {chk.seconds:.2f}s]"]
            if chk.stdout.strip():
                lines.append(f"stdout:\n{chk.stdout.strip()}")
            if chk.stderr.strip():
                lines.append(f"stderr:\n{chk.stderr.strip()}")
            parts.append("\n".join(lines))
        if not parts:
            return self.summary or ("all checks passed" if self.passed else "verification failed")
        report = "\n\n".join(parts)
        if len(report) <= max_chars:
            return report
        marker = "...[truncated]\n"
        keep = max(0, max_chars - len(marker))
        return marker + report[-keep:]


@runtime_checkable
class AttemptVerifier(Protocol):
    """Protocol for any execution-backed verifier used before the decision model."""

    async def verify_attempt(self, goal: str, attempt: AgentAttempt) -> VerificationResult: ...


VerifierFn = Callable[[str, "AgentAttempt"], Awaitable[VerificationResult | bool]]


def _tail_text(data: bytes, max_chars: int) -> str:
    text = data.decode("utf-8", errors="replace")
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "[truncated]\n"
    keep = max(0, max_chars - len(marker))
    return marker + text[-keep:]


def kill_process_tree_sync(proc: asyncio.subprocess.Process) -> None:
    """Terminate a subprocess and its process tree synchronously (safe in callbacks/cleanup)."""
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        if proc.pid is not None:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        if proc.pid is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def remove_tree_sync(path: Path) -> None:
    """Remove a directory tree with brief Windows handle-release retries."""
    for attempt in range(4):
        if not path.exists():
            return
        shutil.rmtree(path, ignore_errors=True)
        if path.exists() and attempt < 3:
            time.sleep(0.05)


async def _run_one_command(
    command: str | Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: Mapping[str, str] | None,
    max_output_chars: int,
) -> CheckResult:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    started = time.perf_counter()
    if isinstance(command, str):
        display_cmd = command
        create_kwargs: dict[str, object] = {
            "cwd": str(cwd),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": merged_env,
        }
        if os.name != "nt":
            create_kwargs["start_new_session"] = True
        proc = await asyncio.create_subprocess_shell(command, **create_kwargs)  # type: ignore[arg-type]
    else:
        args = [str(part) for part in command]
        display_cmd = shlex.join(args)
        create_kwargs = {
            "cwd": str(cwd),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": merged_env,
        }
        if os.name != "nt":
            create_kwargs["start_new_session"] = True
        proc = await asyncio.create_subprocess_exec(*args, **create_kwargs)  # type: ignore[arg-type]

    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds
        )
    except TimeoutError:
        timed_out = True
        await asyncio.to_thread(kill_process_tree_sync, proc)
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except TimeoutError:
            stdout_bytes, stderr_bytes = b"", b""

    elapsed = round(time.perf_counter() - started, 3)
    rc = -1 if timed_out or proc.returncode is None else int(proc.returncode)
    return CheckResult(
        command=display_cmd,
        returncode=rc,
        passed=(not timed_out and rc == 0),
        timed_out=timed_out,
        seconds=elapsed,
        stdout=_tail_text(stdout_bytes, max_output_chars),
        stderr=_tail_text(stderr_bytes, max_output_chars),
    )


async def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
    timeout_seconds: float = 60.0,
) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd),
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout_seconds)
    except TimeoutError:
        await asyncio.to_thread(kill_process_tree_sync, proc)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except TimeoutError:
            out, err = b"", b""
        return -1, out, err
    return int(proc.returncode or 0), out, err


class CommandVerifier:
    """Run local shell/exec checks (e.g., pytest, ruff, mypy) before calling a decision model.

    When `apply_diff_in_worktree=True` (or built via `for_git_patch`), `CommandVerifier` checks out
    an isolated detached `git worktree` at `base_rev`, applies `attempt.diff`, runs every check,
    and removes the temporary worktree in `finally`.
    """

    def __init__(
        self,
        commands: Sequence[str | Sequence[str]],
        *,
        cwd: str | Path | None = None,
        apply_diff_in_worktree: bool = False,
        base_rev: str = "HEAD",
        timeout_seconds: float = 120.0,
        fail_fast: bool = True,
        env: Mapping[str, str] | None = None,
        max_output_chars: int = 4000,
    ) -> None:
        if not commands:
            raise ValueError("CommandVerifier requires at least one verification command")
        self.commands: list[str | list[str]] = [
            cmd if isinstance(cmd, str) else [str(part) for part in cmd] for cmd in commands
        ]
        self.cwd = Path(cwd).expanduser().resolve() if cwd is not None else None
        self.apply_diff_in_worktree = apply_diff_in_worktree
        self.base_rev = base_rev
        self.timeout_seconds = timeout_seconds
        self.fail_fast = fail_fast
        self.env = dict(env) if env else None
        self.max_output_chars = max_output_chars

    @classmethod
    def for_git_patch(
        cls,
        repo_dir: str | Path,
        commands: Sequence[str | Sequence[str]],
        *,
        base_rev: str = "HEAD",
        timeout_seconds: float = 120.0,
        fail_fast: bool = True,
        env: Mapping[str, str] | None = None,
        max_output_chars: int = 4000,
    ) -> CommandVerifier:
        """Verify `attempt.diff` cleanly inside a temporary detached `git worktree`."""
        return cls(
            commands,
            cwd=repo_dir,
            apply_diff_in_worktree=True,
            base_rev=base_rev,
            timeout_seconds=timeout_seconds,
            fail_fast=fail_fast,
            env=env,
            max_output_chars=max_output_chars,
        )

    async def verify_attempt(self, goal: str, attempt: AgentAttempt) -> VerificationResult:
        """Execute configured commands against the workspace or a temporary patched worktree."""
        _ = goal
        started = time.perf_counter()
        target_cwd = self.cwd or Path.cwd()
        tmp_root: Path | None = None
        worktree_dir: Path | None = None

        try:
            if self.apply_diff_in_worktree:
                if not attempt.diff.strip():
                    return VerificationResult(
                        passed=False,
                        error="patch did not apply cleanly: empty diff",
                        summary="patch did not apply cleanly",
                        seconds=round(time.perf_counter() - started, 3),
                    )
                tmp_root = Path(tempfile.mkdtemp(prefix="s2gate-verify-"))
                worktree_dir = tmp_root / "wt"
                rc, _out, err = await _run_git(
                    ["worktree", "add", "--detach", str(worktree_dir), self.base_rev],
                    cwd=target_cwd,
                )
                if rc != 0:
                    err_txt = _tail_text(err, self.max_output_chars).strip()
                    return VerificationResult(
                        passed=False,
                        error=f"could not create git worktree at {self.base_rev}: {err_txt}",
                        summary="could not prepare git worktree",
                        seconds=round(time.perf_counter() - started, 3),
                    )
                rc, _out, err = await _run_git(
                    ["apply", "--whitespace=nowarn", "-"],
                    cwd=worktree_dir,
                    stdin_bytes=attempt.diff.encode("utf-8"),
                )
                if rc != 0:
                    err_txt = _tail_text(err, self.max_output_chars).strip()
                    return VerificationResult(
                        passed=False,
                        error=f"patch did not apply cleanly: {err_txt}",
                        summary="patch did not apply cleanly",
                        seconds=round(time.perf_counter() - started, 3),
                    )
                run_cwd = worktree_dir
            else:
                run_cwd = target_cwd

            checks: list[CheckResult] = []
            for cmd in self.commands:
                chk = await _run_one_command(
                    cmd,
                    cwd=run_cwd,
                    timeout_seconds=self.timeout_seconds,
                    env=self.env,
                    max_output_chars=self.max_output_chars,
                )
                checks.append(chk)
                if not chk.passed and self.fail_fast:
                    break

            elapsed = round(time.perf_counter() - started, 3)
            all_passed = bool(checks) and all(c.passed for c in checks)
            if all_passed:
                summary = f"{len(checks)}/{len(self.commands)} checks passed ({elapsed:.1f}s)"
            else:
                first_fail = next((c for c in checks if not c.passed), checks[-1])
                if first_fail.timed_out:
                    summary = f"check timed out: '{first_fail.command}' (>{self.timeout_seconds:.0f}s)"
                else:
                    summary = f"check failed: '{first_fail.command}' (exit {first_fail.returncode})"
            return VerificationResult(
                passed=all_passed,
                checks=checks,
                seconds=elapsed,
                summary=summary,
            )
        finally:
            if worktree_dir is not None:
                await _run_git(
                    ["worktree", "remove", "--force", str(worktree_dir)],
                    cwd=target_cwd,
                )
            if tmp_root is not None:
                await asyncio.to_thread(remove_tree_sync, tmp_root)
            if worktree_dir is not None:
                await _run_git(["worktree", "prune"], cwd=target_cwd)
