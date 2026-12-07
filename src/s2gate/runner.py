"""Worktree-isolated CLI agent runner wiring TokenCapProxy, verification, and System 2 handoff."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from s2gate.diff_context import ContextMode, build_context_from_git
from s2gate.guard import System1AbortError, System1Guard
from s2gate.orchestrator import (
    AgentAttempt,
    AttemptEvaluation,
    OrchestratorOutcome,
    SystemOrchestrator,
)
from s2gate.proxy import TokenCapProxy
from s2gate.verify import (
    AttemptVerifier,
    CommandVerifier,
    VerifierFn,
    kill_process_tree_sync,
    remove_tree_sync,
)

_TEMPLATE_VAR_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[bytes]:
    """Run one git command in `cwd` without invoking a shell."""
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=stdin_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def format_command_template(template: str, variables: Mapping[str, str]) -> str:
    """Substitute known `{key}` placeholders while leaving unrelated braces untouched."""
    return _TEMPLATE_VAR_RE.sub(
        lambda match: str(variables[match.group(1)])
        if match.group(1) in variables
        else match.group(0),
        template,
    )


def capture_worktree_diff(worktree_dir: Path, base_rev: str = "HEAD") -> str:
    """Capture tracked edits and new untracked files in `worktree_dir` as one unified diff."""
    run_git(["add", "-N", "--", "."], cwd=worktree_dir)
    res = run_git(["diff", "--no-ext-diff", base_rev], cwd=worktree_dir)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff failed in worktree: {err}")
    return res.stdout.decode("utf-8", errors="replace")


def apply_patch_to_repo(repo_dir: Path, diff: str) -> None:
    """Validate and apply `diff` cleanly to `repo_dir`."""
    if not diff.strip():
        return
    raw = diff.encode("utf-8")
    chk = run_git(["apply", "--check", "--whitespace=nowarn", "-"], cwd=repo_dir, stdin_bytes=raw)
    if chk.returncode != 0:
        err = chk.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"patch failed git apply --check: {err}")
    applied = run_git(["apply", "--whitespace=nowarn", "-"], cwd=repo_dir, stdin_bytes=raw)
    if applied.returncode != 0:
        err = applied.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git apply failed: {err}")


async def run_worktree_task(
    *,
    orchestrator: SystemOrchestrator,
    goal: str,
    repo_dir: Path,
    s1_cmd: str,
    s2_cmd: str,
    base_rev: str = "HEAD",
    s1_upstream_url: str = "",
    verify_commands: Sequence[str] = (),
    verify_timeout_seconds: float = 120.0,
    on_checks_pass: Literal["continue", "accept"] | None = None,
    context_mode: ContextMode = "pre_patch",
    max_context_chars: int = 40_000,
    output_patch: Path | None = None,
    apply_patch: bool = False,
    session_id: str = "",
) -> OrchestratorOutcome:
    """Execute external S1 and S2 agent commands in isolated git worktrees with gating & handoff."""
    repo_root = repo_dir.expanduser().resolve()
    rev_check = run_git(["rev-parse", "--verify", base_rev], cwd=repo_root)
    if rev_check.returncode != 0:
        err = rev_check.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Invalid git repository or base revision {base_rev!r} in {repo_root}: {err}")

    meta_dir = Path(tempfile.mkdtemp(prefix="s2gate-meta-"))
    wt_root = Path(tempfile.mkdtemp(prefix="s2gate-wt-"))
    goal_file = meta_dir / "goal.txt"
    goal_file.write_text(goal, encoding="utf-8")
    handoff_file = meta_dir / "handoff.txt"
    created_worktrees: list[Path] = []
    s1_worktree: Path | None = None

    effective_commands: list[str | list[str]] = list(verify_commands)
    effective_timeout = verify_timeout_seconds
    if not effective_commands and isinstance(orchestrator.verifier, CommandVerifier):
        effective_commands = list(orchestrator.verifier.commands)
        effective_timeout = orchestrator.verifier.timeout_seconds

    class _DynamicWorktreeVerifier:
        """Runs verification commands inside System 1's active worktree before cleanup."""

        async def verify_attempt(self, _goal: str, attempt: AgentAttempt):
            cwd = s1_worktree if (s1_worktree is not None and s1_worktree.exists()) else repo_root
            verifier = CommandVerifier(
                effective_commands,
                cwd=cwd,
                timeout_seconds=effective_timeout,
            )
            return await verifier.verify_attempt(_goal, attempt)

    task_verifier: AttemptVerifier | VerifierFn | None = orchestrator.verifier
    if effective_commands:
        task_verifier = _DynamicWorktreeVerifier()

    task_gate = SystemOrchestrator(
        orchestrator.decision_client,
        escalate_threshold=orchestrator.escalate_threshold,
        max_system1_output_tokens=orchestrator.max_system1_output_tokens,
        max_system1_seconds=orchestrator.max_system1_seconds,
        max_system1_steps=orchestrator.max_system1_steps,
        max_repeated_actions=orchestrator.max_repeated_actions,
        verifier=task_verifier,
        on_checks_pass=on_checks_pass or orchestrator.on_checks_pass,
        risk_mode=orchestrator.risk_mode,
        hybrid_telemetry_weight=orchestrator.hybrid_telemetry_weight,
        hybrid_token_scale=orchestrator.hybrid_token_scale,
        split_large_diffs=orchestrator.split_large_diffs,
        retry_threshold=orchestrator.retry_threshold,
        retry_on_failure=orchestrator.retry_on_failure,
        pairwise_escalate_threshold=orchestrator.pairwise_escalate_threshold,
        on_decision_error=orchestrator.on_decision_error,
        decision_usd_per_mtok_input=orchestrator.decision_usd_per_mtok_input,
        on_event=orchestrator.on_event,
    )

    def _create_worktree(name: str) -> Path:
        wt_dir = wt_root / name
        res = run_git(["worktree", "add", "--detach", str(wt_dir), base_rev], cwd=repo_root)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git worktree add failed for {name}: {err}")
        created_worktrees.append(wt_dir)
        return wt_dir

    async def _run_s1(guard: System1Guard) -> AgentAttempt:
        nonlocal s1_worktree
        s1_wt = _create_worktree("s1")
        s1_worktree = s1_wt

        proxy: TokenCapProxy | None = None
        if s1_upstream_url.strip():
            proxy = TokenCapProxy(s1_upstream_url.strip(), guard=guard)
            await proxy.start()

        s1_proc: asyncio.subprocess.Process | None = None
        started = time.perf_counter()
        try:
            local_base = proxy.base_url if proxy is not None else s1_upstream_url.strip()
            variables = {
                "goal": goal,
                "goal_file": str(goal_file),
                "repo": str(repo_root),
                "worktree": str(s1_wt),
                "base_url": local_base,
                "handoff_file": "",
                "reason": "",
            }
            cmd_str = format_command_template(s1_cmd, variables)
            env = os.environ.copy()
            env["S2GATE_GOAL"] = goal
            env["S2GATE_GOAL_FILE"] = str(goal_file)
            env["S2GATE_REPO"] = str(repo_root)
            env["S2GATE_WORKTREE"] = str(s1_wt)
            if local_base:
                env["OPENAI_BASE_URL"] = local_base
                env["S2GATE_LOCAL_BASE_URL"] = local_base

            create_kwargs: dict[str, object] = {
                "cwd": str(s1_wt),
                "env": env,
            }
            if os.name != "nt":
                create_kwargs["start_new_session"] = True
            s1_proc = await asyncio.create_subprocess_shell(cmd_str, **create_kwargs)  # type: ignore[arg-type]

            cancel_ev = guard.get_async_cancel_event()
            guard.add_abort_callback(lambda _err: kill_process_tree_sync(s1_proc))

            wait_proc = asyncio.create_task(s1_proc.wait())
            wait_cancel = asyncio.create_task(cancel_ev.wait())
            try:
                done, _pending = await asyncio.wait(
                    {wait_proc, wait_cancel}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for task in (wait_proc, wait_cancel):
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

            if guard.aborted and guard.abort_error is not None:
                kill_process_tree_sync(s1_proc)
                try:
                    await asyncio.wait_for(s1_proc.wait(), timeout=5.0)
                except TimeoutError:
                    pass
                partial = ""
                try:
                    partial = capture_worktree_diff(s1_wt, base_rev)
                except Exception:
                    partial = ""
                err = guard.abort_error
                raise System1AbortError(
                    err.decided_by,
                    err.reason,
                    tokens_out=guard.tokens_out,
                    steps=guard.steps,
                    seconds=round(time.perf_counter() - started, 3),
                    partial_diff=partial,
                )

            rc = int(s1_proc.returncode or 0)
            elapsed = round(time.perf_counter() - started, 3)
            diff = capture_worktree_diff(s1_wt, base_rev)
            context = (
                build_context_from_git(
                    diff,
                    repo_root,
                    rev=base_rev,
                    max_context_chars=max_context_chars,
                    mode=context_mode,
                )
                if diff.strip() and max_context_chars > 0
                else ""
            )
            tokens_out = proxy.stats.tokens_out if proxy is not None else guard.tokens_out
            steps = (
                max(1, proxy.stats.metered_requests)
                if (proxy is not None and proxy.stats.metered_requests > 0)
                else max(guard.steps, 1 if diff.strip() else 0)
            )
            return AgentAttempt(
                diff=diff,
                completed=(rc == 0),
                exit_status="Submitted" if rc == 0 else f"ExitCode:{rc}",
                context=context,
                steps=steps,
                tokens_out=tokens_out,
                seconds=elapsed,
            )
        except BaseException:
            if s1_proc is not None and s1_proc.returncode is None:
                kill_process_tree_sync(s1_proc)
            raise
        finally:
            if proxy is not None:
                try:
                    await proxy.close()
                except asyncio.CancelledError:
                    await proxy.close()

    async def _run_s2(verdict: AttemptEvaluation) -> AgentAttempt:
        s2_wt = _create_worktree("s2")
        handoff_txt = verdict.handoff_summary()
        handoff_file.write_text(handoff_txt, encoding="utf-8")

        variables = {
            "goal": goal,
            "goal_file": str(goal_file),
            "repo": str(repo_root),
            "worktree": str(s2_wt),
            "base_url": "",
            "handoff_file": str(handoff_file),
            "reason": verdict.reason,
        }
        cmd_str = format_command_template(s2_cmd, variables)
        env = os.environ.copy()
        env["S2GATE_GOAL"] = goal
        env["S2GATE_GOAL_FILE"] = str(goal_file)
        env["S2GATE_REPO"] = str(repo_root)
        env["S2GATE_WORKTREE"] = str(s2_wt)
        env["S2GATE_HANDOFF_FILE"] = str(handoff_file)
        env["S2GATE_ESCALATION_REASON"] = verdict.reason
        env["S2GATE_ESCALATION_DECIDED_BY"] = verdict.decided_by

        started = time.perf_counter()
        create_kwargs: dict[str, object] = {
            "cwd": str(s2_wt),
            "env": env,
        }
        if os.name != "nt":
            create_kwargs["start_new_session"] = True
        s2_proc = await asyncio.create_subprocess_shell(cmd_str, **create_kwargs)  # type: ignore[arg-type]
        try:
            rc = await s2_proc.wait()
        except BaseException:
            if s2_proc.returncode is None:
                kill_process_tree_sync(s2_proc)
            raise

        elapsed = round(time.perf_counter() - started, 3)
        diff = capture_worktree_diff(s2_wt, base_rev)
        return AgentAttempt(
            diff=diff,
            completed=(rc == 0),
            exit_status="Submitted" if rc == 0 else f"ExitCode:{rc}",
            seconds=elapsed,
        )

    try:
        outcome = await task_gate.run_task(
            goal=goal,
            run_system1=_run_s1,
            run_system2=_run_s2,
            session_id=session_id,
        )
    finally:
        for wt in created_worktrees:
            run_git(["worktree", "remove", "--force", str(wt)], cwd=repo_root)
        run_git(["worktree", "prune"], cwd=repo_root)
        remove_tree_sync(wt_root)
        remove_tree_sync(meta_dir)

    if output_patch is not None:
        out_path = output_patch.expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(outcome.final_diff, encoding="utf-8")
    if apply_patch and outcome.final_diff.strip():
        apply_patch_to_repo(repo_root, outcome.final_diff)
    return outcome
