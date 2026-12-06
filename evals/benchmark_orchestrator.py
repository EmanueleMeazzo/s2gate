"""End-to-end s2gate benchmark: local System 1 + Decision-1 + frontier System 2.

Two task sets are supported. SWE-bench Verified is read from a parquet file (`--dataset`).
SWE-bench Pro is read from a folder of V2 task folders (`--pro-tasks`, the `v2/tasks` folder
of scaleapi/SWE-bench_Pro-os), runs in images named `<--pro-image-repo>:<task id>`, and is
graded by each task's own `tests/test.sh`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s2gate.backends.decision import PROVIDERS, AttemptScore, DecisionClient
from s2gate.config import OrchestratorConfig, resolve_decision_endpoint
from s2gate.diff_context import build_context_from_sources
from s2gate.orchestrator import AgentAttempt, EmptyCloudAttemptError, SystemOrchestrator

DATASET_ENV = "S2GATE_BENCH_DATASET"
# The container tool that runs the task images: podman, or docker where images are built locally.
CONTAINER_CLI = os.environ.get("S2GATE_BENCH_CONTAINER_CLI", "podman")
# Task images built on an ARM machine by evals/arm_images.py carry this prefix and are never pulled.
ARM_IMAGE_PREFIX = "sweb.eval.arm64."
# Where the repository is inside a task image.
VERIFIED_WORKDIR = "/testbed"
PRO_WORKDIR = "/app"
# SWE-bench Pro gives a task 1 CPU and 4 GB; the checks of the ARM images ran with these.
PRO_GRADE_RESOURCES = ("--cpus", "4", "--memory", "8g")
PRO_GRADE_TIMEOUT = 3300
# Applies the patch the way V2's solve.sh applies the reference patch, then runs V2's verifier.
PRO_GRADE_SCRIPT = """\
cd /app 2>/dev/null || cd /testbed || exit 97
if [ -f /solution/patch.diff ]; then
  (git apply --verbose /solution/patch.diff || patch --fuzz=5 -p1 -i /solution/patch.diff) \\
    || { echo s2gate-patch-did-not-apply; exit 96; }
fi
bash /tests/test.sh
echo "s2gate-test-exit=$?"
echo "--- run script stderr (tail)"; tail -n 25 /logs/verifier/run-script-stderr.txt 2>/dev/null
echo "--- run script stdout (tail)"; tail -n 40 /logs/verifier/run-script-stdout.txt 2>/dev/null
echo "s2gate-reward=$(cat /logs/verifier/reward.txt 2>/dev/null || echo missing)"
"""
# Kept from the project's earlier name: changing it would reorder the tasks.
ORDER_SEED = "callosum-e2e-repair-v1"
PRICES = {
    "gpt-6.2-sol": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "inkling-2-mini": (0.0, 0.0),
    "qwen4-35b-a3b": (0.0, 0.0),
    "qwen/qwen4-35b-a3b-fp8": (0.0, 0.0),
    "vllm-sr/d3": (0.0, 0.0),
}
DECISION_EST_PRICES = (
    0.042,
    0.0,
)  # published Azure AI Foundry Decision-1 rate ($0.042/MTok input, $0 output); local vllm-sr/d3 is $0.00

PRE_ROUTE_SWEEP = (0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80)
CASCADE_SWEEP = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
HYBRID_SWEEP = (
    (0.65, 0.40),
    (0.65, 0.50),
    (0.65, 0.60),
    (0.65, 0.70),
    (0.55, 0.50),
    (0.75, 0.50),
)


def filter_by_difficulty(
    rows: list[dict[str, Any]], difficulties: tuple[str, ...] | list[str]
) -> list[dict[str, Any]]:
    """Keep only tasks whose `difficulty` matches `difficulties` (all rows if empty)."""
    wanted = {d.strip() for d in difficulties if d.strip()}
    if not wanted:
        return list(rows)
    return [r for r in rows if r.get("difficulty") in wanted]


def task_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic hash ordering over SWE-bench Verified tasks."""
    return sorted(
        rows,
        key=lambda r: hashlib.sha256(f"{ORDER_SEED}/{r['instance_id']}".encode()).hexdigest(),
    )


def usd_for(model: str, tokens_in: int, tokens_out: int) -> float:
    known = [name for name in PRICES if model.startswith(name) or model.endswith(name)]
    if not known:
        raise KeyError(f"no list price recorded for {model!r}")
    paid_in, paid_out = PRICES[max(known, key=len)]
    return (tokens_in * paid_in + tokens_out * paid_out) / 1e6


def _sh(*cmd: str, timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def list_podman_images() -> set[str]:
    res = _sh(CONTAINER_CLI, "images", "--format", "{{.Repository}}:{{.Tag}}", timeout=60)
    if res.returncode != 0:
        return set()
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


def task_image(dataset_image: str, instance_id: str, arch: str = "x86_64") -> str:
    """Name of the container image a task runs in.

    ``x86_64`` is the image the dataset names, pulled from Docker Hub. ``arm64`` is the
    image ``evals/arm_images.py`` builds on an ARM machine from the same recipe.
    """
    if arch == "arm64":
        return f"{ARM_IMAGE_PREFIX}{instance_id}:latest".lower()
    return "docker.io/" + dataset_image


def load_pro_tasks(tasks_dir: Path) -> list[dict[str, Any]]:
    """One row per SWE-bench Pro V2 task folder in `tasks_dir`, shaped like a dataset row.

    A task folder holds `instruction.md` (the statement the agent gets) and `tests/test.sh`
    (the verifier). Folders without both are skipped.
    """
    rows = []
    for folder in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
        statement = folder / "instruction.md"
        if not statement.is_file() or not (folder / "tests" / "test.sh").is_file():
            continue
        difficulty = ""
        if (folder / "task.toml").is_file():
            try:
                meta = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))
                difficulty = str((meta.get("metadata") or {}).get("difficulty") or "")
            except (tomllib.TOMLDecodeError, AttributeError):
                difficulty = ""
        rows.append(
            {
                "instance_id": folder.name,
                "problem_statement": statement.read_text(encoding="utf-8"),
                "difficulty": difficulty,
                "pro_task_dir": str(folder.resolve()),
            }
        )
    return rows


def pro_task_image(repo: str, instance_id: str) -> str:
    """Name of the image a SWE-bench Pro task runs in: the task id is the tag."""
    return f"{repo.rstrip(':')}:{instance_id}"


def _names_a_registry(image: str) -> bool:
    """Whether `image` starts with a registry host, as in `ghcr.io/owner/name:tag`."""
    first, slash, _ = image.partition("/")
    return bool(slash) and ("." in first or ":" in first or first == "localhost")


def ensure_image(image: str) -> None:
    if image in list_podman_images():
        return
    if image.startswith(ARM_IMAGE_PREFIX):
        raise RuntimeError(f"{image} is not on this machine; build it with evals/arm_images.py")
    if not _names_a_registry(image):
        # A bare name would be looked up on Docker Hub, where anyone may own it.
        raise RuntimeError(f"{image} is not on this machine and names no registry; build it first")
    pulled = _sh(CONTAINER_CLI, "pull", image, timeout=3600)
    if pulled.returncode != 0:
        raise RuntimeError(f"{CONTAINER_CLI} pull {image} failed: {pulled.stderr[-300:]}")


def make_opus_model(api_base: str, api_key: str):
    """Build mini-swe-agent LitellmModel for Claude Opus 5.5."""
    from minisweagent.config import builtin_config_dir, get_config_from_spec
    from minisweagent.models.litellm_model import LitellmModel

    base_cfg = get_config_from_spec(str(builtin_config_dir / "benchmarks" / "swebench.yaml"))
    model_cfg = dict(base_cfg["model"])
    model_cfg["model_name"] = "anthropic/claude-opus-5-5"
    model_cfg["model_kwargs"] = {
        "api_base": api_base.rstrip("/"),
        "api_key": api_key,
        "drop_params": True,
        "timeout": 120,
    }
    return base_cfg, LitellmModel(**model_cfg)


def chat_usage(messages: list[dict[str, Any]]) -> tuple[int, int, int, float]:
    """Count model calls, prompt/completion tokens, and LiteLLM cost from LitellmModel history."""
    calls, tokens_in, tokens_out, litellm_usd = 0, 0, 0, 0.0
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("extra"), dict):
            extra = msg["extra"]
            calls += 1
            litellm_usd += float(extra.get("cost") or 0.0)
            usage = (extra.get("response") or {}).get("usage") or msg.get("usage") or {}
            tokens_in += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            tokens_out += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return calls, tokens_in, tokens_out, round(litellm_usd, 6)


def grade_patch(
    spec: Any, image: str, patch: str, work: Path, tag: str, *, require_patch: bool = True
) -> dict[str, Any]:
    """Apply `patch` in a fresh container and run SWE-bench's test script.

    An empty patch is not run and counts as unresolved. With ``require_patch=False`` the
    tests run on the unchanged code instead, which is how an image is checked: without a
    fix the task must come out unresolved.
    """
    has_patch = bool(patch.strip())
    if not has_patch and require_patch:
        return {"applied": False, "resolved": False}
    (work / f"{tag}.diff").write_text(patch, encoding="utf-8", newline="\n")
    (work / f"{tag}-eval.sh").write_text(spec.eval_script, encoding="utf-8", newline="\n")
    name = f"cc-grade-{tag}"[:48]
    _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)
    started = _sh(CONTAINER_CLI, "run", "-d", "--name", name, image, "sleep", "2h", timeout=120)
    if started.returncode != 0:
        return {"applied": False, "resolved": None, "error": started.stderr[-250:] or "container start failed"}
    try:
        _sh(CONTAINER_CLI, "cp", str(work / f"{tag}-eval.sh"), f"{name}:/eval.sh", timeout=60)
        if has_patch:
            _sh(CONTAINER_CLI, "cp", str(work / f"{tag}.diff"), f"{name}:/tmp/patch.diff", timeout=60)
            applied = _sh(
                CONTAINER_CLI, "exec", "-w", "/testbed", name,
                "git", "apply", "--verbose", "/tmp/patch.diff",
                timeout=120,
            )
            if applied.returncode != 0:
                return {"applied": False, "resolved": False, "apply_error": applied.stderr[-250:]}
        ran = subprocess.run(
            [CONTAINER_CLI, "exec", name, "/bin/bash", "/eval.sh"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2400,
            check=False,
        )
        log_path = work / f"{tag}-test-output.txt"
        log_path.write_text(ran.stdout, encoding="utf-8")
        from swebench.harness.grading import get_eval_report

        prediction = {
            "instance_id": spec.instance_id,
            "model_patch": patch if has_patch else "(no patch: tests run on the unchanged code)",
            "model_name_or_path": tag,
        }
        report = get_eval_report(
            test_spec=spec,
            prediction=prediction,
            test_log_path=str(log_path),
            include_tests_status=True,
        )
        return {"applied": has_patch, "resolved": bool(report[spec.instance_id]["resolved"])}
    except Exception as exc:  # noqa: BLE001
        return {"applied": False, "resolved": None, "error": f"{type(exc).__name__}: {str(exc)[:250]}"}
    finally:
        _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)


def grade_pro_patch(
    task_dir: Path, image: str, patch: str, work: Path, tag: str, *, require_patch: bool = True
) -> dict[str, Any]:
    """Apply `patch` in a fresh container without network and run the task's own verifier.

    `task_dir` is the SWE-bench Pro V2 task folder; its `tests` folder is mounted at `/tests`
    and `tests/test.sh` writes the reward (1 or 0). An empty patch is not run and counts as
    unresolved. With ``require_patch=False`` the verifier runs on the unchanged code, which
    is how an image is checked.
    """
    has_patch = bool(patch.strip())
    if not has_patch and require_patch:
        return {"applied": False, "resolved": False}
    work = work.resolve()
    name = f"cc-grade-{tag}"[:48]
    mounts = ["-v", f"{(task_dir / 'tests').resolve()}:/tests:ro"]
    if has_patch:
        patch_file = work / f"{tag}.diff"
        patch_file.write_text(patch, encoding="utf-8", newline="\n")
        mounts += ["-v", f"{patch_file}:/solution/patch.diff:ro"]
    _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)
    try:
        ran = subprocess.run(
            [
                CONTAINER_CLI, "run", "--rm", "--name", name, "--network", "none",
                *PRO_GRADE_RESOURCES, *mounts, image, "bash", "-c", PRO_GRADE_SCRIPT,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PRO_GRADE_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)
        return {"applied": False, "resolved": None, "error": f"verifier ran over {PRO_GRADE_TIMEOUT} s"}
    (work / f"{tag}-test-output.txt").write_text(ran.stdout, encoding="utf-8")
    lines = ran.stdout.splitlines()
    if "s2gate-patch-did-not-apply" in lines:
        return {"applied": False, "resolved": False, "apply_error": "\n".join(lines[-8:])[-250:]}
    rewards = [line.partition("=")[2].strip() for line in lines if line.startswith("s2gate-reward=")]
    if not rewards or rewards[-1] not in ("0", "1"):
        tail = "\n".join(lines[-6:])[-200:]
        return {"applied": False, "resolved": None, "error": f"the verifier wrote no reward: {tail}"}
    return {"applied": has_patch, "resolved": rewards[-1] == "1"}


def extract_pre_patch_context(
    image: str, diff_text: str, tag: str, workdir: str = VERIFIED_WORKDIR
) -> str:
    """Read original `HEAD` files from the task image around changed hunks."""
    if not diff_text.strip():
        return ""
    name = f"cc-ctx-{tag}"[:48]
    _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)
    started = _sh(CONTAINER_CLI, "run", "-d", "--name", name, image, "sleep", "30m", timeout=120)
    if started.returncode != 0:
        return ""
    cache: dict[str, str | None] = {}
    try:
        def read_original(rel_path: str) -> str | None:
            if rel_path not in cache:
                res = _sh(
                    CONTAINER_CLI, "exec", "-w", workdir, name, "git", "show", f"HEAD:{rel_path}",
                    timeout=60,
                )
                cache[rel_path] = res.stdout if res.returncode == 0 else None
            return cache[rel_path]

        return build_context_from_sources(
            diff_text, read_original, context_lines=60, max_context_chars=40_000
        )
    finally:
        _sh(CONTAINER_CLI, "rm", "-f", name, timeout=60)


def mcnemar_exact_p(saved: int, regressed: int) -> float:
    """Two-sided exact binomial sign-test p-value on discordant pairs."""
    n = saved + regressed
    if n == 0:
        return 1.0
    k = min(saved, regressed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, round(2 * tail, 6))


def make_local_model(
    api_base: str,
    api_key: str = "local",
    model_name: str = "openai/inkling-2-mini",
    reasoning_effort: str = "low",
):
    """Build mini-swe-agent LitellmModel for a local OpenAI-compatible System 1 endpoint."""
    from minisweagent.config import builtin_config_dir, get_config_from_spec
    from minisweagent.models.litellm_model import LitellmModel

    base_cfg = get_config_from_spec(str(builtin_config_dir / "benchmarks" / "swebench.yaml"))
    model_cfg = dict(base_cfg["model"])
    model_cfg["model_name"] = model_name
    model_cfg["cost_tracking"] = "ignore_errors"
    model_kwargs: dict[str, Any] = {
        "api_base": api_base.rstrip("/"),
        "api_key": api_key or "local",
        "drop_params": True,
        "timeout": 120,
    }
    if reasoning_effort.strip():
        model_kwargs["extra_body"] = {"reasoning_effort": reasoning_effort.strip()}
    model_cfg["model_kwargs"] = model_kwargs
    return base_cfg, LitellmModel(**model_cfg)


def agent_environment(
    base_environment: dict[str, Any] | None, *, allow_network: bool = False
) -> dict[str, Any]:
    """Container settings for one agent run, laid over mini-swe-agent's SWE-bench config.

    The task container starts without network access unless ``allow_network`` is set.
    With network access an agent can download a later release of the project, or the
    commit that fixed the task, and copy the fix. The model itself is called from the
    host, so the container needs no network.
    """
    settings: dict[str, Any] = {"executable": CONTAINER_CLI, "pull_timeout": 1800}
    if not allow_network:
        run_args = list((base_environment or {}).get("run_args") or ["--rm"])
        settings["run_args"] = [*run_args, "--network", "none"]
    return settings


def _run_agent(
    instance: dict[str, Any],
    image: str,
    *,
    base_cfg: dict[str, Any],
    model: Any,
    step_limit: int,
    cost_limit: float,
    wall_time_limit: int,
    allow_network: bool = False,
    workdir: str = VERIFIED_WORKDIR,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.run.benchmarks.swebench import get_sb_environment
    from minisweagent.utils.serialize import recursive_merge

    environment = agent_environment(base_cfg.get("environment"), allow_network=allow_network)
    if workdir != VERIFIED_WORKDIR:
        environment["cwd"] = workdir
    cfg = recursive_merge(
        base_cfg,
        {
            "agent": {
                "step_limit": step_limit,
                "cost_limit": cost_limit,
                "wall_time_limit_seconds": wall_time_limit,
            },
            "environment": environment,
        },
    )
    if workdir != VERIFIED_WORKDIR:
        # mini-swe-agent's SWE-bench prompts name /testbed; the repository is elsewhere.
        cfg["agent"] = {
            key: value.replace(VERIFIED_WORKDIR, workdir) if isinstance(value, str) else value
            for key, value in cfg["agent"].items()
        }
    env = get_sb_environment(cfg, {"instance_id": instance["instance_id"], "image_name": image})
    agent = DefaultAgent(model, env, **cfg["agent"])
    started = time.perf_counter()
    try:
        result = agent.run(instance["problem_statement"])
    except Exception as exc:  # noqa: BLE001
        result = {"exit_status": type(exc).__name__, "submission": "", "error": str(exc)[:300]}
    finally:
        if getattr(env, "container_id", None):
            _sh(CONTAINER_CLI, "rm", "-f", env.container_id, timeout=60)
    seconds = round(time.perf_counter() - started, 2)
    return result, agent.messages, seconds


def run_agent_local(
    instance: dict[str, Any],
    image: str,
    *,
    api_base: str,
    api_key: str,
    model_name: str,
    reasoning_effort: str,
    step_limit: int,
    wall_time_limit: int,
    work: Path,
    allow_network: bool = False,
    workdir: str = VERIFIED_WORKDIR,
) -> dict[str, Any]:
    """Run local System 1 coding agent in Podman and record artifacts."""
    base_cfg, model = make_local_model(
        api_base, api_key=api_key, model_name=model_name, reasoning_effort=reasoning_effort
    )
    result, messages, seconds = _run_agent(
        instance,
        image,
        base_cfg=base_cfg,
        model=model,
        step_limit=step_limit,
        cost_limit=0.0,
        wall_time_limit=wall_time_limit,
        allow_network=allow_network,
        workdir=workdir,
    )
    calls, tok_in, tok_out, _ = chat_usage(messages)
    submission = str(result.get("submission") or "")
    (work / "s1.diff").write_text(submission, encoding="utf-8", newline="\n")
    (work / "s1-session.json").write_text(json.dumps(messages, default=str), encoding="utf-8")
    return {
        "exit_status": result.get("exit_status", ""),
        "error": result.get("error", ""),
        "submission": submission,
        "patch_chars": len(submission),
        "calls": calls,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "usd": 0.0,
        "seconds": seconds,
    }


def run_agent_system2(
    instance: dict[str, Any],
    image: str,
    *,
    api_base: str,
    api_key: str,
    step_limit: int,
    cost_limit: float,
    wall_time_limit: int,
    work: Path,
    allow_network: bool = False,
    workdir: str = VERIFIED_WORKDIR,
) -> dict[str, Any]:
    """Run frontier Claude Opus 5.5 System 2 coding agent in Podman and record artifacts."""
    base_cfg, model = make_opus_model(api_base, api_key)
    result, messages, seconds = _run_agent(
        instance,
        image,
        base_cfg=base_cfg,
        model=model,
        step_limit=step_limit,
        cost_limit=cost_limit,
        wall_time_limit=wall_time_limit,
        allow_network=allow_network,
        workdir=workdir,
    )
    calls, tok_in, tok_out, litellm_usd = chat_usage(messages)
    submission = str(result.get("submission") or "")
    (work / "s2.diff").write_text(submission, encoding="utf-8", newline="\n")
    (work / "s2-session.json").write_text(json.dumps(messages, default=str), encoding="utf-8")
    return {
        "exit_status": result.get("exit_status", ""),
        "error": result.get("error", ""),
        "submission": submission,
        "patch_chars": len(submission),
        "calls": calls,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "usd": round(usd_for("claude-opus-5-5", tok_in, tok_out), 4),
        "litellm_usd": litellm_usd,
        "seconds": seconds,
    }


def _short_tag(task: str) -> str:
    return hashlib.sha1(task.encode("utf-8")).hexdigest()[:10]


def evaluate_task(
    instance: dict[str, Any],
    *,
    preexisting_images: set[str],
    work_root: Path,
    decision_client: DecisionClient,
    s1_base: str,
    s1_key: str,
    s1_model: str,
    s1_reasoning_effort: str,
    s1_steps: int,
    s1_wall_time: int,
    anth_base: str,
    anth_key: str,
    s2_steps: int,
    s2_cost_limit: float,
    s2_wall_time: int,
    add_spend: Any = None,
    baseline_item: dict[str, Any] | None = None,
    allow_agent_network: bool = False,
    image_arch: str = "x86_64",
    pro_image_repo: str = "",
) -> dict[str, Any]:
    """Run Decision pre-route, System 1, Decision post-eval, and System 2 for one task.

    A row from `load_pro_tasks` (it carries `pro_task_dir`) is a SWE-bench Pro task: it runs
    in `<pro_image_repo>:<task id>` with the repository at `/app` and is graded by its own
    verifier. Any other row is a SWE-bench Verified task.
    """
    task = instance["instance_id"]
    work = work_root / task
    work.mkdir(parents=True, exist_ok=True)
    short_tag = _short_tag(task)

    reuse_s2 = (
        baseline_item is not None
        and isinstance(baseline_item.get("pre_route"), dict)
        and isinstance(baseline_item.get("system2"), dict)
    )
    if reuse_s2:
        assert baseline_item is not None
        pre_route_record = dict(baseline_item["pre_route"])
    else:
        pre = asyncio.run(decision_client.route_task(instance["problem_statement"], threshold=0.5))
        diff_ans = pre.raw_answers.get("difficulty") or {}
        pre_route_record = {
            "p_system2": pre.p_system2,
            "choice": pre.choice,
            "confidence": pre.confidence,
            "difficulty_score": diff_ans.get("score"),
            "seconds": pre.seconds,
            "usage": pre.usage,
        }

    pro_task_dir = instance.get("pro_task_dir")
    if pro_task_dir:
        image = pro_task_image(pro_image_repo, task)
        workdir = PRO_WORKDIR

        def grade(diff: str, tag: str) -> dict[str, Any]:
            return grade_pro_patch(Path(pro_task_dir), image, diff, work, tag)

    else:
        from swebench.harness.utils import make_test_spec

        spec = make_test_spec(instance)
        image = task_image(spec.image, task, image_arch)
        workdir = VERIFIED_WORKDIR

        def grade(diff: str, tag: str) -> dict[str, Any]:
            return grade_patch(spec, image, diff, work, tag=tag)

    ensure_image(image)
    try:
        s1 = run_agent_local(
            instance,
            image,
            api_base=s1_base,
            api_key=s1_key,
            model_name=s1_model,
            reasoning_effort=s1_reasoning_effort,
            step_limit=s1_steps,
            wall_time_limit=s1_wall_time,
            work=work,
            allow_network=allow_agent_network,
            workdir=workdir,
        )
        s1_diff = s1.pop("submission")
        s1_grade = grade(s1_diff, f"{short_tag}-s1")

        s1_complete = bool(s1_diff.strip()) and s1.get("exit_status") == "Submitted"
        if s1_complete:
            # The client cuts the patch to 16,000 characters and the context to 12,000.
            ctx = extract_pre_patch_context(image, s1_diff, tag=f"{short_tag}-ctx", workdir=workdir)
            # Kept so the same attempt can be scored again later by another decision model.
            (work / "s1-context.txt").write_text(ctx, encoding="utf-8", newline="\n")
            scored = asyncio.run(
                decision_client.score_attempt(
                    instance["problem_statement"], s1_diff, ctx, steps=s1["calls"]
                )
            )
            post_record = _scored_post_eval(scored)
        else:
            post_record = _unfinished_post_eval(str(s1.get("exit_status", "")), len(s1_diff))

        if reuse_s2:
            assert baseline_item is not None
            s2_record = dict(baseline_item["system2"])
        else:
            s2 = run_agent_system2(
                instance,
                image,
                api_base=anth_base,
                api_key=anth_key,
                step_limit=s2_steps,
                cost_limit=s2_cost_limit,
                wall_time_limit=s2_wall_time,
                work=work,
                allow_network=allow_agent_network,
                workdir=workdir,
            )
            if add_spend is not None:
                add_spend(s2["usd"])
            s2_diff = s2.pop("submission")
            s2_grade = grade(s2_diff, f"{short_tag}-s2")
            s2_record = {**s2, **s2_grade}
    finally:
        if image not in preexisting_images:
            _sh(CONTAINER_CLI, "rmi", "-f", image, timeout=120)

    return {
        "task": task,
        "difficulty": instance.get("difficulty", ""),
        "pre_route": pre_route_record,
        "system1": {**s1, **s1_grade},
        "post_eval": post_record,
        "system2": s2_record,
    }


def _scored_post_eval(scored: AttemptScore, threshold: float = 0.5) -> dict[str, Any]:
    """The `post_eval` record of a finished attempt the decision model scored."""
    should_escalate = scored.p_fails >= threshold
    reason = (
        f"escalate (p_fails={scored.p_fails:.2f} >= {threshold:.2f}, p_system2={scored.p_system2:.2f})"
        if should_escalate
        else f"accept System 1 (p_fails={scored.p_fails:.2f} < {threshold:.2f}, p_system2={scored.p_system2:.2f})"
    )
    return {
        "p_fails": scored.p_fails,
        "p_system2": scored.p_system2,
        "score": scored.score,
        "should_escalate": should_escalate,
        "reason": reason,
        "auto_escalated": False,
        "seconds": scored.seconds,
        "usage": scored.usage,
    }


def _unfinished_post_eval(exit_status: str, patch_chars: int) -> dict[str, Any]:
    """The `post_eval` record of an attempt that did not finish; no decision call is made."""
    return {
        "p_fails": 1.0,
        "p_system2": 1.0,
        "score": 0.0,
        "should_escalate": True,
        "reason": (
            f"auto-escalate: incomplete System 1 exit_status={exit_status!r} "
            f"(patch_chars={patch_chars})"
        ),
        "auto_escalated": True,
        "seconds": 0.0,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Compute exact Mann-Whitney U AUROC (0.5 credit for ties; None if single-class)."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _is_valid_item(it: dict[str, Any]) -> bool:
    if it.get("error"):
        return False
    s1 = it.get("system1") or {}
    s2 = it.get("system2") or {}
    return (
        s1.get("resolved") is not None
        and s2.get("resolved") is not None
        and not s1.get("error")
        and not s2.get("error")
    )


def _is_s1_complete(s1: dict[str, Any]) -> bool:
    return bool(s1.get("patch_chars", 0)) and s1.get("exit_status") == "Submitted"


class _ReplayDecisionStub:
    """Stands in for `DecisionClient` and returns the scores recorded for one task."""

    def __init__(self, item: dict[str, Any], *, auto_only: bool = False) -> None:
        self.item = item
        self.auto_only = auto_only
        self.used_tokens_in = 0
        self.used_tokens_out = 0

    async def score_attempt(
        self, goal: str, diff: str, context: str = "", *, steps: int = 0
    ) -> AttemptScore:
        del goal, diff, context, steps
        if self.auto_only:
            # No decision model: every finished attempt is kept.
            return AttemptScore(
                p_fails=0.0,
                p_system2=0.0,
                score=4.0,
                usage={"input_tokens": 0, "output_tokens": 0},
                seconds=0.0,
            )
        post = self.item.get("post_eval") or {}
        usage = post.get("usage") or {}
        self.used_tokens_in += int(usage.get("input_tokens") or 0)
        self.used_tokens_out += int(usage.get("output_tokens") or 0)
        p_fails = float(post.get("p_fails", 0.5))
        return AttemptScore(
            p_fails=p_fails,
            p_system2=float(post.get("p_system2", p_fails)),
            score=float(post.get("score", 2.0)),
            usage=usage,
            seconds=float(post.get("seconds") or 0.0),
        )


def _decision_usd_est(tokens_in: int, tokens_out: int) -> float:
    return round(
        (tokens_in * DECISION_EST_PRICES[0] + tokens_out * DECISION_EST_PRICES[1]) / 1e6, 4
    )


def evaluate_policy(
    valid_items: list[dict[str, Any]],
    *,
    policy: str,
    pre_route_threshold: float = 0.65,
    escalate_threshold: float = 0.50,
    max_system1_output_tokens: int = 0,
    auto_only: bool = False,
) -> dict[str, Any]:
    """Evaluate one routing policy over valid benchmark records.

    `cascade` is the package's gate and runs through `SystemOrchestrator`. `pre_route` and
    `hybrid` choose from the task text before any attempt; they were measured for the report
    and are simulated here, because the package does not ship them.
    """
    effective = "cascade" if auto_only else policy
    n = len(valid_items)
    if n == 0:
        return {"tasks": 0, "resolved": 0}

    resolved = 0
    s1_accepted = 0
    s2_direct = 0
    s2_escalated = 0
    s2_usd = 0.0
    s2_litellm_usd = 0.0
    dec_in = 0
    dec_out = 0
    wall_total = 0.0
    discord_s1 = [0, 0]  # (policy_only, s1_only)
    discord_s2 = [0, 0]  # (policy_only, s2_only)

    async def _run_all() -> None:
        nonlocal resolved, s1_accepted, s2_direct, s2_escalated
        nonlocal s2_usd, s2_litellm_usd, dec_in, dec_out, wall_total

        for it in valid_items:
            s1 = it["system1"]
            s2 = it["system2"]

            pre_secs = 0.0
            direct_s2 = False
            if effective in {"pre_route", "hybrid"}:
                pre = it.get("pre_route") or {}
                pre_usage = pre.get("usage") or {}
                dec_in += int(pre_usage.get("input_tokens") or 0)
                dec_out += int(pre_usage.get("output_tokens") or 0)
                pre_secs = float(pre.get("seconds") or 0.0)
                direct_s2 = float(pre.get("p_system2", 0.5)) >= pre_route_threshold

            if direct_s2:
                # Sent to the cloud model on the task text alone; no local attempt.
                use_s2, escalated = True, False
                wall_total += 0.0 + float(s2.get("seconds", 0.0)) + round(pre_secs, 3)
            elif effective == "pre_route":
                # Kept on the local model on the task text alone; the attempt is not judged.
                use_s2, escalated = False, False
                wall_total += float(s1.get("seconds", 0.0)) + 0.0 + round(pre_secs, 3)
            else:
                stub = _ReplayDecisionStub(it, auto_only=auto_only)
                orch = SystemOrchestrator(
                    stub,  # type: ignore[arg-type]
                    escalate_threshold=escalate_threshold,
                    max_system1_output_tokens=max_system1_output_tokens,
                )

                async def _run_s1(rec: dict[str, Any] = s1) -> AgentAttempt:
                    exit_status = str(rec.get("exit_status", "Submitted"))
                    return AgentAttempt(
                        diff=("diff " if int(rec.get("patch_chars", 0)) > 0 else ""),
                        # mini-swe-agent reports a finished run as "Submitted".
                        completed=exit_status == "Submitted",
                        exit_status=exit_status,
                        steps=int(rec.get("calls", 0)),
                        tokens_out=int(rec.get("tokens_out", 0)),
                        seconds=float(rec.get("seconds", 0.0)),
                        usd=0.0,
                        resolved=bool(rec.get("resolved")),
                    )

                async def _run_s2(_verdict: Any, rec: dict[str, Any] = s2) -> AgentAttempt:
                    return AgentAttempt(
                        diff=("diff " if int(rec.get("patch_chars", 0)) > 0 else ""),
                        exit_status=str(rec.get("exit_status", "Submitted")),
                        steps=int(rec.get("calls", 0)),
                        seconds=float(rec.get("seconds", 0.0)),
                        usd=float(rec.get("usd", 0.0)),
                        resolved=bool(rec.get("resolved")),
                    )

                try:
                    outcome = await orch.run_task(
                        goal=it["task"], run_system1=_run_s1, run_system2=_run_s2
                    )
                    use_s2, escalated = outcome.selected_system == "system2", outcome.escalated
                    s1_secs, s2_secs = outcome.system1_seconds, outcome.system2_seconds
                    gate_secs = outcome.post_eval.seconds
                except EmptyCloudAttemptError as empty:
                    # Sent to the cloud model, which wrote no patch: paid for and not solved.
                    use_s2, escalated = True, True
                    s1_secs, s2_secs = empty.system1.seconds, empty.system2.seconds
                    gate_secs = empty.post_eval.seconds
                dec_in += stub.used_tokens_in
                dec_out += stub.used_tokens_out
                wall_total += s1_secs + s2_secs + round(pre_secs + gate_secs, 3)

            if not use_s2:
                s1_accepted += 1
            elif escalated:
                s2_escalated += 1
            else:
                s2_direct += 1

            ok = bool(s2["resolved"] if use_s2 else s1["resolved"])
            s1_ok = bool(s1["resolved"])
            s2_ok = bool(s2["resolved"])
            if ok:
                resolved += 1
            if ok and not s1_ok:
                discord_s1[0] += 1
            elif s1_ok and not ok:
                discord_s1[1] += 1
            if ok and not s2_ok:
                discord_s2[0] += 1
            elif s2_ok and not ok:
                discord_s2[1] += 1

            if use_s2:
                s2_usd += float(s2.get("usd", 0.0))
                s2_litellm_usd += float(s2.get("litellm_usd", s2.get("usd", 0.0)))

    asyncio.run(_run_all())

    s2_calls = s2_direct + s2_escalated
    s2_only_usd = sum(float(it["system2"].get("usd", 0.0)) for it in valid_items)
    r1 = sum(bool(it["system1"].get("resolved")) for it in valid_items)
    r2 = sum(bool(it["system2"].get("resolved")) for it in valid_items)
    f = s2_calls / n
    rand_expected = round((1.0 - f) * r1 + f * r2, 3)

    incomplete = [it for it in valid_items if not _is_s1_complete(it["system1"])]
    submitted = [it for it in valid_items if _is_s1_complete(it["system1"])]
    m = len(incomplete)
    random_above_auto: float | None = None
    has_extra_routing = (not auto_only) or max_system1_output_tokens > 0
    if has_extra_routing and policy in {"cascade", "hybrid"} and s2_calls >= m and len(submitted) > 0:
        inc_s2_resolved = sum(bool(it["system2"].get("resolved")) for it in incomplete)
        r1_sub = sum(bool(it["system1"].get("resolved")) for it in submitted)
        r2_sub = sum(bool(it["system2"].get("resolved")) for it in submitted)
        frac = (s2_calls - m) / len(submitted)
        random_above_auto = round(inc_s2_resolved + (1.0 - frac) * r1_sub + frac * r2_sub, 3)

    dec_est = _decision_usd_est(dec_in, dec_out)
    s2_usd_r = round(s2_usd, 4)
    total_usd_est = round(s2_usd_r + dec_est, 4)
    policy_label = (
        ("fluency_only" if max_system1_output_tokens > 0 else "auto_escalate_only")
        if auto_only
        else policy
    )
    return {
        "policy": policy_label,
        "pre_route_threshold": pre_route_threshold if policy in {"pre_route", "hybrid"} and not auto_only else None,
        "escalate_threshold": escalate_threshold if policy in {"cascade", "hybrid"} and not auto_only else None,
        "max_system1_output_tokens": max_system1_output_tokens if max_system1_output_tokens > 0 else None,
        "tasks": n,
        "resolved": resolved,
        "resolve_rate": round(resolved / n, 4),
        "s1_accepted": s1_accepted,
        "s2_direct": s2_direct,
        "s2_escalated": s2_escalated,
        "s2_calls": s2_calls,
        "s2_rate": round(f, 4),
        "s2_usd": s2_usd_r,
        "s2_litellm_usd": round(s2_litellm_usd, 4),
        "decision_tokens_in": dec_in,
        "decision_tokens_out": dec_out,
        "decision_usd_est": dec_est,
        "total_usd_est": total_usd_est,
        "usd_saved_pct_vs_s2": round((1.0 - total_usd_est / s2_only_usd) * 100.0, 2)
        if s2_only_usd > 0
        else 0.0,
        "resolved_per_usd": round(resolved / total_usd_est, 3) if total_usd_est > 0 else None,
        "wall_seconds_total": round(wall_total, 2),
        "wall_seconds_mean": round(wall_total / n, 2),
        "mcnemar_p_vs_s1": mcnemar_exact_p(discord_s1[0], discord_s1[1]),
        "mcnemar_p_vs_s2": mcnemar_exact_p(discord_s2[0], discord_s2[1]),
        "random_expected_resolved": rand_expected,
        "delta_vs_random": round(resolved - rand_expected, 3),
        "random_above_auto_resolved": random_above_auto,
    }


def summarize_orchestrator(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize System 1, System 2, Decision AUROCs, policies, and Pareto sweeps."""
    valid = [it for it in items if _is_valid_item(it)]
    n = len(valid)
    errors = len(items) - n
    diff_counts = dict(Counter(it.get("difficulty") or "unknown" for it in valid))

    s1_resolved = sum(bool(it["system1"]["resolved"]) for it in valid)
    s2_resolved = sum(bool(it["system2"]["resolved"]) for it in valid)
    s1_submitted = sum(_is_s1_complete(it["system1"]) for it in valid)
    s1_mean_sec = round(sum(float(it["system1"].get("seconds", 0.0)) for it in valid) / n, 2) if n else 0.0
    s2_usd = round(sum(float(it["system2"].get("usd", 0.0)) for it in valid), 4)
    s2_litellm = round(
        sum(float(it["system2"].get("litellm_usd", it["system2"].get("usd", 0.0))) for it in valid), 4
    )
    s2_mean_sec = round(sum(float(it["system2"].get("seconds", 0.0)) for it in valid) / n, 2) if n else 0.0

    both = sum(bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in valid)
    s1_only = sum(bool(it["system1"]["resolved"]) and not bool(it["system2"]["resolved"]) for it in valid)
    s2_only = sum(not bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in valid)
    neither = n - both - s1_only - s2_only

    # Diagnostics
    pre_p_s2 = [float((it.get("pre_route") or {}).get("p_system2", 0.5)) for it in valid]
    pre_diff = [float((it.get("pre_route") or {}).get("difficulty_score") or 2.0) for it in valid]
    s1_tok_out = [float((it.get("system1") or {}).get("tokens_out", 0)) for it in valid]
    all_p_fails = [float((it.get("post_eval") or {}).get("p_fails", 0.5)) for it in valid]
    s1_fails = [not bool(it["system1"]["resolved"]) for it in valid]
    s2_helps = [not bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in valid]

    sub_items = [it for it in valid if _is_s1_complete(it["system1"])]
    sub_p_fails = [float((it.get("post_eval") or {}).get("p_fails", 0.5)) for it in sub_items]
    sub_p_s2 = [float((it.get("post_eval") or {}).get("p_system2", 0.5)) for it in sub_items]
    sub_score = [float((it.get("post_eval") or {}).get("score", 2.0)) for it in sub_items]
    sub_s1_fails = [not bool(it["system1"]["resolved"]) for it in sub_items]
    sub_s2_helps = [
        not bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in sub_items
    ]
    sub_s1_resolves = [bool(it["system1"]["resolved"]) for it in sub_items]

    policies = {
        "auto_escalate_only": evaluate_policy(valid, policy="cascade", auto_only=True),
        "pre_route_default": evaluate_policy(valid, policy="pre_route", pre_route_threshold=0.65),
        "fluency_only": evaluate_policy(
            valid, policy="cascade", auto_only=True, max_system1_output_tokens=4500
        ),
        "cascade_pfails": evaluate_policy(valid, policy="cascade", escalate_threshold=0.50),
        "fluency_plus_decision": evaluate_policy(
            valid, policy="cascade", escalate_threshold=0.55, max_system1_output_tokens=4500
        ),
        "hybrid_default": evaluate_policy(
            valid,
            policy="hybrid",
            pre_route_threshold=0.65,
            escalate_threshold=0.55,
            max_system1_output_tokens=4500,
        ),
    }

    pareto_sweep = {
        "pre_route": [
            evaluate_policy(valid, policy="pre_route", pre_route_threshold=t)
            for t in PRE_ROUTE_SWEEP
        ],
        "cascade": [
            evaluate_policy(valid, policy="cascade", escalate_threshold=t)
            for t in CASCADE_SWEEP
        ],
        "hybrid": [
            evaluate_policy(valid, policy="hybrid", pre_route_threshold=pt, escalate_threshold=et)
            for pt, et in HYBRID_SWEEP
        ],
    }

    return {
        "tasks": n,
        "errors": errors,
        "difficulty_counts": diff_counts,
        "system1_only": {
            "resolved": s1_resolved,
            "resolve_rate": round(s1_resolved / n, 4) if n else 0.0,
            "submitted": s1_submitted,
            "incomplete": n - s1_submitted,
            "usd": 0.0,
            "mean_seconds": s1_mean_sec,
        },
        "system2_only": {
            "resolved": s2_resolved,
            "resolve_rate": round(s2_resolved / n, 4) if n else 0.0,
            "usd": s2_usd,
            "litellm_usd": s2_litellm,
            "resolved_per_usd": round(s2_resolved / s2_usd, 3) if s2_usd > 0 else None,
            "mean_seconds": s2_mean_sec,
        },
        "complementarity": {
            "both": both,
            "s1_only": s1_only,
            "s2_only": s2_only,
            "neither": neither,
            "union": both + s1_only + s2_only,
        },
        "diagnostics": {
            "pre_route_p_system2_auroc_s1_fails": auroc(pre_p_s2, s1_fails),
            "pre_route_p_system2_auroc_s2_helps": auroc(pre_p_s2, s2_helps),
            "pre_route_difficulty_auroc_s1_fails": auroc(pre_diff, s1_fails),
            "pre_route_difficulty_auroc_s2_helps": auroc(pre_diff, s2_helps),
            "s1_tokens_out_auroc_s1_fails": auroc(s1_tok_out, s1_fails),
            "s1_tokens_out_auroc_s2_helps": auroc(s1_tok_out, s2_helps),
            "post_eval_p_fails_auroc_all_s2_helps": auroc(all_p_fails, s2_helps),
            "post_eval_p_fails_auroc_submitted_s1_fails": auroc(sub_p_fails, sub_s1_fails),
            "post_eval_p_fails_auroc_submitted_s2_helps": auroc(sub_p_fails, sub_s2_helps),
            "post_eval_p_system2_auroc_submitted_s1_fails": auroc(sub_p_s2, sub_s1_fails),
            "post_eval_score_auroc_submitted_s1_resolves": auroc(sub_score, sub_s1_resolves),
        },
        "policies": policies,
        "pareto_sweep": pareto_sweep,
    }


def _verify_s1_endpoint(s1_base: str) -> None:
    url = f"{s1_base.rstrip('/')}/models"
    try:
        resp = httpx.get(url, timeout=10.0)
        resp.raise_for_status()
    except Exception as exc:
        raise RuntimeError(f"System 1 endpoint unreachable at {url}: {exc}") from exc


def _write_checkpoint(ckpt: Path, row: dict[str, Any]) -> None:
    tmp = ckpt.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    tmp.replace(ckpt)


def main() -> None:
    global CONTAINER_CLI  # noqa: PLW0603 - set once, before any container starts
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path(os.environ[DATASET_ENV]) if os.environ.get(DATASET_ENV) else None,
        help=f"parquet file of SWE-bench Verified tasks (or set {DATASET_ENV})",
    )
    p.add_argument(
        "--pro-tasks",
        type=Path,
        default=None,
        help="folder of SWE-bench Pro V2 task folders; runs SWE-bench Pro instead of --dataset",
    )
    p.add_argument(
        "--pro-image-repo",
        default="s2gate-pro/v2",
        help="SWE-bench Pro task images are named <this>:<task id>; a name without a registry "
        "host is never pulled",
    )
    p.add_argument("--difficulties", default="", help="comma-separated SWE-bench difficulties")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--s1-base", default="http://127.0.0.1:8011/v1")
    p.add_argument("--s1-key", default="local")
    p.add_argument("--s1-model", default="openai/inkling-2-mini")
    p.add_argument("--s1-reasoning-effort", default="low")
    p.add_argument("--s1-steps", type=int, default=50)
    p.add_argument("--s1-wall-time", type=int, default=450)
    p.add_argument("--s2-base", default="", help="cloud model endpoint base URL (or S2GATE_S2_BASE_URL)")
    p.add_argument(
        "--s2-api-key-env",
        default="S2GATE_S2_API_KEY",
        help="environment variable holding the cloud model API key (falls back to ANTHROPIC_API_KEY)",
    )
    p.add_argument("--s2-steps", type=int, default=50)
    p.add_argument("--s2-cost-limit", type=float, default=2.0)
    p.add_argument("--s2-wall-time", type=int, default=600)
    p.add_argument(
        "--decision-provider",
        choices=tuple(PROVIDERS),
        default="azure_foundry",
        help="decision provider for pre-route and post-eval scoring",
    )
    p.add_argument(
        "--decision-base-url",
        default="",
        help="decision endpoint base URL (or set S2GATE_DECISION_BASE_URL)",
    )
    p.add_argument("--decision-model", default="")
    p.add_argument(
        "--decision-api-key-env",
        default="S2GATE_DECISION_API_KEY",
        help="environment variable holding the decision API key",
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--max-usd", type=float, default=25.0)
    p.add_argument("--reuse-baseline", type=Path, default=None)
    p.add_argument(
        "--allow-agent-network",
        action="store_true",
        help="start agent containers with network access (off by default: an agent with "
        "network access can download the upstream fix)",
    )
    p.add_argument(
        "--container-cli",
        default=CONTAINER_CLI,
        help="container tool that runs the task images (podman or docker)",
    )
    p.add_argument(
        "--image-arch",
        choices=("x86_64", "arm64"),
        default="x86_64",
        help="x86_64 pulls the dataset's images; arm64 uses images built by evals/arm_images.py",
    )
    p.add_argument(
        "--only-tasks",
        type=Path,
        default=None,
        help="file of task ids, one per line; tasks of the slice that are not listed are skipped",
    )
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="run again the tasks whose saved result is an error (others stay cached)",
    )
    p.add_argument("--pool", type=Path, nargs="+", default=None)
    p.add_argument("--resummarize", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    CONTAINER_CLI = args.container_cli

    dec_cfg = OrchestratorConfig(
        decision_provider=args.decision_provider,
        decision_base_url=args.decision_base_url or os.environ.get("S2GATE_DECISION_BASE_URL", ""),
        decision_model=args.decision_model,
        decision_api_key_env=args.decision_api_key_env,
    )
    resolved_decision_model = dec_cfg.decision_model

    if args.pool:
        slices = [json.loads(path.read_text(encoding="utf-8")) for path in args.pool]
        pooled_items: list[dict[str, Any]] = []
        for sl in slices:
            pooled_items.extend(sl.get("items") or [])
        summary = summarize_orchestrator(pooled_items)
        first = slices[0]
        report = {
            "completed_utc": datetime.now(UTC).isoformat(),
            "slices": [str(path) for path in args.pool],
            "s1_model": first.get("s1_model", args.s1_model),
            "s2_model": first.get("s2_model", "claude-opus-5-5"),
            "decision_model": first.get("decision_model", resolved_decision_model),
            # Reports written before the setting existed came from runs with network access.
            "agent_network": any(bool(sl.get("agent_network", True)) for sl in slices),
            "summary": summary,
            "items": pooled_items,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.pro_tasks is not None:
        if not args.pro_tasks.is_dir():
            p.error(f"--pro-tasks {args.pro_tasks} is not a folder")
    elif args.dataset is None:
        p.error(
            f"pass --dataset or set {DATASET_ENV} to a parquet file of SWE-bench Verified tasks, "
            "or pass --pro-tasks"
        )

    os.environ["MSWEA_COST_TRACKING"] = "ignore_errors"
    os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "4"

    baseline_by_task: dict[str, dict[str, Any]] = {}
    baseline_network: bool | None = None
    if args.reuse_baseline is not None:
        raw_base = json.loads(args.reuse_baseline.read_text(encoding="utf-8"))
        baseline_by_task = {
            it["task"]: it
            for it in (raw_base.get("items") or [])
            if it.get("task") and not it.get("error")
        }
        # Reports written before the setting existed came from runs with network access.
        baseline_network = bool(raw_base.get("agent_network", True))
        if baseline_network != args.allow_agent_network:
            print(
                f"WARNING: {args.reuse_baseline.name} was recorded with agent network access "
                f"{'on' if baseline_network else 'off'}; this run has it "
                f"{'on' if args.allow_agent_network else 'off'}. The reused cloud results and "
                "the new local results were not produced under the same conditions.",
                flush=True,
            )

    difficulties = tuple(d.strip() for d in args.difficulties.split(",") if d.strip())
    ckpt_dir = args.output.with_suffix(".checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    work_root = args.output.with_suffix(".artifacts")
    work_root.mkdir(parents=True, exist_ok=True)

    if args.pro_tasks is not None:
        task_rows = load_pro_tasks(args.pro_tasks)
    else:
        import pyarrow.parquet as pq

        task_rows = pq.read_table(args.dataset).to_pylist()
    all_rows = filter_by_difficulty(task_rows, difficulties)
    ordered = task_order(all_rows)[args.offset : args.offset + args.limit]
    if args.only_tasks is not None:
        # Applied after the slice, so a slice keeps the same tasks whichever of them are listed.
        listed = {
            line.strip()
            for line in args.only_tasks.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
        ordered = [inst for inst in ordered if inst["instance_id"] in listed]

    items_by_task: dict[str, dict[str, Any]] = {}
    if args.resummarize:
        for inst in ordered:
            ckpt = ckpt_dir / f"{inst['instance_id']}.json"
            if ckpt.exists():
                items_by_task[inst["instance_id"]] = json.loads(ckpt.read_text(encoding="utf-8"))
    else:
        _verify_s1_endpoint(args.s1_base)
        dec_base, dec_key = resolve_decision_endpoint(dec_cfg)
        if not dec_base:
            p.error(
                f"pass --decision-base-url or set S2GATE_DECISION_BASE_URL for {args.decision_provider}"
            )
        if PROVIDERS[args.decision_provider].key_required and not dec_key:
            p.error(
                f"set {args.decision_api_key_env} (or the provider's key variable) for "
                f"{args.decision_provider}"
            )
        decision_client = DecisionClient(
            provider=args.decision_provider,
            base_url=dec_base,
            model=resolved_decision_model,
            api_key=dec_key,
        )
        anth_base = (
            args.s2_base.strip()
            or os.environ.get("S2GATE_S2_BASE_URL", "").strip()
            or os.environ.get("ANTHROPIC_BASE_URL", "").strip()
        )
        anth_key = (
            os.environ.get(args.s2_api_key_env, "")
            or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        if args.reuse_baseline is None and (not anth_base or not anth_key):
            p.error(
                "pass --s2-base / set S2GATE_S2_BASE_URL (or ANTHROPIC_BASE_URL) and set "
                f"{args.s2_api_key_env} (or ANTHROPIC_API_KEY) when not using --reuse-baseline"
            )
        preexisting = list_podman_images()

        spend_lock = threading.Lock()
        spent_usd = 0.0
        pending: list[tuple[int, dict[str, Any]]] = []

        def _add_spend(amount: float) -> None:
            nonlocal spent_usd
            with spend_lock:
                spent_usd = round(spent_usd + amount, 4)

        for idx, inst in enumerate(ordered, start=1):
            task = inst["instance_id"]
            ckpt = ckpt_dir / f"{task}.json"
            if ckpt.exists():
                row = json.loads(ckpt.read_text(encoding="utf-8"))
                if args.retry_errors and row.get("error"):
                    # Run the task again; what its failed try spent still counts to the cap.
                    _add_spend(float(row.get("spent_usd") or 0.0))
                    pending.append((idx, inst))
                    continue
                items_by_task[task] = row
                task_usd = (
                    0.0
                    if task in baseline_by_task
                    else float(
                        row.get("spent_usd")
                        if row.get("error")
                        else (row.get("system2") or {}).get("usd", 0.0)
                    )
                )
                _add_spend(task_usd)
                print(
                    f"[{idx}/{len(ordered)}] {task}: cached (${spent_usd:.2f} total)", flush=True
                )
            else:
                pending.append((idx, inst))

        def _worker(idx: int, inst: dict[str, Any]) -> None:
            task = inst["instance_id"]
            ckpt = ckpt_dir / f"{task}.json"
            with spend_lock:
                if spent_usd >= args.max_usd:
                    print(
                        f"Skipping {task}: ${spent_usd:.2f} >= max-usd ${args.max_usd:.2f}",
                        flush=True,
                    )
                    return
            print(f"[{idx}/{len(ordered)}] Running {task} ({inst.get('difficulty')})...", flush=True)
            task_spend = {"usd": 0.0}

            def _track(amount: float) -> None:
                task_spend["usd"] = round(task_spend["usd"] + amount, 4)
                _add_spend(amount)

            try:
                row = evaluate_task(
                    inst,
                    preexisting_images=preexisting,
                    work_root=work_root,
                    decision_client=decision_client,
                    s1_base=args.s1_base,
                    s1_key=args.s1_key,
                    s1_model=args.s1_model,
                    s1_reasoning_effort=args.s1_reasoning_effort,
                    s1_steps=args.s1_steps,
                    s1_wall_time=args.s1_wall_time,
                    anth_base=anth_base,
                    anth_key=anth_key,
                    s2_steps=args.s2_steps,
                    s2_cost_limit=args.s2_cost_limit,
                    s2_wall_time=args.s2_wall_time,
                    add_spend=_track,
                    baseline_item=baseline_by_task.get(task),
                    allow_agent_network=args.allow_agent_network,
                    image_arch=args.image_arch,
                    pro_image_repo=args.pro_image_repo,
                )
            except Exception as exc:  # noqa: BLE001
                row = {
                    "task": task,
                    "difficulty": inst.get("difficulty", ""),
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                    "spent_usd": task_spend["usd"],
                }
                _write_checkpoint(ckpt, row)
                items_by_task[task] = row
                print(
                    f"[{idx}/{len(ordered)}] {task}: ERROR {row['error']} (task=${task_spend['usd']:.2f})",
                    flush=True,
                )
                return

            _write_checkpoint(ckpt, row)
            items_by_task[task] = row
            s1r = row["system1"].get("resolved")
            s2r = row["system2"].get("resolved")
            p_pre = row["pre_route"]["p_system2"]
            p_post = row["post_eval"]["p_fails"]
            with spend_lock:
                cur_total = spent_usd
            print(
                f"[{idx}/{len(ordered)}] {task}: pre={p_pre:.2f} s1={s1r}({row['system1']['exit_status']}) "
                f"post_fail={p_post:.2f} s2={s2r}(${row['system2']['usd']:.2f}) | total=${cur_total:.2f}",
                flush=True,
            )

        jobs = max(1, args.jobs)
        if jobs == 1:
            for idx, inst in pending:
                _worker(idx, inst)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futs = [pool.submit(_worker, idx, inst) for idx, inst in pending]
                for fut in as_completed(futs):
                    fut.result()

    items = [items_by_task[inst["instance_id"]] for inst in ordered if inst["instance_id"] in items_by_task]
    summary = summarize_orchestrator(items)
    report: dict[str, Any] = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "benchmark": "swe-bench-pro" if args.pro_tasks is not None else "swe-bench-verified",
        "dataset": (args.pro_tasks if args.pro_tasks is not None else args.dataset).name,
        "difficulties": list(difficulties),
        "offset": args.offset,
        "limit": args.limit,
        "s1_model": args.s1_model,
        "s1_reasoning_effort": args.s1_reasoning_effort,
        "s1_steps": args.s1_steps,
        "s1_wall_time": args.s1_wall_time,
        "s2_model": "claude-opus-5-5",
        "s2_steps": args.s2_steps,
        "s2_cost_limit": args.s2_cost_limit,
        "s2_wall_time": args.s2_wall_time,
        "decision_model": resolved_decision_model,
        "agent_network": args.allow_agent_network,
        "image_arch": args.image_arch,
        "tasks_in_slice": len(ordered),
        "jobs": args.jobs,
        "summary": summary,
        "items": items,
    }
    if args.reuse_baseline is not None:
        report["reused_baseline"] = str(args.reuse_baseline)
        report["reused_baseline_agent_network"] = baseline_network
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
