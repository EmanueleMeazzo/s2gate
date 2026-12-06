"""Build SWE-bench task images natively on an ARM machine, and check each one.

The published SWE-bench task images are x86-only. This script takes the official recipe
of each task (the ``Dockerfile`` in a checkout of
https://github.com/SWE-bench/swe-bench-tasks), changes what ties it to x86, builds it
with docker, and then checks the image the way SWE-bench validates a task: with the
reference fix the task's tests must pass, and without any fix they must fail. Only
tasks that pass both checks are written to ``usable-tasks.txt``, which
``benchmark_orchestrator.py --image-arch arm64 --only-tasks`` then reads.

What changes in a recipe: the base image platform, the Miniconda installer, and the
conda package list, which the official recipe locks to x86 builds. Three attempts are
made, each less strict than the one before, and the report says which one built:

  level 0  every conda package at its exact version, x86 build tags dropped
  level 1  python exact, every other package at major.minor, compiler runtime left to conda
  level 2  as level 1, and the system libraries and the Qt stack are left to conda as well

The pip package list is never changed. Creating the environment has a time limit at
each level, because conda can search for a long time when the pinned list has no
solution on ARM.

Every official recipe clones the task's whole upstream repository from GitHub, and
GitHub refuses anonymous clones when many run at once. So each repository is fetched
once into ``<out>/upstream`` and every build clones from that copy, mounted into the
build. The commit checked out is the same one, named by its hash.

usage:
  python evals/arm_images.py --dataset verified.parquet --task-repo swe-bench-tasks \\
      --tasks tasks.txt --out arm-images [--workers 4] [--retry-failed]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_orchestrator as bench  # noqa: E402

X86_PLATFORM = "--platform=linux/amd64"
ARM_PLATFORM = "--platform=linux/arm64"
X86_INSTALLER = "Linux-x86_64.sh"
ARM_INSTALLER = "Linux-aarch64.sh"
LEVELS = (0, 1, 2)
CREATE_ENV = "conda env create -f /root/environment.yml"
# Seconds allowed for creating the conda environment (solve, download, install, pip) per level.
CREATE_ENV_LIMIT = {0: 600, 1: 900, 2: 1500}

# A conda package line of the locked environment: "  - name=version=build".
_CONDA_LINE = re.compile(r"^(?P<lead>\s*- )(?P<name>[A-Za-z0-9_.+-]+)=(?P<version>[^=\s]+)=(?P<build>[^=\s]+)\s*$")
# The compiler runtime follows the platform; at level 1 conda picks its versions.
_PLATFORM_PACKAGES = frozenset(
    {
        "_libgcc_mutex",
        "_openmp_mutex",
        "ld_impl_linux-aarch64",
        "libgcc",
        "libgcc-ng",
        "libstdcxx",
        "libstdcxx-ng",
        "libgomp",
        "libgfortran-ng",
        "libgfortran5",
    }
)
# Not Python packages: C libraries, data files and the Qt stack. At level 2 conda picks them.
_SYSTEM_PREFIXES = ("lib", "xorg-", "gst", "qt", "pyqt")
_SYSTEM_PACKAGES = frozenset(
    {
        "blas", "brotli", "brotli-bin", "bzip2", "c-ares", "ca-certificates", "cyrus-sasl", "dbus",
        "expat", "fontconfig", "freetype", "glib", "glib-tools", "icu", "jpeg", "krb5", "lcms2",
        "lerc", "lz4-c", "matplotlib", "mysql", "ncurses", "openjpeg", "openldap", "openssl",
        "pcre2", "pthread-stubs", "python_abi", "readline", "sip", "sqlite", "tk", "tzdata", "xz",
        "zlib", "zstd",
    }
)  # "matplotlib" is the bundle that pulls in Qt; "matplotlib-base", the library, stays.
_LEFTOVER_X86 = re.compile(r"x86_64|amd64|linux-64")
# The clone step of a recipe: "git clone ... https://github.com/<owner>/<name> /testbed".
_GITHUB_REPO = re.compile(r"https://github\.com/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?(?=\s|$)")
_RUN_SCRIPT = "RUN <<"
UPSTREAM_CONTEXT = "upstream"  # name of the extra build context that holds the local copy
UPSTREAM_URL = "file:///upstream/repo.git"
UPSTREAM_MOUNT = f"RUN --mount=type=bind,from={UPSTREAM_CONTEXT},target=/upstream <<"
LEVEL_LABEL = "s2gate.arm-level"
# Seconds to wait before each further try at fetching a repository from GitHub.
FETCH_WAITS = (60, 180, 420, 900)


class RecipeError(ValueError):
    """The recipe does not look like the official ones this script knows how to change."""


def _loosened(version: str) -> str:
    """``1.2.13`` -> ``1.2.*``; a version without two numeric parts is left to conda."""
    parts = version.split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}.{parts[1]}.*"
    return ""


def _conda_package(name: str, version: str, level: int) -> str | None:
    """The ARM entry for one conda package, or None when the package is left to conda."""
    if level == 0 or name == "python":
        return f"{name}={version}"
    if name in _PLATFORM_PACKAGES:
        return None
    if level == 2 and (name in _SYSTEM_PACKAGES or name.startswith(_SYSTEM_PREFIXES)):
        return None
    loose = _loosened(version)
    return f"{name}={loose}" if loose else name


def upstream_repos(dockerfile: str) -> list[str]:
    """The GitHub repositories (``owner/name``) a recipe clones, in order, without repeats."""
    found: list[str] = []
    for line in dockerfile.splitlines():
        if line.startswith("git clone"):
            for match in _GITHUB_REPO.finditer(line):
                if match["repo"] not in found:
                    found.append(match["repo"])
    return found


def _clone_from_local_copy(recipe: str) -> str:
    """Point the clone step at the local copy mounted into the build at /upstream."""
    lines = recipe.splitlines()
    script_start: int | None = None
    changed = 0
    for index, line in enumerate(lines):
        if line.startswith("RUN "):
            script_start = index if line.startswith((_RUN_SCRIPT, UPSTREAM_MOUNT)) else None
        elif line.startswith("git clone") and _GITHUB_REPO.search(line):
            if script_start is None:
                raise RecipeError("a clone step outside a RUN script")
            lines[index] = _GITHUB_REPO.sub(UPSTREAM_URL, line)
            if lines[script_start].startswith(_RUN_SCRIPT):
                lines[script_start] = UPSTREAM_MOUNT + lines[script_start][len(_RUN_SCRIPT):]
            changed += 1
    if not changed:
        raise RecipeError("no clone step found")
    return "\n".join(lines) + "\n"


def arm_recipe(dockerfile: str, level: int = 0, *, local_upstream: bool = False) -> str:
    """Return the ARM version of an official task ``Dockerfile`` (levels: see the module text).

    With ``local_upstream`` the clone step reads the repository from the build context named
    ``upstream`` instead of GitHub.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level}")
    if dockerfile.count(X86_PLATFORM) != 1 or dockerfile.count(X86_INSTALLER) != 1:
        raise RecipeError("expected one x86 base image and one x86 Miniconda installer")

    lines: list[str] = []
    for line in dockerfile.splitlines():
        found = _CONDA_LINE.match(line)
        if not found:
            lines.append(line)
            continue
        name = found["name"].replace("linux-64", "linux-aarch64")
        entry = _conda_package(name, found["version"], level)
        if entry is not None:
            lines.append(f"{found['lead']}{entry}")

    recipe = "\n".join(lines) + "\n"
    recipe = recipe.replace(X86_PLATFORM, ARM_PLATFORM).replace(X86_INSTALLER, ARM_INSTALLER)
    if recipe.count(CREATE_ENV) == 1:
        # -k: if conda ignores the first signal while it is searching, it is killed 30 s later.
        recipe = recipe.replace(CREATE_ENV, f"timeout -k 30 {CREATE_ENV_LIMIT[level]} {CREATE_ENV}")
    leftover = _LEFTOVER_X86.search(recipe)
    if leftover:
        raise RecipeError(f"x86-specific text left in the recipe: {leftover.group(0)!r}")
    if local_upstream:
        if len(upstream_repos(dockerfile)) != 1:
            raise RecipeError("expected the recipe to clone exactly one GitHub repository")
        recipe = _clone_from_local_copy(recipe)
    return recipe


def fetch_upstream(repo: str, cache: Path, *, timeout: int = 3600) -> Path | None:
    """Fetch ``owner/name`` from GitHub once. Returns the folder to mount, or None on failure."""
    folder = cache / repo.replace("/", "__")
    ready = folder / "READY"
    if ready.exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "repo.git.partial"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    for attempt, wait in enumerate((0, *FETCH_WAITS), start=1):
        if wait:
            print(f"  {repo}: waiting {wait}s before try {attempt}", flush=True)
            time.sleep(wait)
        shutil.rmtree(partial, ignore_errors=True)
        try:
            done = subprocess.run(
                ["git", "clone", "--bare", "--quiet", f"https://github.com/{repo}", str(partial)],
                capture_output=True, text=True, timeout=timeout, check=False, env=env,
            )
        except subprocess.TimeoutExpired:
            print(f"  {repo}: fetch timed out after {timeout}s", flush=True)
            continue
        if done.returncode == 0:
            shutil.rmtree(folder / "repo.git", ignore_errors=True)
            partial.rename(folder / "repo.git")
            ready.write_text(f"{repo}\n", encoding="utf-8")
            return folder
        print(f"  {repo}: fetch failed: {done.stderr.strip()[-200:]}", flush=True)
    return None


def _built_level(image: str) -> int | None:
    """The level an existing image was built at, when this script recorded it."""
    found = bench._sh(
        bench.CONTAINER_CLI, "image", "inspect", "--format",
        f'{{{{index .Config.Labels "{LEVEL_LABEL}"}}}}', image, timeout=60,
    )
    text = (found.stdout or "").strip()
    return int(text) if text.isdigit() else None


def _run_logged(cmd: list[str], log_path: Path, timeout: int) -> int:
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            return subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False
            ).returncode
        except subprocess.TimeoutExpired:
            log.write(f"\nTIMEOUT after {timeout}s\n")
            return 124


def build_image(
    task: str, dockerfile: str, out: Path, *, upstream: Path | None = None, timeout: int = 7200
) -> dict[str, Any]:
    """Build the task image, trying each level in turn. Returns what happened.

    ``upstream`` is the folder holding the local copy of the task's repository (``repo.git``).
    """
    image = bench.task_image("", task, "arm64")
    if image in bench.list_podman_images():
        return {"built": True, "level": _built_level(image), "reused": True, "image": image}
    result: dict[str, Any] = {"built": False, "image": image}
    source = ["--build-context", f"{UPSTREAM_CONTEXT}={upstream}"] if upstream is not None else []
    for level in LEVELS:
        try:
            recipe = arm_recipe(dockerfile, level, local_upstream=upstream is not None)
        except RecipeError as exc:
            return {**result, "error": f"recipe: {exc}"}
        context = out / "recipes" / task / f"level{level}"
        context.mkdir(parents=True, exist_ok=True)
        (context / "Dockerfile").write_text(recipe, encoding="utf-8", newline="\n")
        log_path = out / "logs" / f"{task}-build-level{level}.log"
        started = time.perf_counter()
        code = _run_logged(
            [
                bench.CONTAINER_CLI, "build", "--platform", "linux/arm64", "--progress", "plain",
                "--label", f"{LEVEL_LABEL}={level}", *source,
                "-t", image, "-f", str(context / "Dockerfile"), str(context),
            ],
            log_path,
            timeout,
        )
        seconds = round(time.perf_counter() - started, 1)
        result[f"level{level}_seconds"] = seconds
        if code == 0:
            return {**result, "built": True, "level": level}
        result[f"level{level}_exit"] = code
    return {**result, "error": "build failed at every level; see the build logs"}


def validate_image(instance: dict[str, Any], image: str, out: Path) -> dict[str, Any]:
    """Run the task's tests with the reference fix and with no fix."""
    from swebench.harness.utils import make_test_spec

    spec = make_test_spec(instance)
    work = out / "checks" / instance["instance_id"]
    work.mkdir(parents=True, exist_ok=True)
    tag = bench._short_tag(instance["instance_id"])
    with_fix = bench.grade_patch(spec, image, instance["patch"], work, tag=f"{tag}-gold")
    without_fix = bench.grade_patch(spec, image, "", work, tag=f"{tag}-nofix", require_patch=False)
    return {
        "with_reference_fix": with_fix,
        "without_fix": without_fix,
        "usable": with_fix.get("resolved") is True and without_fix.get("resolved") is False,
    }


def prepare_task(
    instance: dict[str, Any],
    task_repo: Path,
    out: Path,
    *,
    upstreams: dict[str, Path | None] | None = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Build and check one task. ``upstreams`` maps ``owner/name`` to its local copy."""
    task = instance["instance_id"]
    status_path = out / "status" / f"{task}.json"
    if status_path.exists():
        earlier = json.loads(status_path.read_text(encoding="utf-8"))
        if earlier.get("built") or not retry_failed:
            return earlier
    row: dict[str, Any] = {"task": task, "usable": False}
    recipe_path = task_repo / "tasks" / task / "Dockerfile"
    if not recipe_path.is_file():
        row["error"] = f"no recipe at {recipe_path}"
    else:
        dockerfile = recipe_path.read_text(encoding="utf-8")
        upstream: Path | None = None
        if upstreams is not None:
            repos = upstream_repos(dockerfile)
            upstream = upstreams.get(repos[0]) if len(repos) == 1 else None
            if upstream is None:
                # Not written to the status folder, so the next run tries this task again.
                return {**row, "error": f"no local copy of the upstream repository {repos}"}
        row |= build_image(task, dockerfile, out, upstream=upstream)
        if row.get("built"):
            started = time.perf_counter()
            row |= validate_image(instance, row["image"], out)
            row["check_seconds"] = round(time.perf_counter() - started, 1)
    status_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True, help="parquet file of SWE-bench Verified tasks")
    p.add_argument("--task-repo", type=Path, required=True, help="checkout of SWE-bench/swe-bench-tasks")
    p.add_argument("--tasks", type=Path, required=True, help="file of task ids, one per line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--container-cli", default="docker")
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="try again the tasks whose image did not build in an earlier run",
    )
    args = p.parse_args()
    bench.CONTAINER_CLI = args.container_cli

    import pyarrow.parquet as pq

    wanted = [
        line.strip()
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    by_id = {row["instance_id"]: row for row in pq.read_table(args.dataset).to_pylist()}
    missing = [task for task in wanted if task not in by_id]
    if missing:
        p.error(f"not in the dataset: {', '.join(missing)}")
    for folder in ("recipes", "logs", "checks", "status", "upstream"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)

    # One fetch per upstream repository, one after the other, before any image is built.
    upstreams: dict[str, Path | None] = {}
    for task in wanted:
        recipe_path = args.task_repo / "tasks" / task / "Dockerfile"
        if recipe_path.is_file():
            for repo in upstream_repos(recipe_path.read_text(encoding="utf-8")):
                if repo not in upstreams:
                    print(f"upstream {repo}: fetching once", flush=True)
                    upstreams[repo] = fetch_upstream(repo, (args.out / "upstream").resolve())
                    print(f"upstream {repo}: {'ready' if upstreams[repo] else 'FAILED'}", flush=True)

    rows: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                prepare_task, by_id[task], args.task_repo, args.out,
                upstreams=upstreams, retry_failed=args.retry_failed,
            ): task
            for task in wanted
        }
        for done, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001 - one task must not stop the others
                row = {"task": task, "usable": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            rows[task] = row
            print(
                f"[{done}/{len(wanted)}] {task}: built={row.get('built')} level={row.get('level')} "
                f"usable={row.get('usable')} {row.get('error', '')}",
                flush=True,
            )

    usable = [task for task in wanted if rows[task].get("usable")]
    (args.out / "usable-tasks.txt").write_text("".join(f"{task}\n" for task in usable), encoding="utf-8")
    report = {
        "tasks": len(wanted),
        "built": sum(bool(rows[t].get("built")) for t in wanted),
        "usable": len(usable),
        "built_at_level": {
            str(level): sum(rows[t].get("level") == level for t in wanted) for level in LEVELS
        },
        "not_usable": {t: rows[t] for t in wanted if not rows[t].get("usable")},
        "items": [rows[t] for t in wanted],
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"usable {len(usable)} of {len(wanted)} (built {report['built']})", flush=True)


if __name__ == "__main__":
    main()
