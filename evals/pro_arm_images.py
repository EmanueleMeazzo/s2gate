"""Build SWE-bench Pro V2 task images natively on an ARM machine, and check each one.

The public SWE-bench Pro V2 images (``ghcr.io/scaleapi/swe-bench_pro-v2:<task id>``) are
x86-only, and the recipes that built them are not published. The recipes of V1 are, and for
many tasks the V2 image is the V1 image plus a fixed set of steps. For those tasks this
script

  1. takes the task's two V1 recipes (base and instance ``Dockerfile``) from a checkout of
     https://github.com/scaleapi/SWE-bench_Pro-os,
  2. changes what ties them to x86, with the text rules of ``swebench_pro/build.py`` in
     https://github.com/bdqnghi/swe_benchmark_arm,
  3. adds the steps V2 puts on top (working folder, clean-up of the git history, empty
     entrypoint), read from the history of the public image; V2's change of the apt mirror
     is left out, because nothing is installed after the build,
  4. builds the three images with docker, and
  5. checks the result the way a task is validated: with the reference patch the task's
     own verifier must give reward 1, and on the unchanged code reward 0, both in a
     container without network.

Only tasks that pass both checks are written to ``usable-tasks.txt``, which
``benchmark_orchestrator.py --pro-tasks <checkout>/v2/tasks --only-tasks`` then reads.

A task is tried when all of this holds, and ``report.json`` says why the others were not:

  - Scale publishes both V1 recipes for it;
  - its public V2 image has no steps beyond V1's and the ones of step 3, so nothing in it
    is unaccounted for;
  - its reference patch changes no package or lock file and its test script calls no
    installer or downloader, so the tests should not need the network.

Step 2 runs third-party code: ``build.py`` is imported and two of its functions
(``patch_base``, ``patch_instance``) rewrite the recipes. Nothing else of it runs here; it
may ``docker pull`` a base image tag to see whether the tag exists for ARM. Read it before
you run this. The script refuses a ``build.py`` other than the one of commit b2834f1, which
this was written against, unless you pass ``--any-recipes``.

Builds need the network (base images, apt, PyPI, one clone of the upstream repository per
base image). The checks, and later the agents and the grading, do not.

usage:
  python evals/pro_arm_images.py --pro-repo SWE-bench_Pro-os \\
      --arm-recipes swe_benchmark_arm/swebench_pro --out pro-images \\
      [--tasks ids.txt] [--repos ansible__ansible,qutebrowser__qutebrowser] \\
      [--workers 3] [--retry-failed]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_orchestrator as bench  # noqa: E402
from arm_images import _run_logged  # noqa: E402

PUBLIC_IMAGES = "scaleapi/swe-bench_pro-v2"
# swebench_pro/build.py of bdqnghi/swe_benchmark_arm at commit b2834f1.
REWRITER_SHA256 = "32a84ed35695868806c44863229c7284154451386ec219b8d1d62c194a09bd8e"
REWRITER_FILES = ("build.py", "instances.json", "tag_dates.json", "fingerprints/official.json")
PYTHON_REPOS = ("ansible__ansible", "internetarchive__openlibrary", "qutebrowser__qutebrowser")

PACKAGE_FILE = re.compile(
    r"(^|/)(requirements[^/]*\.txt|setup\.py|setup\.cfg|pyproject\.toml|Pipfile(\.lock)?|poetry\.lock|"
    r"package\.json|package-lock\.json|yarn\.lock|pnpm-lock\.yaml|go\.mod|go\.sum|tox\.ini|"
    r"constraints[^/]*\.txt)$|(^|/)requirements/"
)
INSTALLER = re.compile(
    r"\b(pip3?|uv)\s+(install|download)\b|\bnpm\s+(install|ci|i)\b|\byarn\s+(install|add)\b|"
    r"\bgo\s+(mod\s+download|get|install)\b|\bapt(-get)?\s+install\b|\bcurl\b|\bwget\b|"
    r"\bgit\s+(clone|fetch|pull)\b"
)
# What V2 adds to a V1 image when it adds nothing of its own.
USUAL_V2_STEPS = (
    "us-west-2.ec2.archive.ubuntu.com", "WORKDIR /app", "WORKDIR /testbed", "sanitized-history",
    "ENTRYPOINT []", 'CMD ["tail"',
)
NETWORK_TROUBLE = re.compile(
    r"could not read Username|toomanyrequests|Could not resolve host|TLS handshake timeout|"
    r"Connection reset|Connection timed out|Temporary failure|early EOF|RPC failed"
)
MANIFEST_TYPES = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)


class RecipeError(ValueError):
    """A recipe or an image history does not look the way this script expects."""


def patched_files(patch: str) -> list[str]:
    """The paths a unified diff changes."""
    return sorted(set(re.findall(r"^(?:---|\+\+\+) [ab]/(\S+)", patch, flags=re.M)))


def _steps(config: dict[str, Any]) -> list[str]:
    return [str(step.get("created_by") or "") for step in config.get("history") or []]


def extra_v2_steps(config: dict[str, Any]) -> list[str]:
    """Steps of a public V2 image that are neither V1's nor V2's usual ones."""
    steps = _steps(config)
    last_v1 = max(
        (i for i, text in enumerate(steps) if "mount / from exec" in text or text.startswith("pulled from")),
        default=-1,
    )
    return [text for text in steps[last_v1 + 1 :] if not any(mark in text for mark in USUAL_V2_STEPS)]


def v2_steps(config: dict[str, Any]) -> tuple[str, str]:
    """The working folder and the history clean-up command V2 adds, from the public image."""
    steps = _steps(config)
    clean = [text for text in steps if "sanitized-history" in text]
    workdirs = [text for text in steps if text.startswith("WORKDIR ")]
    if len(clean) != 1 or not workdirs:
        raise RecipeError("unexpected V2 history")
    command = clean[0].rstrip()
    if not command.startswith("RUN /bin/sh -c ") or not command.endswith("# buildkit"):
        raise RecipeError("unexpected form of the clean-up step")
    command = command[len("RUN /bin/sh -c ") : -len("# buildkit")].rstrip()
    if "\n" in command or re.search(r"https?://|curl|wget|pip |npm ", command):
        raise RecipeError("the clean-up step downloads or installs something")
    workdir = workdirs[-1]
    if not re.fullmatch(r"WORKDIR /[\w./-]*", workdir):
        raise RecipeError("unexpected working folder step")
    return workdir, command


def why_not(task_dir: Path, pro_repo: Path, config: dict[str, Any] | None) -> list[str]:
    """Reasons this script does not try a task; an empty list means it is tried."""
    task = task_dir.name
    reasons = []
    patch_file = task_dir / "solution" / "gold_patch.diff"
    run_script = task_dir / "tests" / "run_script.sh"
    test_script = task_dir / "tests" / "test.sh"
    if not (patch_file.is_file() and run_script.is_file() and test_script.is_file()):
        reasons.append("task files missing")
    else:
        if b"\r\n" in test_script.read_bytes():
            reasons.append("task files have Windows line endings; check out with core.autocrlf=false")
        risky = [f for f in patched_files(patch_file.read_text(encoding="utf-8")) if PACKAGE_FILE.search(f)]
        if risky:
            reasons.append(f"reference patch changes {', '.join(risky)}")
        calls = sorted({m.group(0) for m in INSTALLER.finditer(run_script.read_text(encoding="utf-8"))})
        if calls:
            reasons.append(f"test script calls {', '.join(calls)}")
    for kind in ("base_dockerfile", "instance_dockerfile"):
        if not (pro_repo / "dockerfiles" / kind / task / "Dockerfile").is_file():
            reasons.append("no V1 recipe published")
            break
    if config is None:
        reasons.append("public image not readable")
    else:
        extra = extra_v2_steps(config)
        if extra:
            reasons.append(f"public image has {len(extra)} step(s) without a published recipe")
    return reasons


def _get(url: str, token: str = "", accept: str = "") -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "curl"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    if accept:
        request.add_header("Accept", accept)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def registry_token() -> str:
    """An anonymous read token for the public images."""
    return str(json.loads(_get(f"https://ghcr.io/token?scope=repository:{PUBLIC_IMAGES}:pull"))["token"])


def image_config(cache: Path, task: str, token: str) -> dict[str, Any]:
    """The config of the public x86 image of one task (its build history), kept in `cache`."""
    target = cache / f"{task}.config.json"
    if not target.exists():
        registry = f"https://ghcr.io/v2/{PUBLIC_IMAGES}"
        manifest = json.loads(_get(f"{registry}/manifests/{task}", token, MANIFEST_TYPES))
        if "manifests" in manifest:
            digest = next(
                m["digest"]
                for m in manifest["manifests"]
                if (m.get("platform") or {}).get("architecture") == "amd64"
            )
            manifest = json.loads(_get(f"{registry}/manifests/{digest}", token, MANIFEST_TYPES))
        target.write_bytes(_get(f"{registry}/blobs/{manifest['config']['digest']}", token))
    return json.loads(target.read_text(encoding="utf-8"))


def read_image_config(cache: Path, task: str, state: dict[str, str]) -> dict[str, Any] | None:
    """`image_config` with a fresh token when the old one ran out; None when it cannot be read."""
    for attempt in range(4):
        try:
            if not state.get("token"):
                state["token"] = registry_token()
            return image_config(cache, task, state["token"])
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                state["token"] = ""
            elif exc.code == 404:
                return None
            else:
                time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, StopIteration, KeyError, ValueError):
            time.sleep(5 * (attempt + 1))
    return None


def load_rewriter(recipes: Path, pro_repo: Path, stage: Path, *, any_recipes: bool = False) -> ModuleType:
    """Copy the third-party rewriter and the V1 recipes into `stage`, and import the rewriter.

    `build.py` reads its data files and the recipes from its own folder, and writes one
    small cache file there, so it works on a copy.
    """
    source = recipes / "build.py"
    if not source.is_file():
        raise RecipeError(f"no build.py in {recipes}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != REWRITER_SHA256 and not any_recipes:
        raise RecipeError(
            f"{source} is not the build.py this script was written against (commit b2834f1 of "
            "bdqnghi/swe_benchmark_arm). Read it, then pass --any-recipes to use it anyway."
        )
    for name in REWRITER_FILES:
        if not (recipes / name).is_file():
            raise RecipeError(f"{recipes / name} is missing")
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(recipes / name, stage / name)
    if not (stage / "dockerfiles").is_dir():
        shutil.copytree(pro_repo / "dockerfiles", stage / "dockerfiles")
    spec = importlib.util.spec_from_file_location("s2gate_pro_arm_rewriter", stage / "build.py")
    if spec is None or spec.loader is None:
        raise RecipeError(f"cannot import {stage / 'build.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_recipes(
    rewriter: ModuleType,
    configs: dict[str, dict[str, Any]],
    stage: Path,
    out: Path,
    prefix: str,
) -> tuple[dict[str, Path], dict[str, dict[str, str]], dict[str, str]]:
    """Write the ARM recipes of the tasks in `configs`.

    Returns the base images to build (image -> folder), the plan of each task (its base, V1
    and V2 image names), and the tasks left out with the reason. The rewriter decides some
    things per group of tasks that share a base image, so it is given every V1 task; only
    the tasks in `configs` get recipes.
    """
    bases: dict[str, Path] = {}
    plan: dict[str, dict[str, str]] = {}
    skipped: dict[str, str] = {}
    recipes = stage / "dockerfiles"
    for base, rows in rewriter.load_plan(set(), set()).items():
        wanted = [row for row in rows if row["instance_id"] in configs]
        if not wanted:
            continue
        name = rewriter.local_name(base)
        base_image = f"{prefix}/base:{name}"
        try:
            source = (recipes / "base_dockerfile" / wanted[0]["instance_id"] / "Dockerfile").read_text(
                encoding="utf-8"
            )
            folder = out / "recipes" / "base" / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "Dockerfile").write_text(
                rewriter.patch_base(source, name, rows), encoding="utf-8", newline="\n"
            )
        except Exception as exc:  # noqa: BLE001 - one base must not stop the others
            for row in wanted:
                skipped[row["instance_id"]] = f"base recipe: {type(exc).__name__}: {exc}"
            continue
        bases[base_image] = folder
        for row in wanted:
            task = row["instance_id"]
            try:
                source = (recipes / "instance_dockerfile" / task / "Dockerfile").read_text(encoding="utf-8")
                text = rewriter.patch_instance(source, row)
                local = "FROM " + rewriter.local_ref(base)
                if local not in text:
                    raise RecipeError("FROM line not found after rewriting")
                workdir, command = v2_steps(configs[task])
                folder = out / "recipes" / "v1" / task
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "Dockerfile").write_text(
                    text.replace(local, f"FROM {base_image}", 1), encoding="utf-8", newline="\n"
                )
                folder = out / "recipes" / "v2" / task
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "Dockerfile").write_text(
                    f"FROM {prefix}/v1:{task}\n{workdir}\nRUN {command}\n"
                    'ENTRYPOINT []\nCMD ["tail", "-f", "/dev/null"]\n',
                    encoding="utf-8",
                    newline="\n",
                )
            except Exception as exc:  # noqa: BLE001 - one task must not stop the others
                skipped[task] = f"recipe: {type(exc).__name__}: {exc}"
                continue
            plan[task] = {"base": base_image, "v1": f"{prefix}/v1:{task}", "v2": f"{prefix}/v2:{task}"}
    for task in configs:
        if task not in plan and task not in skipped:
            skipped[task] = "not among the rewriter's V1 tasks"
    return bases, plan, skipped


def build_image(
    image: str, folder: Path, log_path: Path, *, timeout: int = 7200, tries: int = 3, pause: float = 180.0
) -> dict[str, Any]:
    """Build one image unless it exists; a failure that looks like network trouble is tried again."""
    if image in bench.list_podman_images():
        return {"built": True, "reused": True}
    code = 1
    started = time.perf_counter()
    for attempt in range(1, tries + 1):
        code = _run_logged(
            [bench.CONTAINER_CLI, "build", "--progress", "plain", "-t", image, str(folder)], log_path, timeout
        )
        if code == 0:
            return {"built": True, "seconds": round(time.perf_counter() - started, 1)}
        log = log_path.read_text(encoding="utf-8", errors="replace")
        if attempt == tries or not NETWORK_TROUBLE.search(log):
            break
        time.sleep(pause)
    return {"built": False, "exit": code, "error": f"build failed; see {log_path.name}"}


def check_image(task_dir: Path, image: str, out: Path) -> dict[str, Any]:
    """Run the task's verifier with the reference patch and on the unchanged code."""
    work = out / "checks" / task_dir.name
    work.mkdir(parents=True, exist_ok=True)
    tag = bench._short_tag(task_dir.name)
    gold = (task_dir / "solution" / "gold_patch.diff").read_text(encoding="utf-8")
    with_fix = bench.grade_pro_patch(task_dir, image, gold, work, f"{tag}-gold")
    without_fix = bench.grade_pro_patch(task_dir, image, "", work, f"{tag}-nofix", require_patch=False)
    return {
        "with_reference_fix": with_fix,
        "without_fix": without_fix,
        "usable": with_fix.get("resolved") is True and without_fix.get("resolved") is False,
    }


def prepare_task(task_dir: Path, images: dict[str, str], out: Path) -> dict[str, Any]:
    """Build the V1 and V2 image of one task on its base image, then check the V2 image."""
    task = task_dir.name
    row: dict[str, Any] = {"task": task, "tried": True, "built": False, "usable": False, "image": images["v2"]}
    if images["base"] not in bench.list_podman_images():
        return {**row, "error": "its base image did not build"}
    for kind in ("v1", "v2"):
        built = build_image(images[kind], out / "recipes" / kind / task, out / "logs" / f"{kind}-{task}.log")
        row[f"{kind}_seconds"] = built.get("seconds", 0.0)
        if not built["built"]:
            return {**row, "error": f"{kind}: {built['error']}"}
    row["built"] = True
    started = time.perf_counter()
    row |= check_image(task_dir, images["v2"], out)
    row["check_seconds"] = round(time.perf_counter() - started, 1)
    return row


def earlier_result(out: Path, task: str, *, retry_failed: bool = False) -> dict[str, Any] | None:
    """What an earlier run recorded for a task, or None when the task is to be worked on now.

    A task that was not tried stays that way, and so does one whose image was built. A task
    whose image did not build is tried again only with `retry_failed`.
    """
    status_path = out / "status" / f"{task}.json"
    if not status_path.exists():
        return None
    earlier: dict[str, Any] = json.loads(status_path.read_text(encoding="utf-8"))
    if earlier.get("built") or not earlier.get("tried") or not retry_failed:
        return earlier
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pro-repo", type=Path, required=True, help="checkout of scaleapi/SWE-bench_Pro-os")
    p.add_argument(
        "--arm-recipes", type=Path, required=True,
        help="the swebench_pro folder of a checkout of bdqnghi/swe_benchmark_arm",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", type=Path, default=None, help="file of task ids, one per line")
    p.add_argument(
        "--repos", default=",".join(PYTHON_REPOS),
        help="without --tasks: the repositories to take every V2 task of, as in the task ids",
    )
    p.add_argument("--image-prefix", default="s2gate-pro", help="images are <prefix>/{base,v1,v2}:<name>")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--container-cli", default="docker")
    p.add_argument(
        "--retry-failed", action="store_true",
        help="try again the tasks whose image did not build in an earlier run",
    )
    p.add_argument(
        "--any-recipes", action="store_true",
        help="accept a build.py other than the one this script was written against",
    )
    args = p.parse_args()
    bench.CONTAINER_CLI = args.container_cli
    out = args.out.resolve()

    tasks_root = args.pro_repo / "v2" / "tasks"
    if not tasks_root.is_dir():
        p.error(f"{tasks_root} is not a folder")
    if args.tasks is not None:
        wanted = [
            line.strip()
            for line in args.tasks.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        missing = [task for task in wanted if not (tasks_root / task).is_dir()]
        if missing:
            p.error(f"not in {tasks_root}: {', '.join(missing)}")
    else:
        repos = tuple(f"instance_{name.strip()}-" for name in args.repos.split(",") if name.strip())
        wanted = sorted(f.name for f in tasks_root.iterdir() if f.is_dir() and f.name.startswith(repos))
    for sub in ("recipes", "logs", "checks", "status", "image-configs", "rewriter"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows: dict[str, dict[str, Any]] = {}

    def record(row: dict[str, Any], *, keep: bool = True) -> None:
        rows[row["task"]] = row
        if keep:
            (out / "status" / f"{row['task']}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    # Which tasks are tried at all. Reads the history of each public image, once.
    configs: dict[str, dict[str, Any]] = {}
    token_state: dict[str, str] = {}
    for task in wanted:
        earlier = earlier_result(out, task, retry_failed=args.retry_failed)
        if earlier is not None:
            rows[task] = earlier
            continue
        config = read_image_config(out / "image-configs", task, token_state)
        reasons = why_not(tasks_root / task, args.pro_repo, config)
        if config is None:
            # Not written to the status folder, so the next run looks at this task again.
            record({"task": task, "tried": False, "built": False, "usable": False, "reasons": reasons}, keep=False)
        elif reasons:
            record({"task": task, "tried": False, "built": False, "usable": False, "reasons": reasons})
        else:
            configs[task] = config
    print(f"{len(wanted)} tasks: {len(configs)} to build, {len(rows)} settled already or not tried", flush=True)

    if configs:
        try:
            rewriter = load_rewriter(args.arm_recipes, args.pro_repo, out / "rewriter", any_recipes=args.any_recipes)
        except RecipeError as exc:
            p.error(str(exc))
        bases, plan, skipped = write_recipes(rewriter, configs, out / "rewriter", out, args.image_prefix)
        for task, reason in skipped.items():
            record({"task": task, "tried": True, "built": False, "usable": False, "error": reason})

        # Base images one after the other: they share layers, and each clones its repository.
        for done, (image, folder) in enumerate(bases.items(), start=1):
            name = image.rsplit(":", 1)[-1]
            built = build_image(image, folder, out / "logs" / f"base-{name}.log")
            print(f"base [{done}/{len(bases)}] {name}: built={built['built']} {built.get('error', '')}", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(prepare_task, tasks_root / task, plan[task], out): task for task in plan}
            for done, future in enumerate(as_completed(futures), start=1):
                task = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001 - one task must not stop the others
                    row = {
                        "task": task, "tried": True, "built": False, "usable": False,
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    }
                record(row)
                print(
                    f"[{done}/{len(plan)}] {task}: built={row.get('built')} usable={row.get('usable')} "
                    f"{row.get('error', '')}",
                    flush=True,
                )

    usable = [task for task in wanted if rows[task].get("usable")]
    (out / "usable-tasks.txt").write_text("".join(f"{task}\n" for task in usable), encoding="utf-8")
    report = {
        "tasks": len(wanted),
        "tried": sum(bool(rows[t].get("tried")) for t in wanted),
        "built": sum(bool(rows[t].get("built")) for t in wanted),
        "usable": len(usable),
        "not_tried": {t: rows[t].get("reasons", []) for t in wanted if not rows[t].get("tried")},
        "not_usable": {t: rows[t] for t in wanted if rows[t].get("tried") and not rows[t].get("usable")},
        "items": [rows[t] for t in wanted],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"usable {len(usable)} of {len(wanted)} (tried {report['tried']}, built {report['built']})", flush=True
    )


if __name__ == "__main__":
    main()
