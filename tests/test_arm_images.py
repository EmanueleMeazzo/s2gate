"""Offline unit tests for `evals.arm_images` (the recipe changes) and the image naming."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

RECIPE = """
FROM --platform=linux/amd64 ubuntu:jammy

RUN wget 'https://repo.anaconda.com/miniconda/Miniconda3-py311_23.11.0-2-Linux-x86_64.sh' -O miniconda.sh \\
    && bash miniconda.sh -b -p /opt/miniconda3

RUN <<EOF_outer
cat <<'EOF_inner' > /root/environment.yml
name: testbed
channels:
  - defaults
  - conda-forge
dependencies:
  - _libgcc_mutex=0.1=main
  - ld_impl_linux-64=2.40=h12ee557_0
  - libgcc-ng=11.2.0=h1234567_1
  - python=3.6.13=h12debd9_1
  - matplotlib=3.9.2=py39h06a4308_1
  - matplotlib-base=3.9.2=py39hbfdbfaf_1
  - qt-main=5.15.2=h53bd1ea_10
  - tzdata=2024b=h04d1e81_0
  - zlib=1.2.13=h5eee18b_1
  - pip:
      - aiohttp==3.8.6
      - attrs==22.2.0
prefix: /opt/miniconda3/envs/testbed
EOF_inner
conda env create -f /root/environment.yml
EOF_outer
"""


@pytest.fixture
def arm(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evals"))
    import arm_images

    return arm_images


def test_level_0_keeps_versions_and_drops_only_the_x86_build_tags(arm) -> None:
    recipe = arm.arm_recipe(RECIPE, level=0)

    assert "FROM --platform=linux/arm64 ubuntu:jammy" in recipe
    assert "Miniconda3-py311_23.11.0-2-Linux-aarch64.sh" in recipe
    assert "  - python=3.6.13\n" in recipe
    assert "  - zlib=1.2.13\n" in recipe
    assert "  - libgcc-ng=11.2.0\n" in recipe
    assert "  - ld_impl_linux-aarch64=2.40\n" in recipe
    # The pip list and everything outside the conda list is untouched.
    assert "      - aiohttp==3.8.6\n" in recipe
    assert "  - defaults\n" in recipe
    assert "timeout -k 30 600 conda env create -f /root/environment.yml" in recipe
    assert "h12debd9_1" not in recipe


def test_level_1_loosens_versions_and_leaves_the_compiler_runtime_to_conda(arm) -> None:
    recipe = arm.arm_recipe(RECIPE, level=1)

    assert "  - python=3.6.13\n" in recipe
    assert "  - zlib=1.2.*\n" in recipe
    assert "  - tzdata\n" in recipe
    for dropped in ("_libgcc_mutex", "libgcc-ng", "ld_impl_linux"):
        assert dropped not in recipe
    assert "      - attrs==22.2.0\n" in recipe


def test_level_2_also_leaves_system_libraries_and_qt_to_conda(arm) -> None:
    recipe = arm.arm_recipe(RECIPE, level=2)

    assert "  - python=3.6.13\n" in recipe
    assert "  - matplotlib-base=3.9.*\n" in recipe
    for dropped in ("zlib", "tzdata", "qt-main", "  - matplotlib=", "libgcc-ng"):
        assert dropped not in recipe
    assert "      - aiohttp==3.8.6\n" in recipe
    assert "timeout -k 30 1500 conda env create" in recipe


def test_a_recipe_with_unknown_x86_parts_is_refused(arm) -> None:
    with pytest.raises(arm.RecipeError):
        arm.arm_recipe(RECIPE.replace("ubuntu:jammy", "ubuntu:jammy\nRUN curl https://example.com/tool-x86_64.tgz"))
    with pytest.raises(arm.RecipeError):
        arm.arm_recipe("FROM ubuntu:jammy\n")


def test_task_image_names(arm) -> None:
    bench = arm.bench
    assert bench.task_image("swebench/sweb.eval.x86_64.a_1776_b-1:latest", "a__b-1") == (
        "docker.io/swebench/sweb.eval.x86_64.a_1776_b-1:latest"
    )
    assert bench.task_image("ignored", "Django__django-13112", "arm64") == (
        "sweb.eval.arm64.django__django-13112:latest"
    )


def test_a_missing_arm_image_is_not_pulled(arm, monkeypatch) -> None:
    bench = arm.bench
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(bench, "list_podman_images", lambda: set())
    monkeypatch.setattr(bench, "_sh", lambda *cmd, **_kw: calls.append(cmd))

    with pytest.raises(RuntimeError, match="arm_images.py"):
        bench.ensure_image("sweb.eval.arm64.django__django-13112:latest")
    assert calls == []


CLONE_STEP = """
RUN <<EOF_clone
#!/bin/bash
set -euxo pipefail
git clone -o origin --single-branch https://github.com/django/django /testbed
cd /testbed
git reset --hard fe886eee36be8022f34cfe59aa61ff1c21fe01d9
EOF_clone
"""


def test_clone_step_reads_the_local_copy_when_asked(arm) -> None:
    recipe = RECIPE + CLONE_STEP

    assert arm.upstream_repos(recipe) == ["django/django"]
    assert "https://github.com/django/django /testbed" in arm.arm_recipe(recipe, level=0)

    local = arm.arm_recipe(recipe, level=0, local_upstream=True)

    assert "RUN --mount=type=bind,from=upstream,target=/upstream <<EOF_clone\n" in local
    assert "git clone -o origin --single-branch file:///upstream/repo.git /testbed\n" in local
    assert "github.com" not in local.split("EOF_outer")[-1]
    assert "git reset --hard fe886eee36be8022f34cfe59aa61ff1c21fe01d9\n" in local
    # The script that creates the conda environment is left as it was.
    assert "RUN <<EOF_outer\n" in local


def test_a_clone_with_a_fallback_is_changed_in_both_places(arm) -> None:
    line = (
        "git clone -o origin --branch 1.7 --single-branch https://github.com/sympy/sympy /testbed"
        " || git clone -o origin https://github.com/sympy/sympy /testbed"
    )
    recipe = RECIPE + CLONE_STEP.replace(
        "git clone -o origin --single-branch https://github.com/django/django /testbed", line
    )

    local = arm.arm_recipe(recipe, level=1, local_upstream=True)

    assert local.count("file:///upstream/repo.git /testbed") == 2
    assert "github.com/sympy" not in local


def test_a_recipe_without_one_clone_cannot_use_a_local_copy(arm) -> None:
    with pytest.raises(arm.RecipeError):
        arm.arm_recipe(RECIPE, level=0, local_upstream=True)


def test_an_upstream_repository_is_fetched_once(arm, monkeypatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **_kw):
        calls.append(cmd)
        Path(cmd[-1]).mkdir(parents=True)
        return arm.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(arm.subprocess, "run", fake_run)

    first = arm.fetch_upstream("django/django", tmp_path)
    second = arm.fetch_upstream("django/django", tmp_path)

    assert first == second == tmp_path / "django__django"
    assert (first / "repo.git").is_dir()
    assert len(calls) == 1
    assert calls[0][:3] == ["git", "clone", "--bare"]
    assert "https://github.com/django/django" in calls[0]


def test_a_repository_that_cannot_be_fetched_is_reported(arm, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(arm, "FETCH_WAITS", ())
    monkeypatch.setattr(
        arm.subprocess, "run", lambda cmd, **_kw: arm.subprocess.CompletedProcess(cmd, 128, "", "refused")
    )

    assert arm.fetch_upstream("django/django", tmp_path) is None
    assert not (tmp_path / "django__django" / "READY").exists()


def test_only_failed_builds_are_tried_again(arm, monkeypatch, tmp_path: Path) -> None:
    task_repo = tmp_path / "task-repo"
    out = tmp_path / "out"
    for task in ("a__a-1", "a__a-2"):
        (task_repo / "tasks" / task).mkdir(parents=True)
        (task_repo / "tasks" / task / "Dockerfile").write_text(RECIPE + CLONE_STEP, encoding="utf-8")
    (out / "status").mkdir(parents=True)
    (out / "status" / "a__a-1.json").write_text('{"task": "a__a-1", "built": false, "usable": false}', "utf-8")
    (out / "status" / "a__a-2.json").write_text('{"task": "a__a-2", "built": true, "usable": true}', "utf-8")
    built: list[str] = []

    def fake_build(task, _dockerfile, _out, *, upstream=None, **_kw):
        built.append(task)
        assert upstream == tmp_path / "copy"
        return {"built": True, "level": 0, "image": f"sweb.eval.arm64.{task}:latest"}

    monkeypatch.setattr(arm, "build_image", fake_build)
    monkeypatch.setattr(arm, "validate_image", lambda *_a, **_kw: {"usable": True})
    upstreams = {"django/django": tmp_path / "copy"}

    kept = arm.prepare_task({"instance_id": "a__a-1"}, task_repo, out, upstreams=upstreams)
    again = arm.prepare_task({"instance_id": "a__a-1"}, task_repo, out, upstreams=upstreams, retry_failed=True)
    untouched = arm.prepare_task({"instance_id": "a__a-2"}, task_repo, out, upstreams=upstreams, retry_failed=True)

    assert kept["built"] is False
    assert again["built"] is True and again["usable"] is True
    assert untouched == {"task": "a__a-2", "built": True, "usable": True}
    assert built == ["a__a-1"]


def test_a_task_without_a_local_copy_is_left_for_the_next_run(arm, tmp_path: Path) -> None:
    task_repo = tmp_path / "task-repo"
    out = tmp_path / "out"
    (task_repo / "tasks" / "a__a-1").mkdir(parents=True)
    (task_repo / "tasks" / "a__a-1" / "Dockerfile").write_text(RECIPE + CLONE_STEP, encoding="utf-8")
    (out / "status").mkdir(parents=True)

    row = arm.prepare_task({"instance_id": "a__a-1"}, task_repo, out, upstreams={"django/django": None})

    assert row["usable"] is False and "no local copy" in row["error"]
    assert not (out / "status" / "a__a-1.json").exists()
