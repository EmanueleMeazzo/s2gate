"""Offline unit tests for `evals.analyze_pro`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def analyze(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(ROOT / "evals"))
    import analyze_pro

    return analyze_pro


def test_repo_of_parses_pro_and_verified_task_ids(analyze) -> None:
    assert (
        analyze.repo_of(
            "instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2"
        )
        == "ansible__ansible"
    )
    assert analyze.repo_of("instance_org__my-repo-0a1b2c-v9f8e7d") == "org__my-repo"
    assert analyze.repo_of("scikit-learn__scikit-learn-12345") == "scikit-learn__scikit-learn"


def test_stratified_split_balances_each_repository_deterministically(analyze) -> None:
    tasks = (
        [f"instance_a__r1-{i:06x}-v111111" for i in range(10)]
        + [f"instance_b__r2-{i:06x}-v222222" for i in range(7)]
        + [f"instance_c__r3-{i:06x}-v333333" for i in range(5)]
    )
    dev1, hold1 = analyze.stratified_split(tasks)
    dev2, hold2 = analyze.stratified_split(list(reversed(tasks)))

    assert (dev1, hold1) == (dev2, hold2)
    assert dev1.isdisjoint(hold1)
    assert dev1 | hold1 == set(tasks)
    assert sum(1 for t in dev1 if analyze.repo_of(t) == "a__r1") == 5
    assert sum(1 for t in dev1 if analyze.repo_of(t) == "b__r2") in (3, 4)
    assert sum(1 for t in dev1 if analyze.repo_of(t) == "c__r3") in (2, 3)


def _pro_item(
    task: str,
    *,
    s1_resolved: bool,
    s2_resolved: bool,
    p_fails: float,
    exit_status: str = "Submitted",
    patch_chars: int = 80,
    tokens_out: int = 1200,
    s2_usd: float = 0.50,
) -> dict:
    return {
        "task": task,
        "difficulty": "medium",
        "pre_route": {"p_system2": 0.5, "seconds": 0.1, "usage": {}},
        "system1": {
            "exit_status": exit_status,
            "patch_chars": patch_chars,
            "calls": 10,
            "tokens_out": tokens_out,
            "seconds": 25.0,
            "usd": 0.0,
            "resolved": s1_resolved,
        },
        "post_eval": {
            "p_fails": p_fails,
            "p_system2": p_fails,
            "score": 2.0,
            "seconds": 0.2,
            "usage": {"input_tokens": 1000, "output_tokens": 2},
        },
        "system2": {
            "exit_status": "Submitted",
            "patch_chars": 120,
            "calls": 15,
            "seconds": 40.0,
            "usd": s2_usd,
            "litellm_usd": s2_usd,
            "resolved": s2_resolved,
        },
    }


def test_analyze_report_summarizes_per_repo_and_calibrates_scorers(analyze, tmp_path: Path) -> None:
    items = []
    rescore_rows = []
    for i in range(6):
        task = f"instance_a__r1-{i:06x}-v111111"
        s1_ok = i % 2 == 0
        items.append(
            _pro_item(
                task,
                s1_resolved=s1_ok,
                s2_resolved=True,
                p_fails=0.50,
                tokens_out=5500 if not s1_ok else 900,
            )
        )
        rescore_rows.append(
            {
                "report": "pro.json",
                "task": task,
                "p_fails": 0.15 if s1_ok else 0.75,
                "p_system2": 0.15 if s1_ok else 0.75,
                "score": 4.0 if s1_ok else 1.0,
                "usage": {"input_tokens": 800},
                "seconds": 0.3,
            }
        )
    for i in range(4):
        task = f"instance_b__r2-{i:06x}-v222222"
        unfinished = i == 0
        s1_ok = i >= 2
        items.append(
            _pro_item(
                task,
                s1_resolved=s1_ok,
                s2_resolved=True,
                p_fails=1.0 if unfinished else 0.50,
                exit_status="TimeExceeded" if unfinished else "Submitted",
                patch_chars=0 if unfinished else 80,
                tokens_out=6000 if (not unfinished and not s1_ok) else 1000,
            )
        )
        if not unfinished:
            rescore_rows.append(
                {
                    "report": "pro.json",
                    "task": task,
                    "p_fails": 0.20 if s1_ok else 0.80,
                    "p_system2": 0.20 if s1_ok else 0.80,
                    "score": 4.0 if s1_ok else 1.0,
                    "usage": {"input_tokens": 800},
                    "seconds": 0.3,
                }
            )

    report_path = tmp_path / "pro.json"
    report_path.write_text(
        json.dumps({"decision_model": "decision-1", "s1_model": "qwen4", "items": items}),
        encoding="utf-8",
    )

    out = analyze.analyze_report(report_path, {"luna": rescore_rows})
    assert out["tasks"] == 10
    assert out["split"] == {"dev": 5, "holdout": 5}
    assert out["per_repo"]["a__r1"]["tasks"] == 6
    assert out["per_repo"]["b__r2"]["tasks"] == 4
    assert out["per_repo"]["b__r2"]["s1_incomplete"] == 1

    luna = out["scorers"]["luna"]
    assert luna["matched_submitted_attempts"] == 9
    assert luna["auroc"]["pooled"]["auroc_s1_fails"] == pytest.approx(1.0)
    rec_save = luna["recommended"]["saving_most"]
    assert 0.20 < rec_save["escalate_threshold"] <= 0.75
    assert rec_save["holdout"]["resolved"] == len(
        [it for it in items if it["task"] in analyze.stratified_split([x["task"] for x in items])[1]]
    )
