"""Offline tests for `evals.experiment_decision` and `decision-opt-summary.json`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def exp_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evals"))
    import experiment_decision

    return experiment_decision


def test_decision_opt_summary_schema_and_sanitization() -> None:
    summary_path = ROOT / "evals" / "results" / "decision-opt-summary.json"
    assert summary_path.is_file()
    raw = summary_path.read_text(encoding="utf-8")
    # Ensure no API keys or local Windows filesystem paths leaked into summary artifact
    assert not re.search(r"sk-[A-Za-z0-9]{10,}|AIza[A-Za-z0-9]{10,}|D:\\\\DEV", raw)
    data = json.loads(raw)
    assert data["schema_version"] == "1.0"
    assert set(data["providers"]) == {"jev", "vllm_sr_d3"}
    assert (
        data["providers"]["jev"]["exp4_step10_semantic_progress"]["pro_all"]["progress_risk_auroc"]
        == 0.734
    )
    assert (
        data["providers"]["vllm_sr_d3"]["exp1_decomposed_audit_vs_frozen"]["verified_inkling"][
            "decomposed_quality_auroc"
        ]
        == 0.426
    )
    assert data["calibration_checks_d3"]["orchestrator_inkling_pro136"]["selected_risk_mode"] == "score5"


def test_summarize_experiment_and_cli_summarize_only(exp_mod, tmp_path: Path, capsys) -> None:
    records = [
        {
            "task": "t1",
            "s1_resolved": False,
            "p_fails": 0.9,
            "score": 0.4,
            "tokens_out": 6000,
            "per_file_p_fails": 0.9,
            "per_file_score": 0.4,
            "progress_risk": 0.8,
            "will_fail": 0.85,
            "a_resolved": True,
            "b_resolved": False,
            "pairwise": {"preferred": "A", "swap_consistent": True},
        },
        {
            "task": "t2",
            "s1_resolved": True,
            "p_fails": 0.1,
            "score": 3.6,
            "tokens_out": 1000,
            "per_file_p_fails": 0.1,
            "per_file_score": 3.6,
            "progress_risk": 0.2,
            "will_fail": 0.15,
            "a_resolved": False,
            "b_resolved": True,
            "pairwise": {"preferred": "A", "swap_consistent": False},
        },
    ]
    summary = exp_mod.summarize_experiment(records)
    assert summary["records"] == 2
    assert summary["pointwise"]["auroc_p_fails"] == 1.0
    assert summary["pointwise"]["auroc_score5"] == 1.0
    assert summary["pointwise"]["auroc_blend"] == 1.0
    assert summary["pointwise"]["auroc_hybrid"] == 1.0
    assert summary["per_file"]["auroc_per_file_p_fails"] == 1.0
    assert summary["per_file"]["auroc_per_file_score5"] == 1.0
    assert summary["progress"]["auroc_progress_risk"] == 1.0
    assert summary["progress"]["auroc_will_fail"] == 1.0
    assert summary["pairwise"]["swap_consistency_rate"] == 0.5
    assert summary["pairwise"]["one_pass_one_fail_n"] == 2
    assert summary["pairwise"]["one_pass_one_fail_correct"] == 1

    saved = tmp_path / "exp.json"
    saved.write_text(json.dumps({"records": records}), encoding="utf-8")
    rc = exp_mod.main(["--summarize-only", str(saved)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pointwise"]["auroc_score5"] == 1.0


def test_context_scaling_summary_schema_and_sanitization() -> None:
    summary_path = ROOT / "evals" / "results" / "context-scaling-summary.json"
    assert summary_path.is_file()
    raw = summary_path.read_text(encoding="utf-8")
    assert not re.search(r"sk-[A-Za-z0-9]{10,}|AIza[A-Za-z0-9]{10,}|D:\\\\DEV", raw)
    data = json.loads(raw)
    assert data["schema_version"] == "1.0"
    assert set(data["providers"]) == {"jev", "decision_1", "gpt_6_luna"}
    assert data["totals"]["live_calls"] == 7358
    assert data["totals"]["errors"] == 0
    assert (
        data["providers"]["gpt_6_luna"]["arms"]["A9_post_patch_40k"]["auroc"]["ver92"][
            "p_fails_auroc"
        ]
        == 0.703
    )
    assert data["providers"]["jev"]["arms"]["A3_full_files"]["calibration_95_recall"][
        "pro_inkling_136"
    ]["p_fails"]["saved_pct"] == pytest.approx(44.56)
