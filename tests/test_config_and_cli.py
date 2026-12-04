"""Offline tests for orchestrator config CLI, diff context builder, and package exports."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import s2gate
from s2gate.cli import app
from s2gate.diff_context import build_context_from_sources, extract_changed_files


def test_top_level_exports() -> None:
    assert s2gate.__version__ == "0.5.0"
    for sym in (
        "AgentAttempt",
        "AttemptEvaluation",
        "BackendError",
        "DecisionClient",
        "DecisionRouteResult",
        "JsonlEventSink",
        "OrchestratorConfig",
        "OrchestratorOutcome",
        "SystemOrchestrator",
        "S2GateConfig",
        "load_config",
    ):
        assert hasattr(s2gate, sym)


def test_diff_context_builder_extracts_bounded_hunks() -> None:
    diff = (
        "diff --git a/pkg/mod.py b/pkg/mod.py\n"
        "--- a/pkg/mod.py\n"
        "+++ b/pkg/mod.py\n"
        "@@ -2,2 +2,2 @@\n"
        "-old\n"
        "+new\n"
    )
    assert extract_changed_files(diff) == ["pkg/mod.py"]
    src = "\n".join(f"line {i}" for i in range(1, 20))
    ctx = build_context_from_sources(
        diff, lambda p: src if p == "pkg/mod.py" else None, context_lines=1
    )
    assert "### pkg/mod.py (lines 1-4)" in ctx
    assert "2: line 2" in ctx


def test_cli_config_init_show_and_doctor(monkeypatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))
    monkeypatch.setenv("S2GATE_DECISION_PROVIDER", "vllm_systemone")

    runner = CliRunner()
    res_init = runner.invoke(app, ["config", "init"])
    assert res_init.exit_code == 0, res_init.output
    assert cfg_path.is_file()

    res_show = runner.invoke(app, ["config", "show", "--workspace", str(tmp_path)])
    assert res_show.exit_code == 0, res_show.output
    parsed = json.loads(res_show.output)
    assert parsed["orchestrator"]["decision_provider"] == "vllm_systemone"
    assert parsed["orchestrator"]["max_system1_output_tokens"] == 0

    res_doc = runner.invoke(app, ["doctor", "--workspace", str(tmp_path)])
    assert res_doc.exit_code == 0, res_doc.output
    assert "Orchestrator policy" in res_doc.output
