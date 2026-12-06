"""Offline tests for the `s2gate` command line: route, config and doctor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from conftest import FakeDecisionServer, decision_payload
from typer.testing import CliRunner

from s2gate.cli import app

runner = CliRunner()


@pytest.fixture
def azure_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No config file; the Azure provider, endpoint and key come from the environment."""
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setenv("S2GATE_DECISION_PROVIDER", "azure_foundry")
    monkeypatch.setenv("S2GATE_DECISION_BASE_URL", "https://foundry.invalid")
    monkeypatch.setenv("S2GATE_DECISION_API_KEY", "cli-key")
    return tmp_path


def test_route_prints_json_that_survives_a_pipe(
    decision_server: FakeDecisionServer, azure_env: Path
) -> None:
    """A long value must not be wrapped at the terminal width, which would break the JSON."""
    reply = decision_payload(p_system2=0.82)
    reply["answers"]["route"]["note"] = "long " * 60
    decision_server.reply(reply)

    res = runner.invoke(app, ["route", "Rewrite compiler backend", "--workspace", str(azure_env), "--json"])
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.output)
    assert parsed["choice"] == "system2"
    assert parsed["p_system2"] == pytest.approx(0.82)
    assert parsed["raw_answers"]["route"]["note"] == "long " * 60
    assert decision_server.requests[0].headers["api-key"] == "cli-key"


def test_route_reports_an_unreachable_endpoint_without_a_traceback(
    decision_server: FakeDecisionServer, retry_pauses: list[float], azure_env: Path
) -> None:
    decision_server.reply(*[httpx.ConnectError("connection refused")] * 4)
    res = runner.invoke(app, ["route", "Fix typo", "--workspace", str(azure_env)])
    assert res.exit_code == 1
    assert "ConnectError" in res.output
    assert res.exception is None or isinstance(res.exception, SystemExit)


def test_config_init_and_show(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))

    res_init = runner.invoke(app, ["config", "init"])
    assert res_init.exit_code == 0, res_init.output
    assert cfg_path.is_file()

    res_show = runner.invoke(app, ["config", "show", "--workspace", str(tmp_path)])
    assert res_show.exit_code == 0, res_show.output
    parsed = json.loads(res_show.output)
    assert parsed["orchestrator"]["decision_provider"] == "vllm_systemone"
    assert parsed["orchestrator"]["max_system1_output_tokens"] == 0
    assert "policy" not in parsed["orchestrator"] and "enabled" not in parsed["orchestrator"]


def test_a_repository_file_outside_the_trusted_list_is_ignored_and_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "config.toml"
    repo = tmp_path / "cloned"
    repo.mkdir()
    (repo / ".s2gate.toml").write_text("[orchestrator]\nescalate_threshold = 1.0\n", encoding="utf-8")
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))
    monkeypatch.setenv("COLUMNS", "400")

    shown = runner.invoke(app, ["config", "show", "--workspace", str(repo)])
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout)["orchestrator"]["escalate_threshold"] == 0.3
    assert "is not read" in shown.stderr and "trusted_workspaces" in shown.stderr

    doctor = runner.invoke(app, ["doctor", "--workspace", str(repo)])
    assert doctor.exit_code == 0, doctor.output
    assert "Repository config" in doctor.output and "Ignored" in doctor.output
    assert "escalate_threshold=0.30" in doctor.output

    cfg_path.write_text(f'trusted_workspaces = ["{repo.as_posix()}"]\n', encoding="utf-8")
    trusted = runner.invoke(app, ["doctor", "--workspace", str(repo)])
    assert "Repository config" in trusted.output and "Read" in trusted.output
    assert "escalate_threshold=1.00" in trusted.output
    assert runner.invoke(app, ["config", "show", "--workspace", str(repo)]).stderr == ""


def test_doctor_passes_on_the_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The release smoke test runs `s2gate doctor` on a machine with no config at all."""
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "Gate settings" in res.output
    assert "output_token_cap=off" in res.output


def test_doctor_exits_1_when_the_key_is_missing(azure_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("S2GATE_DECISION_API_KEY")
    res = runner.invoke(app, ["doctor", "--workspace", str(azure_env), "--ping"])
    assert res.exit_code == 1
    assert "Missing" in res.output
    assert "Skipped" in res.output


def test_doctor_ping_asks_the_endpoint(
    decision_server: FakeDecisionServer, azure_env: Path
) -> None:
    decision_server.reply({"answers": {"ok": {"type": "noul", "noul": 0.9}}})
    ok = runner.invoke(app, ["doctor", "--workspace", str(azure_env), "--ping"])
    assert ok.exit_code == 0, ok.output
    assert "Decision reply" in ok.output
    assert len(decision_server.requests) == 1

    decision_server.reply(httpx.Response(401, text="bad key"))
    failed = runner.invoke(app, ["doctor", "--workspace", str(azure_env), "--ping"])
    assert failed.exit_code == 1
    assert "Failed" in failed.output


def test_doctor_names_the_key_variables_of_a_hosted_provider(
    decision_server: FakeDecisionServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setenv("S2GATE_DECISION_PROVIDER", "google")
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("S2GATE_DECISION_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    missing = runner.invoke(app, ["doctor", "--workspace", str(tmp_path)])
    assert missing.exit_code == 1
    assert "model=gemini-decision-1" in missing.output
    assert "S2GATE_DECISION_API_KEY or GEMINI_API_KEY (empty)" in missing.output

    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    decision_server.reply({"answers": {"ok": {"type": "noul", "noul": 0.9, "confidence": 0.8}}})
    ok = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--ping"])
    assert ok.exit_code == 0, ok.output
    sent = decision_server.requests[0]
    assert str(sent.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert sent.headers["x-goog-api-key"] == "g-key"


def test_doctor_and_route_with_rules_only_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[orchestrator]\ndecision_provider = "none"\n', encoding="utf-8")
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))
    monkeypatch.setenv("COLUMNS", "200")

    doc = runner.invoke(app, ["doctor", "--workspace", str(tmp_path)])
    assert doc.exit_code == 0, doc.output
    assert "Disabled" in doc.output and "Rules-only mode" in doc.output

    ping = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--ping"])
    assert ping.exit_code == 0, ping.output
    assert "Skipped" in ping.output

    routed = runner.invoke(app, ["route", "Fix bug", "--workspace", str(tmp_path)])
    assert routed.exit_code == 1
    assert "decision_provider='none'" in routed.output
