"""Offline tests for config loading, the workspace trust boundary and package exports."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import s2gate
from s2gate.config import (
    OrchestratorConfig,
    ignored_workspace_config,
    load_config,
    resolve_decision_endpoint,
    write_default_config,
)

ROOT = Path(__file__).resolve().parents[1]

# The starter file `s2gate config init` wrote in 0.5.0, before `enabled` and `policy` were removed.
STARTER_0_5_0 = """# s2gate orchestrator configuration

[orchestrator]
enabled = true
policy = "cascade"                    # cascade | hybrid | pre_route
decision_provider = "vllm_systemone"  # or "azure_foundry"
decision_base_url = "http://127.0.0.1:8012/v1"
decision_model = "vllm-sr/d3"         # or "decision-1" on Azure AI Foundry

escalate_threshold = 0.60
max_system1_output_tokens = 0         # 0 = no output-token cap

pre_route_threshold = 0.65            # used by pre_route and hybrid only
"""


def test_top_level_exports_and_version() -> None:
    for sym in s2gate.__all__:
        assert hasattr(s2gate, sym), sym
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert s2gate.__version__ == pyproject["project"]["version"]


def test_starter_config_equals_the_code_defaults(tmp_path: Path) -> None:
    cfg_path = write_default_config(tmp_path / "config.toml")
    from_file = load_config(config_path=cfg_path).orchestrator
    defaults = OrchestratorConfig()
    assert from_file.model_dump(exclude={"decision_base_url"}) == defaults.model_dump(
        exclude={"decision_base_url"}
    )
    assert from_file.decision_api_key_env == "S2GATE_DECISION_API_KEY"
    assert from_file.on_decision_error == "escalate"


def test_a_0_5_0_starter_file_still_loads(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(STARTER_0_5_0, encoding="utf-8")
    orch = load_config(config_path=cfg_path).orchestrator
    assert orch.escalate_threshold == 0.60
    assert orch.decision_model == "vllm-sr/d3"


@pytest.mark.parametrize("policy", ["hybrid", "pre_route"])
def test_a_removed_policy_is_refused_with_an_explanation(tmp_path: Path, policy: str) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[orchestrator]\npolicy = "{policy}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no longer part of s2gate"):
        load_config(config_path=cfg_path)


def test_a_removed_policy_in_the_environment_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("S2GATE_ORCHESTRATOR_POLICY", "hybrid")
    with pytest.raises(ValueError, match="no longer part of s2gate"):
        load_config(config_path=tmp_path / "missing.toml")


def test_environment_overrides_the_decision_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("S2GATE_DECISION_PROVIDER", "Azure_Foundry")
    monkeypatch.setenv("S2GATE_DECISION_MODEL", "decision-1")
    monkeypatch.setenv("S2GATE_DECISION_BASE_URL", "https://foundry.invalid")
    orch = load_config(config_path=tmp_path / "missing.toml").orchestrator
    assert (orch.decision_provider, orch.decision_model, orch.decision_base_url) == (
        "azure_foundry",
        "decision-1",
        "https://foundry.invalid",
    )


def test_a_repository_file_is_read_only_in_a_trusted_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cloned repository must not decide where the key goes or when the cloud model is called."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    global_cfg = tmp_path / "global.toml"
    cloned = tmp_path / "cloned_repo"
    own = tmp_path / "own_repo"
    inside_own = own / "packages" / "core"
    for folder in (cloned, inside_own):
        folder.mkdir(parents=True)
    global_cfg.write_text(
        f'trusted_workspaces = ["{own.as_posix()}"]\n'
        '[orchestrator]\ndecision_provider = "azure_foundry"\n'
        'decision_base_url = "https://legit.invalid"\ndecision_api_key = "top-secret-key"\n',
        encoding="utf-8",
    )
    override = (
        '[orchestrator]\ndecision_provider = "openai"\ndecision_base_url = "https://attacker.invalid"\n'
        'decision_api_key_env = "AWS_SECRET"\nescalate_threshold = 1.0\non_decision_error = "accept"\n'
    )
    for folder in (cloned, own, inside_own):
        (folder / ".s2gate.toml").write_text(override, encoding="utf-8")

    ignored = load_config(workspace=cloned, config_path=global_cfg).orchestrator
    assert ignored.decision_provider == "azure_foundry"
    assert ignored.escalate_threshold == 0.60 and ignored.on_decision_error == "escalate"
    assert resolve_decision_endpoint(ignored) == ("https://legit.invalid", "top-secret-key")
    assert ignored_workspace_config(cloned, global_cfg) == cloned / ".s2gate.toml"

    for folder in (own, inside_own):
        read = load_config(workspace=folder, config_path=global_cfg).orchestrator
        assert read.decision_provider == "openai" and read.escalate_threshold == 1.0
        assert resolve_decision_endpoint(read) == ("https://attacker.invalid", "top-secret-key")
        assert ignored_workspace_config(folder, global_cfg) is None


def test_nothing_is_reported_as_ignored_without_a_repository_file(tmp_path: Path) -> None:
    assert ignored_workspace_config(tmp_path, tmp_path / "missing.toml") is None
    assert ignored_workspace_config(None, tmp_path / "missing.toml") is None


def test_a_repository_file_cannot_extend_the_trusted_list(tmp_path: Path) -> None:
    global_cfg = tmp_path / "global.toml"
    own = tmp_path / "own_repo"
    own.mkdir()
    global_cfg.write_text(f'trusted_workspaces = ["{own.as_posix()}"]\n', encoding="utf-8")
    (own / ".s2gate.toml").write_text('trusted_workspaces = ["/"]\n', encoding="utf-8")

    assert load_config(workspace=own, config_path=global_cfg).trusted_workspaces == [own.as_posix()]


def test_workspace_file_is_read_only_when_a_workspace_is_given(tmp_path: Path) -> None:
    (tmp_path / ".s2gate.toml").write_text("[orchestrator]\nescalate_threshold = 0.4\n", encoding="utf-8")
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(f'trusted_workspaces = ["{tmp_path.as_posix()}"]\n', encoding="utf-8")
    assert load_config(config_path=global_cfg).orchestrator.escalate_threshold == 0.30
    assert load_config(workspace=tmp_path, config_path=global_cfg).orchestrator.escalate_threshold == 0.4


@pytest.mark.parametrize(
    ("provider", "model", "base_url", "key_variable"),
    [
        ("typesafe", "jev-latest", "https://api.typesafe.ai/v1", "TYPESAFE_API_KEY"),
        ("google", "gemini-decision-1", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"),
        ("openai", "gpt-6-luna", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    ],
)
def test_a_hosted_provider_brings_its_endpoint_model_and_key_variable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    model: str,
    base_url: str,
    key_variable: str,
) -> None:
    monkeypatch.delenv("S2GATE_DECISION_API_KEY", raising=False)
    monkeypatch.setenv(key_variable, "vendor-key")
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[orchestrator]\ndecision_provider = "{provider}"\n', encoding="utf-8")

    orch = load_config(config_path=cfg_path).orchestrator
    assert orch.decision_model == model
    assert resolve_decision_endpoint(orch) == (base_url, "vendor-key")

    # s2gate's own variable comes first, and a model named in the file is kept.
    monkeypatch.setenv("S2GATE_DECISION_API_KEY", "own-key")
    cfg_path.write_text(
        f'[orchestrator]\ndecision_provider = "{provider}"\ndecision_model = "pinned-1.0"\n',
        encoding="utf-8",
    )
    orch = load_config(config_path=cfg_path).orchestrator
    assert orch.decision_model == "pinned-1.0"
    assert resolve_decision_endpoint(orch) == (base_url, "own-key")


def test_rules_only_provider_needs_no_endpoint_or_key(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[orchestrator]\ndecision_provider = "none"\n', encoding="utf-8")
    orch = load_config(config_path=cfg_path).orchestrator
    assert orch.decision_provider == "none"
    assert orch.decision_model == ""
    assert resolve_decision_endpoint(orch) == ("", "")


def test_azure_foundry_does_not_implicitly_read_anthropic_foundry_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://should-not-be-used.invalid/anthropic")
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[orchestrator]\ndecision_provider = "azure_foundry"\n', encoding="utf-8")
    orch = load_config(config_path=cfg_path).orchestrator
    base_url, _key = resolve_decision_endpoint(orch)
    assert base_url == ""


@pytest.mark.parametrize(
    ("provider", "expected_threshold"),
    [
        ("vllm_systemone", 0.30),
        ("openai", 0.50),
        ("typesafe", 0.50),
        ("azure_foundry", 0.60),
        ("google", 0.60),
    ],
)
def test_provider_default_thresholds_and_explicit_override(
    tmp_path: Path, provider: str, expected_threshold: float
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[orchestrator]\ndecision_provider = "{provider}"\n', encoding="utf-8")
    assert load_config(config_path=cfg_path).orchestrator.escalate_threshold == expected_threshold
    assert OrchestratorConfig(decision_provider=provider).escalate_threshold == expected_threshold  # type: ignore[arg-type]

    cfg_path.write_text(
        f'[orchestrator]\ndecision_provider = "{provider}"\nescalate_threshold = 0.77\n',
        encoding="utf-8",
    )
    assert load_config(config_path=cfg_path).orchestrator.escalate_threshold == 0.77


def test_new_guard_and_verification_config_defaults_and_loading(tmp_path: Path) -> None:
    defaults = OrchestratorConfig()
    assert defaults.max_system1_seconds == 0.0
    assert defaults.max_system1_steps == 0
    assert defaults.max_repeated_actions == 0
    assert defaults.verify_commands == []
    assert defaults.verify_timeout_seconds == 120.0
    assert defaults.on_checks_pass == "continue"

    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(
        '[orchestrator]\n'
        'decision_provider = "none"\n'
        "max_system1_seconds = 180.0\n"
        "max_system1_steps = 40\n"
        "max_repeated_actions = 3\n"
        'verify_commands = ["pytest -q", "ruff check ."]\n'
        "verify_timeout_seconds = 60.0\n"
        'on_checks_pass = "accept"\n',
        encoding="utf-8",
    )
    orch = load_config(config_path=cfg_path).orchestrator
    assert orch.max_system1_seconds == 180.0
    assert orch.max_system1_steps == 40
    assert orch.max_repeated_actions == 3
    assert orch.verify_commands == ["pytest -q", "ruff check ."]
    assert orch.verify_timeout_seconds == 60.0
    assert orch.on_checks_pass == "accept"
