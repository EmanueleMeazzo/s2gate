"""Configuration loading and workspace trust boundaries for s2gate orchestration."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from s2gate.backends.decision import (
    MAX_CONTEXT_CHARS,
    MAX_DIFF_CHARS,
    PROVIDERS,
    DecisionProvider,
)
from s2gate.diff_context import ContextMode

DEFAULT_HOME = Path.home() / ".s2gate"
DEFAULT_CONFIG_PATH = DEFAULT_HOME / "config.toml"


DEFAULT_PROVIDER: DecisionProvider = "vllm_systemone"
ConfigProvider = Literal["none", "azure_foundry", "vllm_systemone", "typesafe", "google", "openai"]


def global_config_path() -> Path:
    return Path(os.environ.get("S2GATE_CONFIG", str(DEFAULT_CONFIG_PATH))).expanduser()


class OrchestratorConfig(BaseModel):
    """Settings for the gate: which decision model to ask and when to call the cloud model."""

    decision_provider: ConfigProvider = DEFAULT_PROVIDER
    decision_base_url: str = Field(
        default="", description="Empty means the provider's usual endpoint, where it has one"
    )
    decision_model: str = Field(default="", description="Empty means the provider's usual model")
    decision_api_key_env: str = "S2GATE_DECISION_API_KEY"
    decision_api_key: str = ""
    escalate_threshold: float = Field(
        default=PROVIDERS[DEFAULT_PROVIDER].default_threshold, ge=0.0, le=1.0
    )
    max_system1_output_tokens: int = Field(default=0, ge=0, le=200000)
    max_system1_seconds: float = Field(default=0.0, ge=0.0, le=86400.0)
    max_system1_steps: int = Field(default=0, ge=0, le=10000)
    max_repeated_actions: int = Field(default=0, ge=0, le=1000)
    verify_commands: list[str] = Field(default_factory=list)
    verify_timeout_seconds: float = Field(default=120.0, ge=1.0, le=3600.0)
    on_checks_pass: Literal["continue", "accept"] = "continue"
    risk_mode: Literal["p_fails", "score5", "blend", "hybrid"] = "p_fails"
    hybrid_telemetry_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    hybrid_token_scale: int = Field(default=8000, ge=500, le=200000)
    split_large_diffs: bool = False
    context_mode: ContextMode = "pre_patch"
    max_diff_chars: int = Field(default=MAX_DIFF_CHARS, ge=1000, le=200_000)
    max_context_chars: int = Field(default=MAX_CONTEXT_CHARS, ge=0, le=200_000)
    retry_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    retry_on_failure: bool = False
    pairwise_escalate_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    on_decision_error: Literal["escalate", "accept", "raise"] = Field(
        default="escalate",
        description="What the gate does with a finished local attempt when the decision model cannot be reached",
    )
    decision_usd_per_mtok_input: float = Field(
        default=0.0,
        ge=0.0,
        description="Price of the decision model per million input tokens, used to report decision_usd",
    )
    pre_route_threshold: float = Field(
        default=0.65, ge=0.0, le=1.0, description="Cutoff used by `s2gate route` only"
    )
    timeout_seconds: float = Field(default=30.0, ge=2.0, le=120.0)

    @model_validator(mode="before")
    @classmethod
    def _apply_provider_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("escalate_threshold") is not None:
            return data
        provider = str(data.get("decision_provider") or DEFAULT_PROVIDER).strip().lower()
        if provider in PROVIDERS:
            return {**data, "escalate_threshold": PROVIDERS[provider].default_threshold}
        return data

    @model_validator(mode="after")
    def _use_the_providers_model(self) -> OrchestratorConfig:
        if self.decision_provider == "none":
            self.decision_model = ""
            return self
        if not self.decision_model.strip():
            self.decision_model = PROVIDERS[self.decision_provider].default_model
        return self


class S2GateConfig(BaseModel):
    """Settings from `~/.s2gate/config.toml`, and from the `.s2gate.toml` of a trusted workspace."""

    trusted_workspaces: list[str] = Field(default_factory=list)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)


def _is_workspace_trusted(workspace: Path | None, global_data: dict[str, Any]) -> bool:
    if workspace is None:
        return False
    trusted = global_data.get("trusted_workspaces")
    if not isinstance(trusted, list):
        return False
    try:
        ws_resolved = workspace.expanduser().resolve()
    except OSError:
        return False
    for raw in trusted:
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            entry = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if ws_resolved == entry or ws_resolved.is_relative_to(entry):
            return True
    return False


def ignored_workspace_config(workspace: Path | None, config_path: Path | None = None) -> Path | None:
    """The workspace's `.s2gate.toml` when it exists and `load_config` does not read it.

    That is the case when the workspace is not listed under `trusted_workspaces` in the
    user's own config. Returns None when there is no such file or when it is read.
    """
    if workspace is None:
        return None
    local_path = workspace / ".s2gate.toml"
    if not local_path.is_file():
        return None
    global_data = _load_toml(config_path or global_config_path())
    return None if _is_workspace_trusted(workspace, global_data) else local_path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_decision_endpoint(orch: OrchestratorConfig) -> tuple[str, str]:
    """Resolve effective `(base_url, api_key)` from config and ambient environment.

    The key is `decision_api_key`, else the variable named by `decision_api_key_env`, else
    the provider's own variable (`TYPESAFE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`).
    Returns `("", "")` when `decision_provider` is `"none"` (rules-only mode).
    """
    if orch.decision_provider == "none":
        return "", ""
    spec = PROVIDERS[orch.decision_provider]
    base_url = orch.decision_base_url.strip() or spec.default_base_url

    api_key = orch.decision_api_key
    if not api_key:
        for variable in (orch.decision_api_key_env, spec.key_env):
            api_key = os.environ.get(variable, "") if variable else ""
            if api_key:
                break
    return base_url, api_key


def load_config(
    workspace: Path | None = None, config_path: Path | None = None
) -> S2GateConfig:
    """Load `~/.s2gate/config.toml`, the workspace's `.s2gate.toml` if trusted, and the environment.

    A workspace file is read only when the workspace is listed under `trusted_workspaces` in
    the user's own config; in any other workspace it is ignored, because a cloned repository
    could otherwise change where the key goes and when the cloud model is called. The list
    itself comes from the user's own config only. `ignored_workspace_config` says whether a
    file was left out.
    """
    global_path = config_path or global_config_path()
    global_data = _load_toml(global_path)
    local_data: dict[str, Any] = {}
    if workspace is not None and _is_workspace_trusted(workspace, global_data):
        local_data = _load_toml(workspace / ".s2gate.toml")
        local_data.pop("trusted_workspaces", None)

    data = _deep_merge(global_data, local_data)
    orch_env: dict[str, Any] = {}
    if provider := os.environ.get("S2GATE_DECISION_PROVIDER"):
        orch_env["decision_provider"] = provider.strip().lower()
    if model := os.environ.get("S2GATE_DECISION_MODEL"):
        orch_env["decision_model"] = model.strip()
    if base_url := os.environ.get("S2GATE_DECISION_BASE_URL"):
        orch_env["decision_base_url"] = base_url.strip()
    if orch_env:
        data = _deep_merge(data, {"orchestrator": orch_env})
    _reject_removed_policy(data)
    return S2GateConfig.model_validate(data)


def _reject_removed_policy(data: dict[str, Any]) -> None:
    """Fail loudly on a config that asks for a policy the package no longer has.

    Version 0.5.0 also shipped `pre_route` and `hybrid`. Settings files written by it carry
    `policy = "cascade"`, which is still what the gate does, so that value is accepted.
    """
    orch = data.get("orchestrator")
    configured = orch.get("policy") if isinstance(orch, dict) else None
    requested = os.environ.get("S2GATE_ORCHESTRATOR_POLICY") or configured
    if requested is None or str(requested).strip().lower() == "cascade":
        return
    raise ValueError(
        f"policy {requested!r} is no longer part of s2gate: the gate always tries the local "
        "model first and scores the finished attempt. Remove the `policy` setting "
        "(or S2GATE_ORCHESTRATOR_POLICY)."
    )


def write_default_config(path: Path = DEFAULT_CONFIG_PATH, overwrite: bool = False) -> Path:
    """Write a documented starter config.toml."""
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return path
    template = """# s2gate configuration

# Repositories whose own .s2gate.toml is read. A file in any other repository is ignored.
# trusted_workspaces = ["/path/to/repository"]

[orchestrator]
decision_provider = "vllm_systemone"  # or "azure_foundry", "typesafe", "google", "openai", "none" (rules-only)
decision_base_url = "http://127.0.0.1:8012/v1"
decision_model = "vllm-sr/d3"         # or "decision-1" on Azure AI Foundry
# decision_api_key_env = "S2GATE_DECISION_API_KEY"  # environment variable that holds the key

# Hosted providers that need no URL. Leave decision_base_url and decision_model out to use
# the provider's usual endpoint and model (set decision_provider = "none" for rules-only mode):
# decision_provider = "typesafe"      # Jev (jev-latest); key in TYPESAFE_API_KEY
# decision_provider = "google"        # Gemini Decision 1; key in GEMINI_API_KEY
# decision_provider = "openai"        # GPT-6 Luna; key in OPENAI_API_KEY
# Calibrated "saving most" defaults when escalate_threshold is left out:
# 0.30 for vllm-sr/d3, 0.50 for gpt-6-luna / jev-latest, 0.60 for decision-1.

# "Saving most" preset: escalate when the predicted failure probability reaches the threshold.
escalate_threshold = 0.30
max_system1_output_tokens = 0         # 0 = no output-token cap

# "Solving most" preset: also escalate attempts longer than 4,500 output tokens.
# escalate_threshold = 0.30           # or 0.55 for Decision-1
# max_system1_output_tokens = 4500

# Optional live System 1 wall-clock, step, and loop limits:
# max_system1_seconds = 180.0
# max_system1_steps = 50
# max_repeated_actions = 3

# Optional execution-backed verification commands before querying the decision model:
# verify_commands = ["pytest -q", "ruff check ."]
# verify_timeout_seconds = 120.0
# on_checks_pass = "continue"         # or "accept" to trust green checks without a decision call

# Decision-model scoring & retry optimizations (defaults preserve v0.5.0 p_fails behavior):
# risk_mode = "p_fails"               # or "score5", "blend", "hybrid"
# hybrid_telemetry_weight = 0.25      # weight on output tokens in "hybrid" mode
# hybrid_token_scale = 8000
# split_large_diffs = false           # score multi-file patches per file when over char budget
# context_mode = "pre_patch"          # or "post_patch", "full_file"
# max_diff_chars = 16000
# max_context_chars = 12000           # set higher (e.g. 40000-68000) or 0 for diff-only
# retry_threshold = 0.25              # 3-zone lower bound: retry [retry_threshold, escalate_threshold)
# retry_on_failure = false            # also retry escalated attempts before System 2
# pairwise_escalate_threshold = 0.35  # p_both_bad cutoff in swap-debiased pairwise comparison

# When the decision model cannot be reached: "escalate" sends the task to the cloud model,
# "accept" keeps the local patch, "raise" stops with an error.
on_decision_error = "escalate"

# Price of the decision model per million input tokens, for the reported decision cost.
# decision_usd_per_mtok_input = 0.042  # Decision-1 on Azure AI Foundry

pre_route_threshold = 0.65            # cutoff for `s2gate route` only
"""
    path.write_text(template, encoding="utf-8")
    return path
