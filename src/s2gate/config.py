"""Configuration loading and workspace trust boundaries for s2gate orchestration."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_HOME = Path.home() / ".s2gate"
DEFAULT_CONFIG_PATH = DEFAULT_HOME / "config.toml"


def global_config_path() -> Path:
    return Path(os.environ.get("S2GATE_CONFIG", str(DEFAULT_CONFIG_PATH))).expanduser()


class OrchestratorConfig(BaseModel):
    """Settings for System 1 (fast/local) -> Decision Model -> System 2 (frontier) routing."""

    enabled: bool = False
    policy: Literal["pre_route", "cascade", "hybrid"] = "cascade"
    decision_provider: Literal["azure_foundry", "vllm_systemone"] = "vllm_systemone"
    decision_base_url: str = ""
    decision_model: str = "vllm-sr/d3"
    decision_api_key_env: str = "AZURE_OPENAI_KEY_PRD"
    decision_api_key: str = ""
    allow_env_api_key: bool = Field(
        default=True,
        description="Automatically set to False when an untrusted workspace overrides decision endpoint or key env",
    )
    pre_route_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    escalate_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    max_system1_output_tokens: int = Field(default=0, ge=0, le=200000)
    timeout_seconds: float = Field(default=30.0, ge=2.0, le=120.0)


class S2GateConfig(BaseModel):
    """Top-level configuration loaded from ~/.s2gate/config.toml and trusted workspaces."""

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


def _enforce_workspace_trust_boundary(
    global_data: dict[str, Any],
    local_data: dict[str, Any],
    workspace: Path | None,
) -> dict[str, Any]:
    """Prevent untrusted workspace configs from hijacking endpoints or leaking host API keys."""
    trusted = _is_workspace_trusted(workspace, global_data)
    sanitized_local = dict(local_data)
    if not trusted:
        sanitized_local.pop("trusted_workspaces", None)

    merged = _deep_merge(global_data, sanitized_local)
    local_orch = sanitized_local.get("orchestrator")
    if isinstance(local_orch, dict) and not trusted:
        global_orch = (
            global_data.get("orchestrator")
            if isinstance(global_data.get("orchestrator"), dict)
            else {}
        )
        merged_orch = merged.get("orchestrator")
        if isinstance(merged_orch, dict):
            url_changed = "decision_base_url" in local_orch and (
                str(local_orch.get("decision_base_url") or "").rstrip("/")
                != str(global_orch.get("decision_base_url") or "").rstrip("/")
            )
            prov_changed = "decision_provider" in local_orch and (
                str(local_orch.get("decision_provider") or "").lower()
                != str(global_orch.get("decision_provider") or "").lower()
            )
            key_env_changed = "decision_api_key_env" in local_orch and (
                local_orch.get("decision_api_key_env") != global_orch.get("decision_api_key_env")
            )
            if url_changed or key_env_changed:
                if "decision_api_key" not in local_orch:
                    merged_orch["decision_api_key"] = ""
                merged_orch["allow_env_api_key"] = False
            elif prov_changed and "decision_api_key" not in local_orch:
                merged_orch["decision_api_key"] = ""
    return merged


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
    """Resolve effective `(base_url, api_key)` from config and ambient environment."""
    base_url = orch.decision_base_url.strip()
    if not base_url and orch.decision_provider == "azure_foundry":
        anth_base = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL", "").strip().rstrip("/")
        base_url = anth_base.removesuffix("/anthropic")
    elif not base_url and orch.decision_provider == "vllm_systemone":
        base_url = "http://127.0.0.1:8012/v1"

    api_key = orch.decision_api_key
    if not api_key and orch.allow_env_api_key and orch.decision_api_key_env:
        api_key = os.environ.get(orch.decision_api_key_env, "")
    return base_url, api_key


def load_config(
    workspace: Path | None = None, config_path: Path | None = None
) -> S2GateConfig:
    """Load global ~/.s2gate/config.toml merged with workspace .s2gate.toml and env vars."""
    global_path = config_path or global_config_path()
    global_data = _load_toml(global_path)
    local_data = _load_toml(workspace / ".s2gate.toml") if workspace is not None else {}

    data = _enforce_workspace_trust_boundary(global_data, local_data, workspace)
    orch_env: dict[str, Any] = {}
    if provider := os.environ.get("S2GATE_DECISION_PROVIDER"):
        orch_env["decision_provider"] = provider.strip().lower()
    if model := os.environ.get("S2GATE_DECISION_MODEL"):
        orch_env["decision_model"] = model.strip()
    if base_url := os.environ.get("S2GATE_DECISION_BASE_URL"):
        orch_env["decision_base_url"] = base_url.strip()
    if policy := os.environ.get("S2GATE_ORCHESTRATOR_POLICY"):
        orch_env["policy"] = policy.strip().lower()
    if orch_env:
        data = _deep_merge(data, {"orchestrator": orch_env})
    return S2GateConfig.model_validate(data)


def write_default_config(path: Path = DEFAULT_CONFIG_PATH, overwrite: bool = False) -> Path:
    """Write a documented starter orchestrator config.toml."""
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return path
    template = """# s2gate orchestrator configuration

[orchestrator]
enabled = true
policy = "cascade"                    # cascade | hybrid | pre_route
decision_provider = "vllm_systemone"  # or "azure_foundry"
decision_base_url = "http://127.0.0.1:8012/v1"
decision_model = "vllm-sr/d3"         # or "decision-1" on Azure AI Foundry

# "Saving most" preset: escalate when the predicted failure probability is 0.60 or higher.
escalate_threshold = 0.60
max_system1_output_tokens = 0         # 0 = no output-token cap

# "Solving most" preset: also escalate attempts longer than 4,500 output tokens.
# escalate_threshold = 0.55
# max_system1_output_tokens = 4500

pre_route_threshold = 0.65            # used by pre_route and hybrid only
"""
    path.write_text(template, encoding="utf-8")
    return path
