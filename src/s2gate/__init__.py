"""s2gate: try a coding task on a local model first, call the cloud model only when needed."""

from __future__ import annotations

from s2gate._version import __version__
from s2gate.backends.decision import (
    AttemptScore,
    BackendError,
    DecisionClient,
    DecisionRouteResult,
)
from s2gate.config import OrchestratorConfig, S2GateConfig, load_config
from s2gate.diff_context import build_context_from_git, build_context_from_sources
from s2gate.monitor import JsonlEventSink
from s2gate.orchestrator import (
    AgentAttempt,
    AttemptEvaluation,
    AttemptScorer,
    EmptyCloudAttemptError,
    OrchestratorOutcome,
    SystemOrchestrator,
    rule_escalation,
)

__all__ = [
    "__version__",
    "AgentAttempt",
    "AttemptEvaluation",
    "AttemptScore",
    "AttemptScorer",
    "BackendError",
    "DecisionClient",
    "DecisionRouteResult",
    "EmptyCloudAttemptError",
    "JsonlEventSink",
    "OrchestratorConfig",
    "OrchestratorOutcome",
    "SystemOrchestrator",
    "S2GateConfig",
    "build_context_from_git",
    "build_context_from_sources",
    "load_config",
    "rule_escalation",
]
