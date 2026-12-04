"""s2gate — System 1 -> Decision Model -> System 2 cost-saving orchestrator."""

from __future__ import annotations

__version__ = "0.5.0"

from s2gate.backends.decision import (  # noqa: E402
    AttemptEvaluation,
    BackendError,
    DecisionClient,
    DecisionRouteResult,
)
from s2gate.config import OrchestratorConfig, S2GateConfig, load_config  # noqa: E402
from s2gate.monitor import JsonlEventSink  # noqa: E402
from s2gate.orchestrator import AgentAttempt, OrchestratorOutcome, SystemOrchestrator  # noqa: E402

__all__ = [
    "__version__",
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
]
