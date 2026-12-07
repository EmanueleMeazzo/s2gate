"""s2gate: try a coding task on a local model first, call the cloud model only when needed."""

from __future__ import annotations

from s2gate._version import __version__
from s2gate.backends.decision import (
    AttemptScore,
    BackendError,
    DecisionClient,
    DecisionRouteResult,
    PairwiseComparison,
    ProgressScore,
)
from s2gate.batch import BatchItemResult, BatchResult, BatchTask
from s2gate.config import OrchestratorConfig, S2GateConfig, load_config
from s2gate.diff_context import (
    ContextMode,
    build_context_from_git,
    build_context_from_sources,
    build_full_file_context_from_sources,
    build_post_patch_context_from_sources,
    extract_context_by_file,
    merge_dual_context,
    split_diff_by_file,
)
from s2gate.guard import ProgressScorer, System1AbortError, System1Guard
from s2gate.monitor import JsonlEventSink
from s2gate.orchestrator import (
    AgentAttempt,
    AttemptEvaluation,
    AttemptScorer,
    CloudBudgetExceededError,
    EmptyCloudAttemptError,
    OrchestratorOutcome,
    SystemOrchestrator,
    compute_risk,
    rule_escalation,
)
from s2gate.proxy import TokenCapProxy
from s2gate.verify import AttemptVerifier, CheckResult, CommandVerifier, VerificationResult

__all__ = [
    "__version__",
    "AgentAttempt",
    "AttemptEvaluation",
    "AttemptScore",
    "AttemptScorer",
    "AttemptVerifier",
    "BackendError",
    "BatchItemResult",
    "BatchResult",
    "BatchTask",
    "CheckResult",
    "CloudBudgetExceededError",
    "CommandVerifier",
    "ContextMode",
    "DecisionClient",
    "DecisionRouteResult",
    "EmptyCloudAttemptError",
    "JsonlEventSink",
    "OrchestratorConfig",
    "OrchestratorOutcome",
    "PairwiseComparison",
    "ProgressScore",
    "ProgressScorer",
    "System1AbortError",
    "System1Guard",
    "SystemOrchestrator",
    "S2GateConfig",
    "TokenCapProxy",
    "VerificationResult",
    "build_context_from_git",
    "build_context_from_sources",
    "build_full_file_context_from_sources",
    "build_post_patch_context_from_sources",
    "compute_risk",
    "extract_context_by_file",
    "load_config",
    "merge_dual_context",
    "rule_escalation",
    "split_diff_by_file",
]
