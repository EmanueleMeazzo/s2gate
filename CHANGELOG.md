# Changelog

## Unreleased

### Benchmark

- **The published figures are replaced by an offline rerun.** In the v0.5.0 benchmark the agent sandboxes had network access, and Qwen4-35B-A3B-FP8 downloaded upstream code in 16 of its 60 sessions; 11 of its 39 solves came from those sessions. The rerun starts every agent sandbox without network, on task environments rebuilt for ARM, and covers 57 of the 60 tasks. Qwen4-35B-A3B-FP8 alone solves 30 of 57 (was 39 of 60) and Inkling-2-Mini 38 of 57 (was 36 of 60). "Saving most" now solves 45 of 57 with 38.9% saved on Qwen4-35B-A3B-FP8 (was 51 of 60 with 53.7%) and 45 of 57 with 70.6% saved on Inkling-2-Mini (was 49 of 60 with 49.5%). "Solving most" solves 50 of 57 on both, with 20.4% and 44.2% saved. On Qwen4-35B-A3B-FP8 the decision score added no solves beyond sending unfinished attempts to the cloud model. `README.md`, `evals/orchestrator.md`, `evals/README.md` and the charts carry the new figures; the earlier result files stay in `evals/results` for the record.
- `evals/results/rescore-d3-attempts.json` holds the scores of a self-hosted `vllm-sr/d3` on the finished attempts of the rerun. Its probabilities sit lower than Decision-1's, and the preset thresholds have not been tuned for it.
- `evals/results/rescore-luna-attempts.json` holds the scores of `gpt-6-luna` (OpenAI Decisions API) on the same attempts. It ranked failing attempts better than Decision-1 (AUROC 0.620 against 0.444 on Qwen4-35B-A3B-FP8's attempts, 0.706 against 0.583 on Inkling-2-Mini's).
- **SWE-bench Pro Python subset (`n = 136`, offline) & 4-way rescores.** Added `evals/results/orchestrator-qwen4-pro136.json`, `orchestrator-inkling-pro136.json`, and 4-way rescores (`rescore-pro-d3.json`, `rescore-pro-luna.json`, `rescore-pro-jev.json`) across `31 ansible`, `45 openlibrary`, and `60 qutebrowser` tasks rebuilt on ARM without network. An offline `--with-trajectory` prompt experiment lowered AUROC across `Decision-1`, `Luna`, and `Jev`, so `DecisionClient.score_attempt` retains the frozen prompt.

### Breaking

- **One flow.** The package now ships only the post-attempt gate (the former `cascade` policy). `pre_route` and `hybrid` are gone from `SystemOrchestrator`, together with its `policy` and `pre_route_threshold` arguments, `OrchestratorOutcome.policy` and `.pre_route`, the `orchestrator_route` event and the `S2GATE_ORCHESTRATOR_POLICY` variable. A config with `policy = "cascade"` still loads; any other value is refused with an explanation. The benchmark still reports both removed policies, simulated in `evals/benchmark_orchestrator.py`.
- **`AgentAttempt.completed` replaces the `"Submitted"` convention.** An attempt is unfinished when `completed` is false or the patch is empty. `exit_status` is now free text and decides nothing. If your agent signalled an unfinished run through `exit_status`, set `completed=False` instead.
- **`AgentAttempt.context` replaces `run_task(context=...)`.** The source context depends on the patch, so the local attempt reports it.
- **`DecisionClient.evaluate_attempt` is now `score_attempt`** and returns an `AttemptScore` (probabilities only). The gate builds the verdict: `AttemptEvaluation` moved to `s2gate.orchestrator` (still exported from `s2gate`) and gained `decided_by`.
- **A decision reply without a failure probability raises `BackendError`.** It used to count as 0.5, which is below both preset thresholds, so every local patch was kept.
- **`SystemOrchestrator` defaults to `escalate_threshold=0.60`** (was 0.50), the same as the config default and the "saving most" preset.
- **`decision_api_key_env` defaults to `S2GATE_DECISION_API_KEY`** (was `AZURE_OPENAI_KEY_PRD`).
- **A repository's `.s2gate.toml` is read only when the repository is listed under `trusted_workspaces`.** In any other repository the file is ignored, and `s2gate doctor`, `s2gate config show` and `s2gate route` say so. It used to be read with only its endpoint kept away from your key, which still let a cloned repository change the threshold, the output-token cap and what happens when the decision model cannot be reached. The `allow_env_api_key` setting, which the old rule switched off by itself, is removed, and a repository file can no longer change `trusted_workspaces`.
- **`run_task` raises `EmptyCloudAttemptError` when the gate called the cloud model and its attempt has no patch.** It used to return an outcome with an empty `final_diff`. The error carries both attempts, the verdict and the decision cost.
- The unused `enabled` setting is removed.
- `s2gate doctor` exits with status 1 when the endpoint or a required key is missing.
- `evals/benchmark_orchestrator.py` needs `--dataset` or `S2GATE_BENCH_DATASET`; it no longer defaults to a path on one machine.
- `evals/benchmark_orchestrator.py` starts agent containers without network access, because an agent with network access can download the upstream fix for its task. `--allow-agent-network` restores the old behaviour, and each report records the setting as `agent_network`.

### Added

- **Three more decision providers.** `typesafe` (Jev, SystemOne at `api.typesafe.ai`), `google` (Gemini Decision 1, the Gemini Decisions API) and `openai` (GPT-6 Luna, the OpenAI Decisions API; also reachable on Azure with `decision_base_url = "https://<resource>/openai/v1"`). Each brings its endpoint and model, so `decision_provider` and a key are enough; when `S2GATE_DECISION_API_KEY` is empty the key is read from `TYPESAFE_API_KEY`, `GEMINI_API_KEY` or `OPENAI_API_KEY`. The gate sends every provider the same questions and reads every reply in the SystemOne form. `openai` and `typesafe` were checked against live endpoints and measured on SWE-bench Pro; `google` is written from the API reference and has offline tests only.
- **Calibrated per-provider `default_threshold` values** (`0.30` for `vllm_systemone`, `0.50` for `openai` and `typesafe`, `0.60` for `azure_foundry` and `google`) stored on `ProviderSpec` and applied automatically by `OrchestratorConfig` and `SystemOrchestrator` when `escalate_threshold` is omitted.
- `decision_model` may be left out: it defaults to the provider's usual model.
- A busy decision endpoint that sends `Retry-After` is waited for as long as it asks, up to 30 seconds; status 529 is retried.
- `SystemOrchestrator.from_config()` builds the gate and its decision client from the settings, including `timeout_seconds`.
- `on_decision_error` (`"escalate"`, `"accept"`, `"raise"`): what happens to a finished local attempt when the decision model cannot be reached. The default sends it to the cloud model.
- `decision_usd_per_mtok_input`: `decision_usd` is now computed from the decision model's input tokens instead of always being 0.
- `OrchestratorOutcome.system1` and `.system2` carry both attempts.
- Every event of one `run_task` call carries the same `task_id`, which is also on `OrchestratorOutcome.task_id`, so the events of tasks that run at the same time can be told apart.
- `SystemOrchestrator.run_task_sync()` for agent loops that are plain functions.
- `build_context_from_git()` builds the pre-patch source context the benchmark sent with each attempt.
- `DecisionClient` cuts the patch to 16,000 characters and the context to 12,000, as the benchmark did.
- `s2gate doctor --ping` sends one small request to the decision endpoint.
- `rule_escalation()` holds the two rules that escalate without a decision call (unfinished attempt, output-token cap); the gate, the benchmark and the monitor replay all use it.
- The package ships `py.typed`.
- `evals/arm_images.py` builds the SWE-bench task images natively on an ARM machine from the official recipes and checks each one with the reference fix (must pass) and with no fix (must fail). It fetches each upstream repository once and builds from that copy, and `--retry-failed` tries again the tasks whose image did not build. `evals/benchmark_orchestrator.py --image-arch arm64 --only-tasks <file>` runs on the tasks that passed.
- `evals/benchmark_orchestrator.py` takes `--container-cli` (podman or docker) and `--retry-errors`, and saves the source context it sent with each scored attempt as `s1-context.txt`.
- `evals/rescore_attempts.py` scores the saved attempts of a benchmark report again with another decision model.
- `evals/benchmark_orchestrator.py --pro-tasks <folder>` runs SWE-bench Pro V2 tasks instead of SWE-bench Verified. The folder holds V2 task folders (`instruction.md`, `tests/test.sh`); each task runs in the image `<--pro-image-repo>:<task id>` with the repository at `/app`, and a patch is graded by the task's own verifier in a container without network. An image name without a registry host is never pulled.
- `evals/pro_arm_images.py` builds SWE-bench Pro V2 task images natively on an ARM machine, where the public images do not run. It rewrites the V1 recipes that Scale publishes with the text rules of `bdqnghi/swe_benchmark_arm`, adds the steps V2 puts on top, and checks each image without network: the reference patch must pass and the unchanged code must fail. It tries only tasks whose public image has no step without a published recipe, and `report.json` names the others with the reason.
- `evals/rescore_attempts.py --pro-tasks <folder>` reads the task statements of a SWE-bench Pro report.
- **Rules-only mode & pluggable `AttemptScorer`.** `SystemOrchestrator` accepts `decision_client=None` (`decision_provider = "none"` in config) to run with `rule_escalation()` alone (`decided_by="rules_only"`), or any custom `AttemptScorer` / async callable `(goal, attempt) -> float | AttemptScore`.
- `evals/rescore_attempts.py` gains `--with-trajectory` (adds `tokens_out`, step ratio, tool-error counts, and last test run from `s1-session.json`) and `--fails-only` for offline scorer experiments.
- `evals/analyze_pro.py` runs repository-stratified 50/50 dev/holdout splits, per-repo summaries, and threshold calibration against `auto_escalate_only` and `fluency_only`.

### Fixed

- Removed hardcoded `ANTHROPIC_FOUNDRY_BASE_URL` / `AZURE_OPENAI_KEY_PRD` assumptions from `resolve_decision_endpoint()` and `evals/benchmark_orchestrator.py` (which now accepts `--decision-provider`, `--decision-base-url`, `--decision-api-key-env`, `--s2-base`, and `--s2-api-key-env`).
- `evals/benchmark_orchestrator.py` now computes `usd_saved_pct_vs_s2` and `resolved_per_usd` from `total_usd_est` (including `decision_usd_est`), matching the README and `evals/orchestrator.md`, and the saved summaries in `evals/results` are recomputed.
- `.github/workflows/release.yml` now runs `uv sync --locked --extra dev`, `uv run mypy`, and checks that `s2gate/py.typed` is packaged in the wheel, matching CI.

- Network errors from the decision endpoint are retried and raised as `BackendError`; `s2gate route` reports them without a traceback.
- The retry loop no longer pauses after its last failed try.
- `s2gate monitor` counted a task twice when another task started while its cloud attempt was still running. It now counts a task when it ends, and the header says how many are running when more than one is.
- `s2gate route --json` prints plain JSON; long values were wrapped at 80 columns when piped, which broke it.
- The README's development commands work on a fresh clone.
- The unused `tomlkit` dependency is removed.

## 0.5.0 - 2026-12-04

Initial release.
