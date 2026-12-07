<!-- Benchmark figures appear in five places: the opening, "Results", "What it saves", "Where it fits" and "The decision model". The charts are drawn from evals/results/*.json by evals/plot_benchmarks.py. -->

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/s2gate-banner.png" alt="s2gate: System 1, decision gate, System 2" width="100%" />
</p>

# s2gate

**A gate in front of System 2.** Try each coding task on a free local model first; call the cloud model only when the attempt looks wrong.

On 57 SWE-bench Verified tasks, s2gate cut cloud spend by 38.9% to 70.6%, depending on the local model, while keeping 88% of Claude Opus 5.5's solve rate (45 vs 51 tasks). A second preset keeps 98% (50 tasks) and cuts spend by 20.4% to 44.2%. Across a 136-task SWE-bench Pro Python subset, s2gate cut cloud spend by 31.1% to 47.3% (keeping 95%–100% of Opus 5.5's 130 solves), while rules-only gating (`decision_provider = "none"`) is also built in for workloads that need no decision endpoint.

## The name

Psychology describes two ways the brain reaches an answer, a picture made popular by Daniel Kahneman's *Thinking, Fast and Slow*:

- **System 1** is fast, automatic and cheap. It handles most of what you do, from reading a word to driving a familiar road.
- **System 2** is slow, deliberate and costly. The brain calls on it only when the quick answer is not good enough, as when you multiply 17 by 24.

s2gate gives a coding agent the same economy. System 1 is a local model that costs nothing per task. System 2 is a frontier cloud model billed by the token. The gate is a small decision model that looks at System 1's attempt and decides whether it is good enough or whether System 2 should take over.

The rest of this page says "local model" and "cloud model".

## How it works

1. The local model attempts the task while an optional live guard tracks output tokens, wall-clock time, steps, and repeated actions, aborting runaway attempts early instead of waiting until they finish.
2. Cheap `$0` gates run first: incomplete attempts and cap violations escalate automatically, and optional local verification commands (`pytest`, `ruff`, `mypy`) fail fast with stderr captured for System 2.
3. For patches that pass checks (or when no checks are configured), a small decision model (or rules-only mode) decides whether to keep the local patch or escalate to System 2 with diagnostics.

```mermaid
flowchart LR
    T["Coding task"] --> L["Local model + live guard (tokens / time / steps)"]
    L -->|"Aborted or unfinished"| C["Cloud model (+ handoff summary)"]
    L -->|"Submitted"| V{"Local checks pass? (optional)"}
    V -->|"No"| C
    V -->|"Yes"| D{"Decision model: likely to fail?"}
    D -->|"No"| A["Accept the local patch"]
    D -->|"Yes"| C
```

That is the "saving most" preset. The "solving most" preset also sends an attempt to the cloud model when it ran longer than 4,500 output tokens, because long-winded attempts fail more often.

The decision comes after the attempt because the task text alone says little about how hard a task will be. With Qwen4-35B-A3B-FP8, choosing from the task text solved 40 of 57 tasks, against 40 expected from sending the same number of tasks to the cloud model at random. Choosing after the attempt solved 45, against 39 expected, and all of that gain came from attempts the local model did not finish.

## Results

The agents ran in sandboxes without network access, so a model could not download the fix for its task. The task environments were rebuilt for ARM to run on the same NVIDIA DGX Spark as the local models; 57 of the 60 sampled tasks could be rebuilt and checked.

On Qwen4-35B-A3B-FP8 the score added no solves beyond sending unfinished attempts to the cloud model (45 of 57 either way); on Inkling-2-Mini it added 4 (45 against 41).

### Qwen4-35B-A3B-FP8 + Claude Opus 5.5

57 SWE-bench Verified tasks. Local model: Qwen4-35B-A3B-FP8. Cloud model: Claude Opus 5.5.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-pareto-qwen4.png" alt="Cloud spend against solve rate for Qwen4-35B-A3B-FP8 and Claude Opus 5.5 on 57 SWE-bench Verified tasks" width="100%" />
</p>

| Setup | Solved | Cloud cost | Saved |
| :--- | ---: | ---: | ---: |
| Local model alone | 30/57 | $0.00 | 100% |
| **s2gate, saving most** | **45/57** | **$6.20** | **38.9%** |
| s2gate, token cap only\* | 50/57 | $7.66 | 24.6% |
| **s2gate, solving most** | **50/57** | **$8.09** | **20.4%** |
| Claude Opus 5.5 alone | 51/57 | $10.16 | – |

\* Escalates on the 4,500-token cap alone, with no decision model (`decision_provider = "none"` or `SystemOrchestrator(max_system1_output_tokens=4500)`). It was measured in the benchmark and is now built into the package as rules-only mode.

Cloud cost includes the decision model. Both presets were fixed on an earlier run and not retuned for this one. "Saving most" solved 22 of 28 with 30.2% saved on the first half of the tasks, and 23 of 29 with 49.8% saved on the held-out half.

Method, statistics and per-task records: [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [raw results](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-qwen4-offline60-pooled.json)

### Inkling-2-Mini + Claude Opus 5.5

57 SWE-bench Verified tasks. Local model: Inkling-2-Mini. Cloud model: Claude Opus 5.5.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-pareto-inkling.png" alt="Cloud spend against solve rate for Inkling-2-Mini and Claude Opus 5.5 on 57 SWE-bench Verified tasks" width="100%" />
</p>

| Setup | Solved | Cloud cost | Saved |
| :--- | ---: | ---: | ---: |
| Local model alone | 38/57 | $0.00 | 100% |
| **s2gate, saving most** | **45/57** | **$2.98** | **70.6%** |
| s2gate, token cap only\* | 48/57 | $4.84 | 52.4% |
| **s2gate, solving most** | **50/57** | **$5.67** | **44.2%** |
| Claude Opus 5.5 alone | 51/57 | $10.16 | – |

Cloud cost includes the decision model. "Saving most" solved 21 of 28 with 84.7% saved on the first half of the tasks, and 24 of 29 with 53.2% saved on the held-out half.

Method, statistics and per-task records: [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [raw results](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-inkling-offline60-pooled.json)

### SWE-bench Pro Python subset (`n = 136`, 3 repos) + Claude Opus 5.5

To test on newer, multi-file tasks without network access, we rebuilt and validated 136 Python tasks from SWE-bench Pro V2 (`31 ansible`, `45 openlibrary`, `60 qutebrowser`) natively on ARM ([pro_arm_images.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/pro_arm_images.py)). Local models kept 50 steps and 7.5 minutes while Claude Opus 5.5 ran with Pro's 250 steps and 50 minutes (`$60.79` alone, `130/136`). Only 7 of 112 finished Qwen4 attempts and 13 of 116 finished Inkling attempts failed tests, concentrated in `openlibrary`.

| Setup | Qwen4 Solved / Cloud USD (Saved) | Inkling Solved / Cloud USD (Saved) |
| :--- | ---: | ---: |
| Local model alone | `105/136` · `$0.00` (100%) | `103/136` · `$0.00` (100%) |
| Unfinished attempts only (rules) | `124/136` · `$25.32` (58.3%) | `119/136` · `$22.23` (63.4%) |
| **`s2gate`, `vllm-sr/d3 @ 0.30`\*** | **`128/136` · `$33.87` (44.3%)** | **`123/136` · `$32.05` (47.3%)** |
| **`s2gate`, `gpt-6-luna @ 0.50`\*** | **`128/136` · `$40.08` (34.1%)** | **`125/136` · `$40.20` (33.9%)** |
| **`s2gate`, `jev-latest @ 0.50`\*** | **`128/136` · `$39.84` (34.5%)** | **`124/136` · `$38.70` (36.3%)** |
| **`s2gate`, `decision-1 @ 0.60`** | **`130/136` · `$41.90` (31.1%)** | **`122/136` · `$37.94` (37.6%)** |
| Token cap only (`tokens_out > 4500`, rules) | `128/136` · `$48.92` (19.5%) | `130/136` · `$45.75` (24.7%) |
| `Decision-1` solving most (`cap 4500 + 0.55`) | `130/136` · `$55.69` (8.4%) | `130/136` · `$51.92` (14.6%) |
| Claude Opus 5.5 alone | `130/136` · `$60.79` (–) | `130/136` · `$60.79` (–) |

\* Scored offline on the exact saved Pro attempts using each provider's calibrated default threshold ([Qwen4 report](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-qwen4-pro136.json) · [Inkling report](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-inkling-pro136.json)). Keep in mind when comparing to Verified: the 136 Pro tasks are the three Python repos whose images built cleanly from V1 recipes, and Opus's 5× step budget raises both its ceiling (`95.6%`) and the share of rescues caught by unfinished-attempt escalation.

## What it saves

In the benchmark a task cost about $0.18 with Claude Opus 5.5 alone, about $0.11 with s2gate on Qwen4-35B-A3B-FP8 and about $0.05 on Inkling-2-Mini. The chart scales the measured token counts to 1,000 tasks at other price tiers. Only the Opus 5.5 tier was measured; the other tiers are projections at December 2026 list prices.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-savings-uncached.png" alt="Projected cloud spend per 1,000 tasks at uncached list prices, with and without s2gate" width="100%" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-savings-cached.png" alt="Projected cloud spend per 1,000 tasks with 80% prompt caching, with and without s2gate" width="100%" />
</p>

## Where it fits

- **Batch jobs, CI and other high-volume runs**, where the size of the cloud bill matters more than the time each task takes.
- **Speed depends on the local model.** In the benchmark on an NVIDIA DGX Spark, Inkling-2-Mini took 165 s per task on average (173 s routed through s2gate) and Qwen4-35B-A3B-FP8 took 277 s (298 s routed), against 32 s for Claude Opus 5.5 alone. A faster local model shortens this.
- **You need a machine that can serve the local model.** The benchmark used a single DGX Spark.

## The decision model

The decision model is a small model that answers structured questions with probabilities instead of text. s2gate uses it to estimate one thing about each finished attempt: the probability that the patch fails the project's tests. If that probability is at or above the threshold, the task goes to the cloud model.

| Backend | `decision_provider` | `decision_model` | Default threshold | Live status & Cost |
| :--- | :--- | :--- | ---: | :--- |
| [Decision-1](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/) on Azure AI Foundry | `azure_foundry` | `decision-1` | `0.60` | Verified & benchmarked · `$0.042/MTok` input |
| Self-hosted [`vllm-sr/d3`](https://recipes.vllm.ai/vllm-sr/d3) | `vllm_systemone` | `vllm-sr/d3` | `0.30` | Verified & benchmarked · `$0.00` API cost |
| [Jev](https://github.com/typesafe-docs/typesafeai) on TypeSafe AI | `typesafe` | `jev-latest` | `0.50` | Verified & benchmarked (Pro) · `$0.042/MTok` input |
| [GPT-6 Luna](https://developers.openai.com/api/docs/guides/decisions) on OpenAI's Decisions API | `openai` | `gpt-6-luna` | `0.50` | Verified & benchmarked · `$0.10/MTok` input |
| [Gemini Decision 1](https://aistudio.google.com/docs/decisions-api) on the Gemini API | `google` | `gemini-decision-1` | `0.60` | Unverified live (API reference only) · `$0.10/MTok` input |
| Rules-only (unfinished + token cap, no model call) | `none` | – | – | Built in · `$0.00` |

In the benchmark the decision model added under 0.3% to the cloud spend.

Each decision model produces probabilities on a different scale (`vllm-sr/d3` averages lower than `decision-1`), so `s2gate` applies the provider's calibrated default threshold above whenever `escalate_threshold` is omitted. On both Verified and Pro, AUROC confidence intervals across the measured models overlap, and `tokens_out` plus unfinished-attempt rules carry a large share of the gain; check the threshold on your own tasks ([details](evals/orchestrator.md#the-decision-model)).

## What you need

- **A local coding model** served on your machine, and an agent loop that runs it. The benchmark tested Qwen4-35B-A3B-FP8 and Inkling-2-Mini with mini-swe-agent.
- **An API key for the cloud model**, used by the same agent loop.
- **A decision endpoint (optional):** any backend in [the table above](#the-decision-model), hosted or self-hosted, or `decision_provider = "none"` for rules-only mode (`SystemOrchestrator(max_system1_output_tokens=4500)`). You can also plug in any custom `AttemptScorer` or async scorer callable `(goal, attempt) -> float | AttemptScore`.
- Python 3.11 or newer.

s2gate is the gate, not the agent. It decides which model's patch to keep and when to call the cloud model. You supply the two functions that run your agent on each model.

## Quickstart

```bash
pip install s2gate           # or: uv add s2gate
s2gate config init           # writes ~/.s2gate/config.toml
s2gate doctor                # shows the settings in effect and what is missing
```

The starter config is the "saving most" preset. The other preset is two lines away:

```toml
[orchestrator]
decision_provider = "vllm_systemone"  # or "azure_foundry", "typesafe", "openai", "google", "none" (rules-only)
decision_base_url = "http://127.0.0.1:8012/v1"
decision_model = "vllm-sr/d3"         # or "decision-1" on Azure AI Foundry

# "Saving most" (per-provider defaults apply automatically if omitted: 0.30 d3, 0.50 luna/jev, 0.60 decision-1)
escalate_threshold = 0.30
max_system1_output_tokens = 0         # 0 = no output-token cap

# "Solving most" preset: also escalate attempts longer than 4,500 output tokens.
# escalate_threshold = 0.30           # or 0.55 for Decision-1
# max_system1_output_tokens = 4500
```

For Azure AI Foundry, set `decision_base_url` to your resource and put the key in the environment variable named by `decision_api_key_env` (`S2GATE_DECISION_API_KEY` unless you change it). `typesafe`, `google` and `openai` need only `decision_provider` and a key: leave out the URL and the model, and if that variable is empty s2gate reads the provider's own (`TYPESAFE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`). `s2gate doctor --ping` sends one small request to check the endpoint answers.

Then wrap your agent:

```python
import asyncio

from s2gate import AgentAttempt, SystemOrchestrator

gate = SystemOrchestrator.from_config()  # reads ~/.s2gate/config.toml


async def run_local() -> AgentAttempt:
    # Run your agent on the local model and report what it produced.
    return AgentAttempt(diff="...", steps=12, tokens_out=1800)


async def run_cloud(verdict) -> AgentAttempt:
    # Called only when the gate opens. `verdict.reason` says why.
    return AgentAttempt(diff="...", usd=0.35)


async def main() -> None:
    outcome = await gate.run_task(
        goal="Fix off-by-one pagination slice",
        run_system1=run_local,
        run_system2=run_cloud,
    )
    print(outcome.selected_system, outcome.escalated, outcome.system2_usd)


asyncio.run(main())
```

`run_task` returns which model's patch was kept (`selected_system`), whether the cloud model was called (`escalated`), the patch itself (`final_diff`) and both attempts (`system1`, `system2`).

- **Say when the local attempt did not finish.** Return `AgentAttempt(completed=False)` when your agent stopped without submitting (step limit, timeout, crash). Such attempts, and attempts with an empty patch, go to the cloud model without a decision call.
- **Give the decision model the source, as the benchmark did.** `AgentAttempt(context=build_context_from_git(diff, repo_dir))` adds the code around the changed lines as it was before the patch. The benchmark scored every attempt with this context and with `steps`.
- **If the decision model cannot be reached,** the task goes to the cloud model. Set `on_decision_error` to `"accept"` or `"raise"` to change that.
- **If the cloud attempt comes back without a patch,** `run_task` raises `EmptyCloudAttemptError`. The error carries both attempts and the verdict (`system1`, `system2`, `post_eval`), so you can still read what the cloud attempt cost, or use the local patch.
- **Agent loop not async?** `gate.run_task_sync(...)` takes plain functions.

**`s2gate route`.** `s2gate route "<task>"` asks the decision model about a task before any attempt. It is the weaker signal; the flow above scores the finished attempt.

**`s2gate monitor`.** Watch routing decisions in a live terminal view by passing `on_event=JsonlEventSink("events.jsonl")` to `SystemOrchestrator.from_config` and running `s2gate monitor events.jsonl`, or replay a saved benchmark with `s2gate monitor --replay evals/results/orchestrator-qwen4-offline60-pooled.json`.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/monitor.gif" alt="s2gate monitor terminal view showing System 1, decision gate, and System 2 routing" width="100%" />
</p>

## Execution-backed checks & live abort

Because single-pass decision models judging static patches score `~0.50–0.70` AUROC across Verified and Pro (`0.703` Ver / `0.643` Pro on `GPT-6 Luna` with `post_patch` context), `s2gate` puts `$0` deterministic execution and mid-run budget enforcement in front of the decision call:

### 1. Local verification gate (`CommandVerifier`)

Run tests, linters, or typecheckers (`verify_commands = ["pytest -q", "ruff check ."]`) before querying the decision model. Any failing check escalates immediately with `decided_by = "check_failed"` and packs exact stdout/stderr into `verdict.handoff_summary()` for System 2. Set `on_checks_pass = "accept"` to keep green patches without a decision call, or leave `"continue"` (the default) to catch under-tested patches at the decision gate.

```python
from s2gate import CommandVerifier, DecisionClient, SystemOrchestrator

verifier = CommandVerifier.for_git_patch(repo_dir, ["pytest -q", "ruff check ."])
gate = SystemOrchestrator(
    DecisionClient(provider="vllm_systemone"),
    verifier=verifier,
    on_checks_pass="continue",  # or "accept" to trust passing checks directly
)
```

### 2. Live mid-run abort & `TokenCapProxy`

Waiting for a local model to generate `8,000+` tokens before escalating wastes GPU time. On the 136 SWE-bench Pro Python trajectories, replaying `System1Guard` mid-run (`evals/analyze_abort.py`, `0` missing sessions) cuts total local GPU runtime substantially while keeping solve rates intact:

| Abort rule (replayed on Pro `n = 136`) | Qwen4 Solved / Cloud USD (Saved) | Qwen4 GPU time saved | Inkling Solved / Cloud USD (Saved) | Inkling GPU time saved |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (wait to finish, unfinished only) | `124/136` · `$25.32` (58.3%) | `549.8 min` (`0%`) | `119/136` · `$22.23` (63.4%) | `479.1 min` (`0%`) |
| **Live abort `max_output_tokens = 4500`** | **`128/136` · `$48.92` (19.5%)** | **`366.9 min` (`-33.3%`)** | **`130/136` · `$45.75` (24.7%)** | **`311.2 min` (`-35.0%`)** |
| **Live abort `max_seconds = 180`** | **`128/136` · `$47.88` (21.2%)** | **`329.7 min` (`-40.0%`)** | **`127/136` · `$40.33` (33.7%)** | **`316.2 min` (`-34.0%`)** |
| **Live abort `max_seconds = 240`** | **`128/136` · `$40.54` (33.3%)** | **`398.4 min` (`-27.5%`)** | `122/136` · `$33.30` (45.2%) | `366.2 min` (`-23.6%`) |

Use `System1Guard` directly inside `async def run_local(guard)` (or wrap any OpenAI-compatible agent loop with `TokenCapProxy(upstream_base_url, guard=guard)` / `s2gate run --s1-upstream` to meter streaming & non-streaming `/chat/completions`, `/completions`, and `/responses` calls and terminate runaway turns with a non-retryable HTTP `400`).

### 3. CLI runner, gate check & calibration

```bash
# Score an existing patch (working tree or diff file) with checks + gate (exits 0=accept, 2=escalate)
s2gate judge --goal "Fix off-by-one bug" --verify "pytest -q" --verify "ruff check ."

# Run external S1/S2 commands in isolated git worktrees with live proxy metering & clean S2 handoff
s2gate run \
  --goal "Fix off-by-one bug" \
  --s1-cmd 'my-local-agent --goal-file {goal_file}' \
  --s2-cmd 'my-cloud-agent --goal-file {goal_file}' \
  --s1-upstream http://127.0.0.1:8011/v1 \
  --max-tokens 4500 --max-seconds 180 \
  --risk-mode score5 --context-mode post_patch --max-context-chars 45000 --split-large-diffs \
  --verify "pytest -q" --apply

# Sweep risk modes (auto picks best among p_fails / score5 / blend / hybrid), thresholds & caps
s2gate calibrate evals/results/orchestrator-inkling-pro136.json --rescore evals/results/rescore-pro-d3.json --risk-mode auto
```

### 4. Decision-model optimizations (zero extra or targeted calls)

Beyond static single-call `p_fails`, `s2gate` adds four empirically tested decision-model modes (benchmark summary in [evals/results/decision-opt-summary.json](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/decision-opt-summary.json)):

- **Alternate risk modes at `$0` extra decision calls (`risk_mode`):** Read `score5` (`1 - score/4`), `blend`, or `hybrid` (mixing `tokens_out`) from the frozen `score_attempt` response without changing its prompt. On `orchestrator-inkling-pro136` with `vllm-sr/d3` at `95%` recall (`127/130` solved), `score5` cuts cloud spend to `$39.89` (**34.4%** saved) vs `$46.76` (**23.1%** saved) for `p_fails`. Run `s2gate calibrate --risk-mode auto` to pick the best mode for your saved runs.
- **Per-file untruncated overflow scoring (`split_large_diffs = true` / `score_attempt_by_file`):** Multi-file patches larger than `max_diff_chars` or `max_context_chars` can be scored file-by-file and aggregated (`max` or `mean`), improving AUROC on truncated Pro diffs (`Jev` `score5` `0.409 -> 0.600`; `d3` `score5` `0.538 -> 0.622`).
- **3-zone local retry & swap-debiased pairwise comparison (`retry_threshold`, `retry_on_failure`, `compare_attempts`):** Route ambiguous mid-band attempts `[retry_threshold, escalate_threshold)` or failed local attempts to `run_system1_retry`, then compare both candidates across swapped `(A, B)` and `(B, A)` prompt orders to cancel position bias and catch `both_bad` failures (`pairwise_escalate`).
- **Mid-run semantic progress guard (`score_progress`, `System1Guard.check_progress`):** Check partial trajectories at a checkpoint (e.g. step 10) and abort early (`decided_by = "semantic_abort"`). Recommended for hosted `Jev` (`0.734` AUROC vs `0.457` step-10 token count); keep off for `vllm-sr/d3`, where the step-10 progress signal was weak (`0.510–0.588` AUROC).
- **Configurable context windows & code modes (`context_mode`, `max_diff_chars`, `max_context_chars`):** Across `7,358` live calls on `Jev`, `Decision-1`, and `GPT-6 Luna` ([evals/results/context-scaling-summary.json](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/context-scaling-summary.json)), blanket context dumps (matched repo tests, transcripts, or `155k`-char kitchen sink) **hurt** `p_fails` (`Pro` dropped to `0.472–0.539`), while keeping context clean via `context_mode = "post_patch"` (`build_post_patch_context_from_sources`) or `"full_file"` (`build_full_file_context_from_sources`) with higher `max_context_chars` (`40,000–68,000`) modestly lifted Pro savings (`Jev` `37.3% -> 44.6%`, `Decision-1` `32.7% -> 40.6%`, `Luna` `26.7% -> 43.5%` on Inkling).

### 5. Concurrent batches with cloud spend cap & checkpoint resume

```python
from s2gate import BatchTask

batch = await gate.run_batch(
    [BatchTask(task_id=t.id, goal=t.goal, run_system1=t.s1, run_system2=t.s2) for t in work],
    concurrency=4,
    max_cloud_usd=10.0,            # hard cap on S2 + decision spend
    on_budget_exceeded="keep_local",  # or "stop"
    checkpoint_path="runs/batch-ckpt.jsonl",
)
print(batch.completed, batch.kept_local, batch.aborted_early, batch.total_usd)
```

**Repository configs.** A repository can carry its own `.s2gate.toml`. It is read only when you have listed the repository under `trusted_workspaces` in your own config (`trusted_workspaces = ["/path/to/repository"]`, above the `[orchestrator]` table). In any other repository the file is ignored, so a repository you cloned cannot change where your key goes, what commands `verify_commands` runs, or when the cloud model is called; `s2gate doctor` says when a file was left out. The `s2gate` commands look for the file in the current folder; in Python it is looked for only when you call `load_config(workspace=...)`.

## Development

```bash
uv sync --locked --extra dev   # installs ruff, mypy and pytest
uv run ruff check src tests evals
uv run mypy
uv run pytest -q
uv run --with matplotlib python evals/plot_benchmarks.py   # redraws the charts from evals/results
```

- Package: [orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/orchestrator.py) · [verify.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/verify.py) · [guard.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/guard.py) · [proxy.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/proxy.py) · [batch.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/batch.py) · [runner.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/runner.py) · [calibrate.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/calibrate.py) · [backends/decision.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/backends/decision.py) · [diff_context.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/diff_context.py) · [config.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/config.py) · [monitor.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/monitor.py) · [cli.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/cli.py)
- Changes: [CHANGELOG.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/CHANGELOG.md) · contributing: [CONTRIBUTING.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/CONTRIBUTING.md)
- Benchmarks: [evals/README.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/README.md) · [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [evals/benchmark_orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/benchmark_orchestrator.py)

## License

MIT. See [LICENSE](https://github.com/EmanueleMeazzo/s2gate/blob/main/LICENSE).
