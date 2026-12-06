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

1. The local model attempts the task. This adds nothing to the cloud bill.
2. A small decision model reads the task and the patch and predicts whether the patch will fail the project's tests.
3. A patch it trusts is accepted. Any other patch, and any attempt the local model did not finish, goes to the cloud model.

```mermaid
flowchart LR
    T["Coding task"] --> L["Local model attempts it"]
    L --> F{"Attempt finished?"}
    F -->|"No"| C["Cloud model"]
    F -->|"Yes"| D{"Decision model: likely to fail?"}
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

**Repository configs.** A repository can carry its own `.s2gate.toml`. It is read only when you have listed the repository under `trusted_workspaces` in your own config (`trusted_workspaces = ["/path/to/repository"]`, above the `[orchestrator]` table). In any other repository the file is ignored, so a repository you cloned cannot change where your key goes or when the cloud model is called; `s2gate doctor` says when a file was left out. The `s2gate` commands look for the file in the current folder; in Python it is looked for only when you call `load_config(workspace=...)`.

## Development

```bash
uv sync --locked --extra dev   # installs ruff, mypy and pytest
uv run ruff check src tests evals
uv run mypy
uv run pytest -q
uv run --with matplotlib python evals/plot_benchmarks.py   # redraws the charts from evals/results
```

- Package: [orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/orchestrator.py) · [backends/decision.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/backends/decision.py) · [diff_context.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/diff_context.py) · [config.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/config.py) · [monitor.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/monitor.py) · [cli.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/cli.py)
- Changes: [CHANGELOG.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/CHANGELOG.md) · contributing: [CONTRIBUTING.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/CONTRIBUTING.md)
- Benchmarks: [evals/README.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/README.md) · [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [evals/benchmark_orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/benchmark_orchestrator.py)

## License

MIT. See [LICENSE](https://github.com/EmanueleMeazzo/s2gate/blob/main/LICENSE).
