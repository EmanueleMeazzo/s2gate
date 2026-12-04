<!-- Benchmark figures appear in five places: the opening, "Results", "What it saves", "Where it fits" and "The decision model". The charts are drawn from evals/results/*.json by evals/plot_benchmarks.py. -->

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/s2gate-banner.png" alt="s2gate: System 1, decision gate, System 2" width="100%" />
</p>

# s2gate

**A gate in front of System 2.** Try each coding task on a free local model first; call the cloud model only when the attempt looks wrong.

On 60 SWE-bench Verified tasks, s2gate cut cloud spend by 53.7% while keeping 96% of Claude Opus 5.5's solve rate (51 vs 53 tasks, $4.70 vs $10.16). A second preset keeps 98% (52 tasks) and cuts spend by 26.1%.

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

The decision comes after the attempt because the task text alone says little about how hard a task will be. Choosing from the task text solved 48 of 60 tasks, against 46 expected from sending the same number of tasks to the cloud model at random. Choosing from the finished attempt solved 51, against 44 expected.

## Results

### Qwen4-35B-A3B-FP8 + Claude Opus 5.5

60 SWE-bench Verified tasks. Local model: Qwen4-35B-A3B-FP8. Cloud model: Claude Opus 5.5.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-pareto-qwen4.png" alt="Cloud spend against solve rate for Qwen4-35B-A3B-FP8 and Claude Opus 5.5 on 60 SWE-bench Verified tasks" width="100%" />
</p>

| Setup | Solved | Cloud cost | Saved |
| :--- | ---: | ---: | ---: |
| Local model alone | 39/60 | $0.00 | 100% |
| **s2gate, saving most** | **51/60** | **$4.70** | **53.7%** |
| s2gate, token cap only\* | 52/60 | $6.91 | 31.9% |
| **s2gate, solving most** | **52/60** | **$7.51** | **26.1%** |
| Claude Opus 5.5 alone | 53/60 | $10.16 | – |

\* Escalates on the 4,500-token cap alone, with no decision model. It was measured in the benchmark and is not a policy the package ships.

Cloud cost includes the decision model. The 0.60 threshold of "saving most" was chosen from a sweep on Inkling-2-Mini and held on Qwen4-35B-A3B-FP8 without retuning: 24 of 30 solved with 46.9% saved on the first 30 tasks, and 27 of 30 with 61.2% saved on the 30 held-out tasks.

Method, statistics and per-task records: [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [raw results](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-qwen4-verified60-pooled.json)

### Inkling-2-Mini + Claude Opus 5.5

60 SWE-bench Verified tasks. Local model: Inkling-2-Mini. Cloud model: Claude Opus 5.5.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-pareto-inkling.png" alt="Cloud spend against solve rate for Inkling-2-Mini and Claude Opus 5.5 on 60 SWE-bench Verified tasks" width="100%" />
</p>

| Setup | Solved | Cloud cost | Saved |
| :--- | ---: | ---: | ---: |
| Local model alone | 36/60 | $0.00 | 100% |
| **s2gate, saving most** | **49/60** | **$5.13** | **49.5%** |
| s2gate, token cap only\* | 50/60 | $6.65 | 34.5% |
| **s2gate, solving most** | **51/60** | **$7.44** | **26.8%** |
| Claude Opus 5.5 alone | 53/60 | $10.16 | – |

Cloud cost includes the decision model. The 0.60 threshold of "saving most" was chosen from a sweep of thresholds, and the result holds on both halves of the benchmark: 21 of 30 solved with 52% saved on the first 30 tasks, and 28 of 30 with 47% saved on the 30 held-out tasks.

Method, statistics and per-task records: [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [raw results](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/results/orchestrator-verified60-pooled.json)

## What it saves

In the benchmark a task cost about $0.17 with Claude Opus 5.5 alone, about $0.08 with s2gate on Qwen4-35B-A3B-FP8 and about $0.09 on Inkling-2-Mini. The chart scales the measured token counts to 1,000 tasks at other price tiers. Only the Opus 5.5 tier was measured; the other tiers are projections at December 2026 list prices.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-savings-uncached.png" alt="Projected cloud spend per 1,000 tasks at uncached list prices, with and without s2gate" width="100%" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/benchmark-savings-cached.png" alt="Projected cloud spend per 1,000 tasks with 80% prompt caching, with and without s2gate" width="100%" />
</p>

## Where it fits

- **Batch jobs, CI and other high-volume runs**, where the size of the cloud bill matters more than the time each task takes.
- **Speed depends on the local model.** In the benchmark on an NVIDIA DGX Spark, Inkling-2-Mini took 143 s per task on average (170 s routed through s2gate) and Qwen4-35B-A3B-FP8 took 245 s (273 s routed), against 52 s for Claude Opus 5.5 alone. A faster local model shortens this.
- **You need a machine that can serve the local model.** The benchmark used a single DGX Spark.

## The decision model

The decision model is a small model that answers structured questions with probabilities instead of text. s2gate uses it to estimate one thing about each finished attempt: the probability that the patch fails the project's tests. If that probability is at or above the threshold, the task goes to the cloud model.

| Backend | `decision_provider` | `decision_model` | Cost |
| :--- | :--- | :--- | :--- |
| [Decision-1](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/) on Azure AI Foundry (used in the benchmark) | `azure_foundry` | `decision-1` | $0.042 per million input tokens: $0.0061–$0.0065 for the 60 tasks, about $0.10–$0.11 per 1,000 tasks |
| Self-hosted [`vllm-sr/d3`](https://recipes.vllm.ai/vllm-sr/d3) | `vllm_systemone` | `vllm-sr/d3` | No API cost |

In the benchmark the decision model added under 0.3% to the cloud spend.

## What you need

- **A local coding model** served on your machine, and an agent loop that runs it. The benchmark tested Qwen4-35B-A3B-FP8 and Inkling-2-Mini with mini-swe-agent.
- **An API key for the cloud model**, used by the same agent loop.
- **A decision endpoint**: [Decision-1](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/) on Azure AI Foundry, or a self-hosted [`vllm-sr/d3`](https://recipes.vllm.ai/vllm-sr/d3) server.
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
policy = "cascade"
decision_provider = "vllm_systemone"  # or "azure_foundry"
decision_base_url = "http://127.0.0.1:8012/v1"
decision_model = "vllm-sr/d3"         # or "decision-1" on Azure AI Foundry

# "Saving most"
escalate_threshold = 0.60
max_system1_output_tokens = 0         # 0 = no output-token cap

# "Solving most"
# escalate_threshold = 0.55
# max_system1_output_tokens = 4500
```

For Azure AI Foundry, set `decision_base_url` to your resource and put the key in the environment variable named by `decision_api_key_env`.

Then wrap your agent:

```python
import asyncio

from s2gate import AgentAttempt, DecisionClient, SystemOrchestrator, load_config
from s2gate.config import resolve_decision_endpoint

settings = load_config().orchestrator
base_url, api_key = resolve_decision_endpoint(settings)

gate = SystemOrchestrator(
    DecisionClient(
        provider=settings.decision_provider,
        base_url=base_url,
        model=settings.decision_model,
        api_key=api_key,
    ),
    policy=settings.policy,
    escalate_threshold=settings.escalate_threshold,
    max_system1_output_tokens=settings.max_system1_output_tokens,
)


async def run_local() -> AgentAttempt:
    # Run your agent on the local model and report what it produced.
    return AgentAttempt(diff="...", exit_status="Submitted", tokens_out=1800)


async def run_cloud(verdict) -> AgentAttempt:
    # Called only when the gate opens. `verdict.reason` says why.
    return AgentAttempt(diff="...", exit_status="Submitted", usd=0.35)


async def main() -> None:
    outcome = await gate.run_task(
        goal="Fix off-by-one pagination slice",
        run_system1=run_local,
        run_system2=run_cloud,
    )
    print(outcome.selected_system, outcome.escalated, outcome.system2_usd)


asyncio.run(main())
```

`run_task` returns which model's patch was kept (`selected_system`), whether the cloud model was called (`escalated`) and the patch itself (`final_diff`).

**`s2gate route`.** `uv run s2gate route "<task>"` asks the decision model about a task before any attempt. It is the weaker signal; the flow above scores the finished attempt.

**`s2gate monitor`.** Watch routing decisions in a live terminal view by passing `on_event=JsonlEventSink("events.jsonl")` to `SystemOrchestrator` and running `uv run s2gate monitor events.jsonl`, or replay a saved benchmark with `uv run s2gate monitor --replay evals/results/orchestrator-qwen4-verified60-pooled.json`.

<p align="center">
  <img src="https://raw.githubusercontent.com/EmanueleMeazzo/s2gate/main/assets/monitor.gif" alt="s2gate monitor terminal view showing System 1, decision gate, and System 2 routing" width="100%" />
</p>

**Repository configs.** A repository can carry its own `.s2gate.toml`. If it points the decision endpoint somewhere else, it does not get your API key unless you have listed the repository under `trusted_workspaces` in your own config.

## Development

```bash
uv run --frozen ruff check src tests evals
uv run --frozen pytest -q
uv run --with matplotlib python evals/plot_benchmarks.py   # redraws the charts from evals/results
```

- Package: [orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/orchestrator.py) · [backends/decision.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/backends/decision.py) · [config.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/config.py) · [monitor.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/monitor.py) · [cli.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/src/s2gate/cli.py)
- Benchmarks: [evals/README.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/README.md) · [evals/orchestrator.md](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/orchestrator.md) · [evals/benchmark_orchestrator.py](https://github.com/EmanueleMeazzo/s2gate/blob/main/evals/benchmark_orchestrator.py)

## License

MIT. See [LICENSE](https://github.com/EmanueleMeazzo/s2gate/blob/main/LICENSE).
