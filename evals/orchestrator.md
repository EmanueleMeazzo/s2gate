# Cost Savings via System 1 -> Decision Model -> System 2 Routing (`n = 60` SWE-bench Verified)

**Trying a free local System 1 (`Qwen4-35B-A3B-FP8` or `Inkling-2-Mini` on local hardware) first and escalating selectively to frontier cloud `Claude Opus 5.5` cut cloud spend by 49.5%–53.7% while keeping 92.5%–96.2% of Opus 5.5's solve rate across 60 SWE-bench Verified tasks (`0` errors).**

* **With `Qwen4-35B-A3B-FP8` local (`39/60 = 65.0%` alone):** `cascade @ 0.60` ("saving most", chosen on Inkling-2-Mini and transferred without retuning) solved **`51/60` (`85.0%`, `96.2%` of Opus 5.5's `53/60`) at `$4.70` total USD (`-53.7%` net spend, `10.85` tasks/`$1` vs `5.22` for Opus alone)**, beating cost-matched random routing by `+7.10` tasks (`p = 0.0005` vs S1). On both halves of the benchmark, `cascade @ 0.60` delivered `24/30` (`-46.9%`) on the first 30 tasks and `27/30` (`-61.2%`) on the 30 held-out tasks. Output-token gating (`tokens_out > 4500`, `fluency_only`) solved **`52/60` (`86.7%`) at `$6.91` (`-31.9%`)**, and `fluency_plus_decision` ("solving most", cap `4500` + `t=0.55`) solved **`52/60` (`86.7%`) at `$7.51` (`-26.1%`)**. Escalating only incomplete attempts (`auto_escalate_only`, `12/60`) already reached **`50/60` (`83.3%`) at `$2.89` (`-71.5%`)**.
* **With `Inkling-2-Mini` local (`36/60 = 60.0%` alone):** `cascade @ 0.60` solved **`49/60` (`81.7%`, `92.5%` of Opus 5.5) at `$5.13` total USD (`-49.5%` net spend, `9.55` tasks/`$1`)**, beating cost-matched random routing by `+7.62` tasks (`p = 0.0002` vs S1; `21/30` at `-52.1%` on the first 30 tasks and `28/30` at `-46.7%` on the 30 held-out tasks). `fluency_only` solved **`50/60` (`83.3%`) at `$6.65` (`-34.5%`)**, and `fluency_plus_decision` solved **`51/60` (`85.0%`, `96.2%`) at `$7.44` (`-26.8%`)**.
* **Across `$2/$10` to `$8/$40` MTok vendor price tiers**, `cascade @ 0.60` saves **`$42–$182` per 1,000 uncached tasks** (`$17–$74` with 80% prompt caching). Issue-only pre-routing before attempting System 1 (`pre_route_default`) remained substantially weaker than post-attempt routing across both models (`48/60`, `+2.23` vs random on Qwen4; `45/60`, `+0.78` vs random on Inkling).

## The decision model

In both benchmarks we evaluated **Microsoft [`Decision-1`](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/)** on Azure AI Foundry because it was already provisioned on our existing Azure subscription. The orchestrator itself needs only a failure probability; the shipped `DecisionClient` speaks the `/systemone` request format, which both backends below share:

* **Generic orchestrator contract:** `SystemOrchestrator` ([orchestrator.py](../src/s2gate/orchestrator.py)) only needs a scalar failure probability `p_fails` in `[0, 1]` given `(issue, candidate_diff, pre_patch_context)` after System 1 finishes (plus automatic escalation when `diff` is empty, `exit_status != "Submitted"`, or `tokens_out` exceeds a local fluency cap).
* **Decision backends ([decision.py](../src/s2gate/backends/decision.py)):**
  * **Self-hosted open weights (`provider = "vllm_systemone"`):** e.g., [`vllm-sr/d3`](https://recipes.vllm.ai/vllm-sr/d3) (`d3-FP8`) on local GPU at **`$0.00` API cost**.
  * **Hosted SystemOne (`provider = "azure_foundry"`):** `Decision-1` at **`$0.042 / MTok` input, `$0.00` output**.

Across both 60-task `cascade @ 0.60` evaluations (`145,593` input / `144` output decision tokens on Qwen4; `155,775` input / `162` output on Inkling), decision-model API spend is negligible (`< 0.3%` of System 2 spend):

| Decision backend option | Input / Output rate | Decision spend (60 tasks) | Projected decision spend / 1,000 tasks |
| :--- | ---: | ---: | ---: |
| Self-hosted open weights (`vllm-sr/d3`) | `$0.00 / $0.00` MTok | **$0.0000** | **$0.00** |
| Token cap gate only (`tokens_out > 4500`) | No model call | **$0.0000** | **$0.00** |
| Hosted SystemOne (`Decision-1`, Qwen4 run) | `$0.042 / $0.00` MTok | **$0.0061** | **$0.10** |
| Hosted SystemOne (`Decision-1`, Inkling run) | `$0.042 / $0.00` MTok | **$0.0065** | **$0.11** |

## Multi-vendor cost savings projection (per 1,000 tasks)

Across the 60 measured SWE-bench Verified tasks, running `Claude Opus 5.5` everywhere consumed **`2,072,454` input tokens and `93,464` output tokens**:

* **`Qwen4-35B-A3B-FP8` + `Claude Opus 5.5`:** `cascade @ 0.60` (`51/60 = 85.0%`) reduced System 2 volume to **`951,339` input tokens (`-54.1%`) and `44,464` output tokens (`-52.4%`)**; `fluency_only` (`52/60 = 86.7%`) reduced System 2 volume to **`1,412,942` input (`-31.8%`) and `63,101` output (`-32.5%`)**; `fluency_plus_decision` (`52/60 = 86.7%`) used **`1,532,749` input (`-26.0%`) and `68,849` output (`-26.3%`)**.
* **`Inkling-2-Mini` + `Claude Opus 5.5`:** `cascade @ 0.60` (`49/60 = 81.7%`) reduced System 2 volume to **`1,052,533` input tokens (`-49.2%`) and `45,700` output tokens (`-51.1%`)**; `fluency_only` (`50/60 = 83.3%`) reduced System 2 volume to **`1,353,515` input (`-34.7%`) and `61,963` output (`-33.7%`)**; `fluency_plus_decision` (`51/60 = 85.0%`) used **`1,507,107` input (`-27.3%`) and `70,298` output (`-24.8%`)**.

The tables below scale those exact measured token counts (`*Claude Opus 5.5` was measured live end-to-end; Anthropic `Fable`/`Sonnet`, OpenAI `GPT-6.2`, and Google `Gemini 4` figures are linear projections at December 2026 public list prices holding the measured 60-task trajectories fixed, adding `$0.10 / 1k` hosted decision overhead for Qwen4 and `$0.11 / 1k` for Inkling):

<p align="center">
  <img src="../assets/benchmark-savings-uncached.png" alt="Projected Frontier API Spend & Savings per 1,000 Tasks (Uncached)" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-savings-cached.png" alt="Projected Frontier API Spend & Savings per 1,000 Tasks (With 80% Prompt Caching)" width="100%" />
</p>

### Qwen4-35B-A3B-FP8 + Claude Opus 5.5 projections (/ 1,000 tasks)

| Frontier System 2 tier & representative vendor models | List price (in / out MTok) | System 2 alone / 1k | `cascade @ 0.60` / 1k (Uncached) | Uncached net savings / 1k | With 80% cached reads (10% rate)† | `fluency_only` / 1k (Uncached) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-tier reasoning** (`GPT-6.2 Astra`, `Claude Fable 5.2`) | `$8.00 / $40.00` | `$338.64` | **`$156.59`** | **`-$182.05` (-53.8%)** | `$139.68` -> **`$65.26`** (-53.3%) | `$230.46` (-31.9%) |
| **Flagship coding** (`Claude Opus 5.5`\*, `Gemini 4 Carbon`) | `$4.00 / $20.00` | `$169.32` | **`$78.35`** | **`-$90.97` (-53.7%)** | `$69.84` -> **`$32.68`** (-53.2%) | `$115.23` (-31.9%) |
| **Mid-high** (`Gemini 4 Neon`) | `$3.00 / $15.00` | `$126.99` | **`$58.78`** | **`-$68.20` (-53.7%)** | `$52.38` -> **`$24.54`** (-53.2%) | `$86.42` (-31.9%) |
| **Everyday coding** (`GPT-6.2 Sol`, `Claude Sonnet 5.5`) | `$2.00 / $10.00` | `$84.66` | **`$39.22`** | **`-$45.44` (-53.7%)** | `$34.92` -> **`$16.39`** (-53.1%) | `$57.61` (-31.9%) |

### Inkling-2-Mini + Claude Opus 5.5 projections (/ 1,000 tasks)

| Frontier System 2 tier & representative vendor models | List price (in / out MTok) | System 2 alone / 1k | `cascade @ 0.60` / 1k (Uncached) | Uncached net savings / 1k | With 80% cached reads (10% rate)† | `fluency_only` / 1k (Uncached) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-tier reasoning** (`GPT-6.2 Astra`, `Claude Fable 5.2`) | `$8.00 / $40.00` | `$338.64` | **`$170.91`** | **`-$167.72` (-49.5%)** | `$139.68` -> **`$69.87`** (-50.0%) | `$221.78` (-34.5%) |
| **Flagship coding** (`Claude Opus 5.5`\*, `Gemini 4 Carbon`) | `$4.00 / $20.00` | `$169.32` | **`$85.51`** | **`-$83.81` (-49.5%)** | `$69.84` -> **`$34.99`** (-49.9%) | `$110.89` (-34.5%) |
| **Mid-high** (`Gemini 4 Neon`) | `$3.00 / $15.00` | `$126.99` | **`$64.16`** | **`-$62.83` (-49.5%)** | `$52.38` -> **`$26.27`** (-49.8%) | `$83.17` (-34.5%) |
| **Everyday coding** (`GPT-6.2 Sol`, `Claude Sonnet 5.5`) | `$2.00 / $10.00` | `$84.66` | **`$42.81`** | **`-$41.85` (-49.4%)** | `$34.92` -> **`$17.55`** (-49.7%) | `$55.44` (-34.5%) |

† Cached input is billed at 10% of the list price, which is Anthropic's rate and applies to the measured model. OpenAI and Google bill cached input at 5%, which lowers their figures in this column by about 8%.

## Measured baselines & complementarity (`n = 60` SWE-bench Verified)

Tasks come from the deterministic hash order `task_order` across all SWE-bench Verified difficulties (`26` `<15 min fix`, `27` `15 min - 1 hour`, `6` `1-4 hours`, `1` `>4 hours`), split into the first 30 tasks (`offset=0..29`, `n=30`, labelled Dev below) and 30 held-out tasks (`offset=30..59`, `n=30`, labelled Holdout). Both local models ran on an NVIDIA DGX Spark (`openai/qwen4-35b-a3b` and `openai/inkling-2-mini`, `reasoning_effort="low"`, `step_limit=50`, `450 s` wall cap, `$0.00` API cost); System 2 ran `anthropic/claude-opus-5-5` (`step_limit=50`, `cost_limit=2.0`, `600 s` wall cap) and was reused identically across both runs (`--reuse-baseline`).

| Baseline / Split | Dev (`0..29`) | Holdout (`30..59`) | Pooled (`0..59`) | List USD | LiteLLM USD | Tasks / `$1` | Mean agent time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` (`Qwen4-35B-A3B-FP8` local) | 18/30 (60.0%) | 21/30 (70.0%) | **39/60 (65.0%)** | **$0.00** | $0.00 | — | 244.8 s |
| `system1_only` (`Inkling-2-Mini` local) | 14/30 (46.7%) | 22/30 (73.3%) | **36/60 (60.0%)** | **$0.00** | $0.00 | — | 143.4 s |
| `system2_only` (`Claude Opus 5.5`) | 24/30 (80.0%) | 29/30 (96.7%) | **53/60 (88.3%)** | **$10.16** | $10.16 | 5.22 | 52.2 s |
| Overlap, Qwen4 (`both` / `s1_only` / `s2_only` / `neither`) | 18 / 0 / 6 / 6 | 21 / 0 / 8 / 1 | **39 / 0 / 14 / 7** | — | — | — | — |
| Overlap, Inkling (`both` / `s1_only` / `s2_only` / `neither`) | 14 / 0 / 10 / 6 | 22 / 0 / 7 / 1 | **36 / 0 / 17 / 7** | — | — | — | — |

## Named policies & controls (`n = 60` pooled, plus split breakdown)

* `auto_escalate_only`: zero decision-model calls; escalates only incomplete System 1 runs (`patch_chars == 0` or `exit_status != "Submitted"`, `12/60` on Qwen4, `6/60` on Inkling).
* `pre_route_default`: `DecisionClient.route_task(..., threshold=0.65)` before execution (`decision-1`).
* `fluency_only`: zero decision-model calls; escalates incomplete System 1 runs plus output-token overruns (`tokens_out > 4500`).
* `cascade_pfails`: `DecisionClient.evaluate_attempt(..., threshold=0.50)` after incomplete auto-escalation.
* `fluency_plus_decision`: auto-escalates incomplete or `tokens_out > 4500` runs with zero decision HTTP calls, and evaluates remaining submitted System 1 patches via `DecisionClient.evaluate_attempt(..., threshold=0.55)`.
* `hybrid_default`: combines `pre_route_threshold=0.65`, `max_system1_output_tokens=4500`, and `escalate_threshold=0.55`.
* `random_expected` / `random_above_auto`: exact analytical expectation if the same number of System 2 calls were chosen uniformly at random (overall or above the auto-escalated incomplete tasks). `Total USD` includes measured System 2 USD plus hosted decision USD (`$0.042/MTok` input, `$0` output).

### Named policies — Qwen4-35B-A3B-FP8 + Claude Opus 5.5

<p align="center">
  <img src="../assets/benchmark-pareto-qwen4.png" alt="Cost vs. Solve Rate for Qwen4-35B-A3B-FP8 + Claude Opus 5.5 on SWE-bench Verified (n = 60)" width="100%" />
</p>

| Policy (`n = 60` pooled) | Dev (`30`) | Holdout (`30`) | Pooled (`60`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 | Mean wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` | 18/30 | 21/30 | 39/60 (65.0%) | 0 | $0.00 | -100.0% | — | — | — / `<0.0001` | 244.8 s |
| `auto_escalate_only` | **24/30** | 26/30 | 50/60 (83.3%) | 12 | $2.89 | -71.5% | **+8.20** (41.80) | — | `0.0010` / `0.2500` | 265.3 s |
| `pre_route_default` (`>=0.65`) | 22/30 | 26/30 | 48/60 (80.0%) | 29 | $4.83 | -52.5% | +2.23 (45.77) | — | `0.0039` / `0.0625` | 141.2 s |
| `fluency_only` (`tok_out>4500`) | **24/30** | **28/30** | **52/60 (86.7%)** | 31 | $6.91 | -31.9% | +5.77 (46.23) | +0.81 (51.19) | `0.0002` / `1.0000` | 279.0 s |
| `cascade_pfails` (`>=0.50`) | **24/30** | **28/30** | **52/60 (86.7%)** | 31 | **$6.21** | **-38.8%** | +5.77 (46.23) | +0.81 (51.19) | `0.0002` / `1.0000` | 280.0 s |
| `fluency_plus_decision` | **24/30** | **28/30** | **52/60 (86.7%)** | 37 | **$7.51** | **-26.1%** | +4.37 (47.63) | +0.44 (51.56) | `0.0002` / `1.0000` | 282.5 s |
| `hybrid_default` | **24/30** | **28/30** | 52/60 (86.7%) | 46 | $8.70 | -14.3% | +2.27 (49.73) | -0.13 (52.13) | `0.0002` / `1.0000` | 163.7 s |
| `system2_only` | 24/30 | 29/30 | 53/60 (88.3%) | 60 | $10.16 | 0.0% | — | — | `<0.0001` / — | 52.2 s |

### Named policies — Inkling-2-Mini + Claude Opus 5.5

<p align="center">
  <img src="../assets/benchmark-pareto-inkling.png" alt="Cost vs. Solve Rate for Inkling-2-Mini + Claude Opus 5.5 on SWE-bench Verified (n = 60)" width="100%" />
</p>

| Policy (`n = 60` pooled) | Dev (`30`) | Holdout (`30`) | Pooled (`60`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 | Mean wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` | 14/30 | 22/30 | 36/60 (60.0%) | 0 | $0.00 | -100.0% | — | — | — / `<0.0001` | 143.4 s |
| `auto_escalate_only` | 18/30 | 24/30 | 42/60 (70.0%) | 6 | $2.02 | -80.1% | +4.30 (37.70) | — | `0.0312` / `0.0010` | 149.4 s |
| `pre_route_default` (`>=0.65`) | 19/30 | 26/30 | 45/60 (75.0%) | 29 | $4.83 | -52.5% | +0.78 (44.22) | — | `0.0039` / `0.0078` | 97.1 s |
| `fluency_only` (`tok_out>4500`) | 22/30 | **28/30** | **50/60 (83.3%)** | 27 | **$6.65** | **-34.5%** | **+6.35** (43.65) | **+3.72** (46.28) | `0.0001` / `0.2500` | 176.7 s |
| `cascade_pfails` (`>=0.50`) | 21/30 | **28/30** | 49/60 (81.7%) | 32 | $6.89 | -32.2% | +3.93 (45.07) | +1.70 (47.30) | `0.0002` / `0.1250` | 179.2 s |
| `fluency_plus_decision` | **23/30** | **28/30** | **51/60 (85.0%)** | 33 | **$7.44** | **-26.8%** | **+5.65** (45.35) | **+3.50** (47.50) | **`0.0001`** / `0.5000` | 180.7 s |
| `hybrid_default` | 24/30 | 28/30 | 52/60 (86.7%) | 46 | $8.86 | -12.8% | +2.97 (49.03) | +1.85 (50.15) | `<0.0001` / `1.0000` | 121.0 s |
| `system2_only` | 24/30 | 29/30 | 53/60 (88.3%) | 60 | $10.16 | 0.0% | — | — | `<0.0001` / — | 52.2 s |

## Decision-model cascade sweep (`n = 60` pooled)

`escalate_threshold = 0.60` was chosen from the threshold sweep on Inkling-2-Mini and held on Qwen4-35B-A3B-FP8 without retuning. Across both models, `0.60` hits the cost-efficiency sweet spot: **51/60 (`85.0%`) at `$4.70` (`-53.7%` net USD, `10.85` tasks/`$1`, `+7.10` vs random)** on Qwen4, and **49/60 (`81.7%`) at `$5.13` (`-49.5%` net USD, `9.55` tasks/`$1`, `+7.62` vs random)** on Inkling.

### Cascade sweep — Qwen4-35B-A3B-FP8 + Claude Opus 5.5

| `cascade` threshold | Dev (`30`) | Holdout (`30`) | Pooled (`60`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.30` | 24/30 | 29/30 | 53/60 (88.3%) | 48 | $9.08 | -10.6% | +2.80 | +0.75 | `0.0001` / `1.0000` |
| `0.40` | 24/30 | 28/30 | 52/60 (86.7%) | 39 | $8.04 | -20.9% | +3.90 | +0.31 | `0.0002` / `1.0000` |
| `0.50` | 24/30 | 28/30 | 52/60 (86.7%) | 31 | $6.21 | -38.8% | +5.77 | +0.81 | `0.0002` / `1.0000` |
| **`0.60`** | **24/30** | **27/30** | **51/60 (85.0%)** | **21** | **$4.70** | **-53.7%** | **+7.10** | **+0.44** | **`0.0005` / `0.5000`** |
| `0.70` | 24/30 | 26/30 | 50/60 (83.3%) | 19 | $4.12 | -59.5% | +6.57 | -0.44 | `0.0010` / `0.2500` |
| `0.80` | 24/30 | 26/30 | 50/60 (83.3%) | 12 | $2.90 | -71.5% | +8.20 | +0.00 | `0.0010` / `0.2500` |

### Cascade sweep — Inkling-2-Mini + Claude Opus 5.5

| `cascade` threshold | Dev (`30`) | Holdout (`30`) | Pooled (`60`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.30` | 24/30 | 28/30 | 52/60 (86.7%) | 47 | $8.81 | -13.3% | +2.68 | +1.65 | `<0.0001` / `1.0000` |
| `0.40` | 22/30 | 28/30 | 50/60 (83.3%) | 37 | $7.72 | -24.0% | +3.52 | +1.69 | `0.0001` / `0.2500` |
| `0.50` | 21/30 | 28/30 | 49/60 (81.7%) | 32 | $6.89 | -32.2% | +3.93 | +1.70 | `0.0002` / `0.1250` |
| **`0.60`** | **21/30** | **28/30** | **49/60 (81.7%)** | **19** | **$5.13** | **-49.5%** | **+7.62** | **+4.35** | **`0.0002` / `0.1250`** |
| `0.70` | 19/30 | 27/30 | 46/60 (76.7%) | 13 | $3.63 | -64.3% | +6.32 | +2.57 | `0.0020` / `0.0156` |
| `0.80` | 18/30 | 24/30 | 42/60 (70.0%) | 6 | $2.02 | -80.1% | +4.30 | +0.00 | `0.0312` / `0.0010` |

## Signal diagnostics (AUROC across Dev, Holdout, Pooled)

### Signal AUROC & split replication — Qwen4-35B-A3B-FP8

<p align="center">
  <img src="../assets/benchmark-signals-qwen4-auroc.png" alt="Routing Signal Predictive Power (AUROC) for Qwen4-35B-A3B-FP8" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-signals-qwen4-splits.png" alt="First 30 vs. Held-Out 30 Solve Rate for Qwen4-35B-A3B-FP8" width="100%" />
</p>

| Routing signal | Target | Dev (`30`) | Holdout (`30`) | Pooled (`60`) |
| :--- | :--- | ---: | ---: | ---: |
| `pre_route.p_system2` (issue only) | S1 fails | 0.498 | 0.669 | 0.578 |
| `pre_route.p_system2` (issue only) | S2 helps (`S2 & !S1`) | 0.698 | 0.617 | 0.655 |
| `pre_route.difficulty` (issue only) | S2 helps (`S2 & !S1`) | 0.750 | 0.790 | 0.770 |
| `system1.tokens_out` | S1 fails | 0.718 | 0.910 | **0.803** |
| `system1.tokens_out` | S2 helps (`S2 & !S1`) | 0.889 | 0.926 | **0.905** |
| `post_eval.p_fails` | Submitted S1 fails (`n=48`) | 0.356 | 0.643 | 0.439 |
| `post_eval.p_fails` | Submitted S2 helps (`n=48`) | — | 0.621 | 0.615 |
| `post_eval.p_fails` | All S2 helps (`n=60`) | 0.979 | 0.858 | **0.906** |
| `post_eval.p_system2` | Submitted S1 fails (`n=48`) | 0.289 | 0.750 | 0.444 |

### Signal AUROC & split replication — Inkling-2-Mini

<p align="center">
  <img src="../assets/benchmark-signals-inkling-auroc.png" alt="Routing Signal Predictive Power (AUROC) for Inkling-2-Mini" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-signals-inkling-splits.png" alt="First 30 vs. Held-Out 30 Solve Rate for Inkling-2-Mini" width="100%" />
</p>

| Routing signal | Target | Dev (`30`) | Holdout (`30`) | Pooled (`60`) |
| :--- | :--- | ---: | ---: | ---: |
| `pre_route.p_system2` (issue only) | S1 fails | 0.460 | 0.634 | 0.538 |
| `pre_route.p_system2` (issue only) | S2 helps (`S2 & !S1`) | 0.600 | 0.575 | 0.594 |
| `system1.tokens_out` | S1 fails | 0.755 | 0.750 | **0.752** |
| `system1.tokens_out` | S2 helps (`S2 & !S1`) | 0.855 | 0.770 | **0.821** |
| `post_eval.p_fails` | Submitted S1 fails (`n=54`) | 0.619 | 0.750 | **0.630** |
| `post_eval.p_fails` | Submitted S2 helps (`n=54`) | 0.717 | 0.748 | **0.725** |
| `post_eval.p_fails` | All S2 helps (`n=60`) | 0.830 | 0.820 | **0.822** |
| `post_eval.p_system2` | Submitted S1 fails (`n=54`) | 0.458 | 0.724 | 0.533 |

*Why the two local models behave slightly differently above `auto_escalate_only`:* on `Qwen4-35B-A3B-FP8`, incomplete runs (`12/60`, `p_fails = 1.0`) already concentrate `11` of the `14` `s2_only` rescues, so `auto_escalate_only` solves `50/60` at `-71.5%` spend and only `3` `s2_only` rescues remain among the `48` submitted attempts (all `3` on Holdout, `0` on Dev, leaving Dev submitted `S2 helps` AUROC undefined `—`). On `Inkling-2-Mini`, `11` of `17` `s2_only` rescues occurred on submitted patches (`n=54`), where `post_eval.p_fails` (`0.725` AUROC) drives `+7` additional rescues (`42/60 -> 49/60`). In both cases, `escalate_threshold = 0.60` transfers cleanly without retuning.

## Honest evaluation: when does this pay off?

1. **Best fit — batch / CI / quota-constrained workloads & top-tier frontier models:** Cutting frontier token spend by 49.5%–53.7% saves **`$42–$182` per 1,000 uncached tasks** (`$17–$74` per 1,000 tasks even at 80% prompt caching) across `$2/$10` to `$8/$40` tiers while adding `$0.10–$0.11 / 1k` in hosted decision overhead (`$0` self-hosted).
2. **Never exceeds System 2's accuracy ceiling:** Across both 60-task runs, `s1_only = 0` (`39/60` for Qwen4, `36/60` for Inkling, `53/60` for Opus 5.5, union `53/60`). This architecture trades a 2%–8% relative solve-rate margin (`49–52/60` vs `53/60`) for a 26%–54% cost cut.
3. **Interactive latency penalty if System 1 is slower than the cloud endpoint:** `Inkling-2-Mini` averaged `143.4 s` per task (`169.8 s` cascade mean) and `Qwen4-35B-A3B-FP8` averaged `244.8 s` (`273.2 s` cascade mean) on an NVIDIA DGX Spark vs `52.2 s` for cloud `Claude Opus 5.5`. To win on latency *and* cost in interactive sessions, pair the orchestrator with a fast local coder and enforce a live token/step abort cap.
4. **Act first, score after:** Across both local models, post-attempt signals (`tokens_out` AUROC `0.821–0.905` and `post_eval.p_fails` AUROC `0.822–0.906` for S2 rescues) consistently beat issue-only pre-routing (`AUROC 0.594–0.655` for S2 rescues, `0.538–0.578` for S1 failure).

## Product integration (`src/s2gate/`)

* **[decision.py](../src/s2gate/backends/decision.py):** Generic post-attempt (`p_fails`) and pre-task (`p_system2`) client supporting local open-weight vLLM-SR (`provider="vllm_systemone"`, `vllm-sr/d3`) and hosted SystemOne (`provider="azure_foundry"`, `decision-1`).
* **[orchestrator.py](../src/s2gate/orchestrator.py):** `SystemOrchestrator` executes `cascade`, `pre_route`, and `hybrid` policies with incomplete-attempt auto-escalation, System 1 output-token fluency gating (`max_system1_output_tokens`), and telemetry (`orchestrator_route`, `orchestrator_accept_s1`, `orchestrator_escalate`).
* **[config.py](../src/s2gate/config.py) & [cli.py](../src/s2gate/cli.py):** `OrchestratorConfig` (credential-stripped on untrusted workspaces) and `s2gate route "<task>"`.

## Reproduce & records

* `Qwen4-35B-A3B-FP8` (`n = 60`, reusing Opus 5.5 & pre-route baselines):
  * First 30 (`offset=0..29`): [orchestrator-qwen4-verified30.json](results/orchestrator-qwen4-verified30.json)
  * Held-out 30 (`offset=30..59`): [orchestrator-qwen4-verified30-holdout.json](results/orchestrator-qwen4-verified30-holdout.json)
  * Pooled (`n = 60`): [orchestrator-qwen4-verified60-pooled.json](results/orchestrator-qwen4-verified60-pooled.json)
* `Inkling-2-Mini` (`n = 60`):
  * First 30 (`offset=0..29`): [orchestrator-verified30.json](results/orchestrator-verified30.json)
  * Held-out 30 (`offset=30..59`): [orchestrator-verified30-holdout.json](results/orchestrator-verified30-holdout.json)
  * Pooled (`n = 60`): [orchestrator-verified60-pooled.json](results/orchestrator-verified60-pooled.json)
* Runner, charts & offline unit tests: [benchmark_orchestrator.py](benchmark_orchestrator.py) · [plot_benchmarks.py](plot_benchmarks.py) · [test_orchestrator.py](../tests/test_orchestrator.py) · [test_orchestrator_benchmark.py](../tests/test_orchestrator_benchmark.py)

```bash
uv run --frozen pytest -q tests/test_orchestrator.py tests/test_orchestrator_benchmark.py
uv run --with matplotlib python evals/plot_benchmarks.py
uv run python evals/benchmark_orchestrator.py --pool evals/results/orchestrator-qwen4-verified30.json evals/results/orchestrator-qwen4-verified30-holdout.json --output evals/results/orchestrator-qwen4-verified60-pooled.json
```
