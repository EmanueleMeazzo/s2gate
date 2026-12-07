# Cost Savings via System 1 -> Decision Model -> System 2 Routing (`n = 57` SWE-bench Verified, agents without network)

**Trying a free local System 1 (`Qwen4-35B-A3B-FP8` or `Inkling-2-Mini` on local hardware) first and escalating selectively to frontier cloud `Claude Opus 5.5` cut cloud spend by 38.9%–70.6% while keeping 88.2% of Opus 5.5's solve rate ("saving most"), or by 20.4%–44.2% while keeping 98.0% ("solving most"), across 57 SWE-bench Verified tasks (`0` errors).**

**This run replaces the figures published with v0.5.0.** In that run the agent sandboxes had network access, and `Qwen4-35B-A3B-FP8` downloaded upstream code in 16 of its 60 sessions; 11 of its 39 solves came from those sessions, and 9 of those 11 tasks are not solved here. In this run every agent sandbox started with `--network none`, and the task environments were rebuilt natively for ARM with [arm_images.py](arm_images.py) so that they run on the same NVIDIA DGX Spark as the local model. 57 of the 60 sampled tasks could be rebuilt and checked (the reference fix passes, no fix fails): two pin a Python version that has no ARM build (`psf__requests-1724`, `django__django-7530`) and one has tests that call a live web service (`psf__requests-2317`). Thresholds and limits are those of the earlier run; nothing was retuned.

* **With `Qwen4-35B-A3B-FP8` local (`30/57 = 52.6%` alone):** `cascade @ 0.60` ("saving most") solved **`45/57` (`78.9%`, `88.2%` of Opus 5.5's `51/57`) at `$6.20` total USD (`-38.9%` net spend, `7.25` tasks/`$1` vs `5.02` for Opus alone)**: `22/28` (`-30.2%`) on the first half and `23/29` (`-49.8%`) on the held-out half. Escalating only unfinished attempts (`auto_escalate_only`, `18/57`) reached the same **`45/57` at `$5.37` (`-47.1%`)**, so on this model the decision score added no solves. Output-token gating (`tokens_out > 4500`, `fluency_only`) solved **`50/57` (`87.7%`) at `$7.66` (`-24.6%`)**, and `fluency_plus_decision` ("solving most", cap `4500` + `t=0.55`) solved **`50/57` (`87.7%`) at `$8.09` (`-20.4%`)**.
* **With `Inkling-2-Mini` local (`38/57 = 66.7%` alone):** `cascade @ 0.60` solved **`45/57` (`78.9%`, `88.2%` of Opus 5.5) at `$2.98` total USD (`-70.6%` net spend, `15.08` tasks/`$1`)**: `21/28` (`-84.7%`) on the first half and `24/29` (`-53.2%`) on the held-out half. `auto_escalate_only` (`4/57`) solved `41/57` at `$1.17` (`-88.5%`), so the score added 4 solves, `+1.92` above escalating the same number of finished attempts at random. `fluency_only` solved **`48/57` (`84.2%`) at `$4.84` (`-52.4%`)**, and `fluency_plus_decision` solved **`50/57` (`87.7%`, `98.0%`) at `$5.67` (`-44.2%`)**.
* **Across `$2/$10` to `$8/$40` MTok vendor price tiers**, `cascade @ 0.60` saves **`$35–$139` per 1,000 uncached tasks on Qwen4 and `$63–$252` on Inkling** (`$15–$58` and `$25–$102` with 80% prompt caching). Issue-only pre-routing before attempting System 1 (`pre_route_default`) did not beat random routing on either model (`40/57`, `+0.42` vs random on Qwen4; `44/57`, `+0.07` vs random on Inkling).

## The decision model

In both benchmarks we evaluated **Microsoft [`Decision-1`](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/)** on Azure AI Foundry because it was already provisioned on our existing Azure subscription. The orchestrator itself needs only a failure probability; the shipped `DecisionClient` sends the same questions to every backend below:

* **Generic orchestrator contract:** `SystemOrchestrator` ([orchestrator.py](../src/s2gate/orchestrator.py)) only needs a scalar failure probability `p_fails` in `[0, 1]` given `(issue, candidate_diff, pre_patch_context)` after System 1 finishes (plus automatic escalation when the attempt did not finish, meaning the `diff` is empty or `completed` is false, or when `tokens_out` exceeds the output-token cap). The benchmark's agent reports a finished run as `exit_status == "Submitted"`.
* **Decision backends ([decision.py](../src/s2gate/backends/decision.py)):**
  * **Self-hosted open weights (`provider = "vllm_systemone"`):** e.g., [`vllm-sr/d3`](https://recipes.vllm.ai/vllm-sr/d3) (`d3-FP8`) on local GPU at **`$0.00` API cost**.
  * **Hosted SystemOne (`provider = "azure_foundry"`):** `Decision-1` at **`$0.042 / MTok` input, `$0.00` output**.
  * **Other hosted decision models:** `Jev` on TypeSafe AI (`provider = "typesafe"`, SystemOne, `$0.042 / MTok` input — live-verified and benchmarked on SWE-bench Pro), `GPT-6 Luna` on the OpenAI Decisions API (`provider = "openai"`, `$0.10 / MTok` input — live-verified and benchmarked on Verified and Pro), and `Gemini Decision 1` on the Gemini Decisions API (`provider = "google"`, `$0.10 / MTok` input — unverified live, written from the API reference). Output is free on all three. Rules-only mode (`provider = "none"`) is also built in for `auto_escalate_only` and `fluency_only` without any decision endpoint.

Across both 57-task `cascade @ 0.60` evaluations (`118,242` input / `117` output decision tokens on Qwen4; `158,556` input / `159` output on Inkling), decision-model API spend is negligible (`< 0.3%` of System 2 spend):

| Decision backend option | Input / Output rate | Decision spend (57 tasks) | Projected decision spend / 1,000 tasks |
| :--- | ---: | ---: | ---: |
| Self-hosted open weights (`vllm-sr/d3`) | `$0.00 / $0.00` MTok | **$0.0000** | **$0.00** |
| Token cap gate only (`tokens_out > 4500`) | No model call | **$0.0000** | **$0.00** |
| Hosted SystemOne (`Decision-1`, Qwen4 run) | `$0.042 / $0.00` MTok | **$0.0050** | **$0.09** |
| Hosted SystemOne (`Decision-1`, Inkling run) | `$0.042 / $0.00` MTok | **$0.0067** | **$0.12** |

**`vllm-sr/d3` on the same attempts.** [rescore_attempts.py](rescore_attempts.py) scored the 92 finished local attempts of this run again with a self-hosted `vllm-sr/d3` and the same request ([rescore-d3-attempts.json](results/rescore-d3-attempts.json)). AUROC for "this attempt fails" was `0.600` on Qwen4's 39 finished attempts (`Decision-1`: `0.444`) and `0.707` on Inkling's 53 (`Decision-1`: `0.583`); with 9 and 15 failing attempts, the bootstrap intervals of the two decision models overlap on both. `d3`'s probabilities sit lower than `Decision-1`'s: at `0.60` it escalates 1 finished Qwen4 attempt and 3 finished Inkling attempts, where `Decision-1` escalates 6 and 11. The preset thresholds were chosen with `Decision-1` and have not been tuned for `d3`.

**`GPT-6 Luna` on the same attempts.** The same 92 attempts were scored with `gpt-6-luna` through the OpenAI Decisions API (`provider = "openai"`, [rescore-luna-attempts.json](results/rescore-luna-attempts.json); `255,486` input tokens, `$0.026`, median `0.53 s` per attempt). AUROC was `0.620` on Qwen4's 39 finished attempts (`Decision-1`: `0.444`; bootstrap interval of the difference `+0.01` to `+0.35`) and `0.706` on Inkling's 53 (`Decision-1`: `0.583`; difference `-0.09` to `+0.33`). With Luna's scores in place of Decision-1's and the thresholds unchanged, "saving most" would solve 45 of 57 with 42.2% saved on Qwen4 (Decision-1: 45 with 38.9%) and 44 of 57 with 70.0% saved on Inkling (45 with 70.6%); "solving most" would solve 50 of 57 with 22.6% saved on Qwen4 (50 with 20.4%) and 48 of 57 with 52.3% saved on Inkling (50 with 44.2%). These rows are computed from the saved attempts, not run, and the thresholds have not been tuned for Luna. `Jev` and `Gemini Decision 1` have not been scored.

## Multi-vendor cost savings projection (per 1,000 tasks)

Across the 57 measured SWE-bench Verified tasks, running `Claude Opus 5.5` everywhere consumed **`2,081,898` input tokens and `91,635` output tokens**:

* **`Qwen4-35B-A3B-FP8` + `Claude Opus 5.5`:** `cascade @ 0.60` (`45/57 = 78.9%`) reduced System 2 volume to **`1,285,287` input tokens (`-38.3%`) and `52,909` output tokens (`-42.3%`)**; `fluency_only` (`50/57 = 87.7%`) reduced System 2 volume to **`1,570,471` input (`-24.6%`) and `68,736` output (`-25.0%`)**; `fluency_plus_decision` (`50/57 = 87.7%`) used **`1,655,580` input (`-20.5%`) and `72,997` output (`-20.3%`)**.
* **`Inkling-2-Mini` + `Claude Opus 5.5`:** `cascade @ 0.60` (`45/57 = 78.9%`) reduced System 2 volume to **`595,489` input tokens (`-71.4%`) and `29,800` output tokens (`-67.5%`)**; `fluency_only` (`48/57 = 84.2%`) reduced System 2 volume to **`967,911` input (`-53.5%`) and `48,317` output (`-47.3%`)**; `fluency_plus_decision` (`50/57 = 87.7%`) used **`1,140,635` input (`-45.2%`) and `54,981` output (`-40.0%`)**.

The tables below scale those exact measured token counts (`*Claude Opus 5.5` was measured live end-to-end; Anthropic `Fable`/`Sonnet`, OpenAI `GPT-6.2`, and Google `Gemini 4` figures are linear projections at December 2026 public list prices holding the measured 57-task trajectories fixed, adding `$0.09 / 1k` hosted decision overhead for Qwen4 and `$0.12 / 1k` for Inkling):

<p align="center">
  <img src="../assets/benchmark-savings-uncached.png" alt="Projected Frontier API Spend & Savings per 1,000 Tasks (Uncached)" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-savings-cached.png" alt="Projected Frontier API Spend & Savings per 1,000 Tasks (With 80% Prompt Caching)" width="100%" />
</p>

### Qwen4-35B-A3B-FP8 + Claude Opus 5.5 projections (/ 1,000 tasks)

| Frontier System 2 tier & representative vendor models | List price (in / out MTok) | System 2 alone / 1k | `cascade @ 0.60` / 1k (Uncached) | Uncached net savings / 1k | With 80% cached reads (10% rate)† | `fluency_only` / 1k (Uncached) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-tier reasoning** (`GPT-6.2 Astra`, `Claude Fable 5.2`) | `$8.00 / $40.00` | `$356.50` | **`$217.61`** | **`-$138.89` (-39.0%)** | `$146.12` -> **`$87.73`** (-40.0%) | `$268.65` (-24.6%) |
| **Flagship coding** (`Claude Opus 5.5`\*, `Gemini 4 Carbon`) | `$4.00 / $20.00` | `$178.25` | **`$108.85`** | **`-$69.40` (-38.9%)** | `$73.06` -> **`$43.91`** (-39.9%) | `$134.33` (-24.6%) |
| **Mid-high** (`Gemini 4 Neon`) | `$3.00 / $15.00` | `$133.69` | **`$81.66`** | **`-$52.03` (-38.9%)** | `$54.80` -> **`$32.95`** (-39.9%) | `$100.74` (-24.6%) |
| **Everyday coding** (`GPT-6.2 Sol`, `Claude Sonnet 5.5`) | `$2.00 / $10.00` | `$89.13` | **`$54.47`** | **`-$34.66` (-38.9%)** | `$36.53` -> **`$22.00`** (-39.8%) | `$67.16` (-24.6%) |

### Inkling-2-Mini + Claude Opus 5.5 projections (/ 1,000 tasks)

| Frontier System 2 tier & representative vendor models | List price (in / out MTok) | System 2 alone / 1k | `cascade @ 0.60` / 1k (Uncached) | Uncached net savings / 1k | With 80% cached reads (10% rate)† | `fluency_only` / 1k (Uncached) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-tier reasoning** (`GPT-6.2 Astra`, `Claude Fable 5.2`) | `$8.00 / $40.00` | `$356.50` | **`$104.61`** | **`-$251.89` (-70.7%)** | `$146.12` -> **`$44.43`** (-69.6%) | `$169.75` (-52.4%) |
| **Flagship coding** (`Claude Opus 5.5`\*, `Gemini 4 Carbon`) | `$4.00 / $20.00` | `$178.25` | **`$52.36`** | **`-$125.89` (-70.6%)** | `$73.06` -> **`$22.27`** (-69.5%) | `$84.88` (-52.4%) |
| **Mid-high** (`Gemini 4 Neon`) | `$3.00 / $15.00` | `$133.69` | **`$39.30`** | **`-$94.39` (-70.6%)** | `$54.80` -> **`$16.73`** (-69.5%) | `$63.66` (-52.4%) |
| **Everyday coding** (`GPT-6.2 Sol`, `Claude Sonnet 5.5`) | `$2.00 / $10.00` | `$89.13` | **`$26.24`** | **`-$62.89` (-70.6%)** | `$36.53` -> **`$11.20`** (-69.4%) | `$42.44` (-52.4%) |

† Cached input is billed at 10% of the list price, which is Anthropic's rate and applies to the measured model. OpenAI and Google bill cached input at 5%, which lowers their figures in this column by about 8%.

## Measured baselines & complementarity (`n = 57` SWE-bench Verified)

Tasks come from the deterministic hash order `task_order` across all SWE-bench Verified difficulties (`24` `<15 min fix`, `26` `15 min - 1 hour`, `6` `1-4 hours`, `1` `>4 hours`): 28 usable tasks from the first 30 (`offset=0..29`, labelled Dev below) and 29 from the 30 held-out tasks (`offset=30..59`, labelled Holdout). Both local models ran on an NVIDIA DGX Spark (`openai/qwen4-35b-a3b` and `openai/inkling-2-mini`, `reasoning_effort="low"`, `step_limit=50`, `450 s` wall cap, `$0.00` API cost), and the agent sandboxes ran on the same machine without network access (`agent_network: false`, `image_arch: arm64` in each report). System 2 ran `claude-opus-5-5` (`step_limit=50`, `cost_limit=2.0`, `600 s` wall cap) and was reused identically across both runs (`--reuse-baseline`).

| Baseline / Split | Dev (`28`) | Holdout (`29`) | Pooled (`57`) | List USD | LiteLLM USD | Tasks / `$1` | Mean agent time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` (`Qwen4-35B-A3B-FP8` local) | 14/28 (50.0%) | 16/29 (55.2%) | **30/57 (52.6%)** | **$0.00** | $0.00 | — | 277.3 s |
| `system1_only` (`Inkling-2-Mini` local) | 18/28 (64.3%) | 20/29 (69.0%) | **38/57 (66.7%)** | **$0.00** | $0.00 | — | 165.1 s |
| `system2_only` (`Claude Opus 5.5`) | 24/28 (85.7%) | 27/29 (93.1%) | **51/57 (89.5%)** | **$10.16** | $10.16 | 5.02 | 31.8 s |
| Overlap, Qwen4 (`both` / `s1_only` / `s2_only` / `neither`) | 14 / 0 / 10 / 4 | 16 / 0 / 11 / 2 | **30 / 0 / 21 / 6** | — | — | — | — |
| Overlap, Inkling (`both` / `s1_only` / `s2_only` / `neither`) | 18 / 0 / 6 / 4 | 20 / 0 / 7 / 2 | **38 / 0 / 13 / 6** | — | — | — | — |

## Named policies & controls (`n = 57` pooled, plus split breakdown)

* `auto_escalate_only`: zero decision-model calls; escalates only incomplete System 1 runs (`patch_chars == 0` or `exit_status != "Submitted"`, `18/57` on Qwen4, `4/57` on Inkling).
* `pre_route_default`: `DecisionClient.route_task(..., threshold=0.65)` before execution (`decision-1`).
* `fluency_only`: zero decision-model calls; escalates incomplete System 1 runs plus output-token overruns (`tokens_out > 4500`).
* `cascade_pfails`: `DecisionClient.score_attempt(...)` with `escalate_threshold=0.50`, after incomplete auto-escalation.
* `fluency_plus_decision`: auto-escalates incomplete or `tokens_out > 4500` runs with zero decision HTTP calls, and scores the remaining submitted System 1 patches via `DecisionClient.score_attempt(...)` with `escalate_threshold=0.55`.
* `hybrid_default`: combines `pre_route_threshold=0.65`, `max_system1_output_tokens=4500`, and `escalate_threshold=0.55`.
* `pre_route_default` and `hybrid_default` choose from the issue text before any attempt. The package does not ship them; [benchmark_orchestrator.py](benchmark_orchestrator.py) simulates them from the recorded scores. The other policies run through the package's `SystemOrchestrator`.
* `random_expected` / `random_above_auto`: exact analytical expectation if the same number of System 2 calls were chosen uniformly at random (overall or above the auto-escalated incomplete tasks). `vs rand_auto` is the fair test of the decision score, because every policy escalates the incomplete tasks. `Total USD` includes measured System 2 USD plus hosted decision USD (`$0.042/MTok` input, `$0` output).

### Named policies — Qwen4-35B-A3B-FP8 + Claude Opus 5.5

<p align="center">
  <img src="../assets/benchmark-pareto-qwen4.png" alt="Cost vs. Solve Rate for Qwen4-35B-A3B-FP8 + Claude Opus 5.5 on SWE-bench Verified (n = 57)" width="100%" />
</p>

| Policy (`n = 57` pooled) | Dev (`28`) | Holdout (`29`) | Pooled (`57`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 | Mean wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` | 14/28 | 16/29 | 30/57 (52.6%) | 0 | $0.00 | -100.0% | — | — | — / `<0.0001` | 277.3 s |
| `auto_escalate_only` | 22/28 | 23/29 | 45/57 (78.9%) | 18 | $5.37 | -47.1% | +8.37 (36.63) | — | `<0.0001` / `0.0312` | 295.4 s |
| `pre_route_default` (`>=0.65`) | 20/28 | 20/29 | 40/57 (70.2%) | 26 | $4.36 | -57.1% | +0.42 (39.58) | — | `0.0020` / `0.0010` | 145.2 s |
| `fluency_only` (`tok_out>4500`) | 23/28 | 27/29 | 50/57 (87.7%) | 32 | $7.66 | -24.6% | +8.21 (41.79) | +2.85 (47.15) | `<0.0001` / `1.0000` | 302.6 s |
| `cascade_pfails` (`>=0.50`) | 22/28 | 25/29 | 47/57 (82.5%) | 32 | $7.34 | -27.7% | +5.21 (41.79) | -0.15 (47.15) | `<0.0001` / `0.1250` | 302.6 s |
| `fluency_plus_decision` | 23/28 | 27/29 | 50/57 (87.7%) | 35 | $8.09 | -20.4% | +7.11 (42.90) | +2.38 (47.62) | `<0.0001` / `1.0000` | 304.0 s |
| `hybrid_default` | 23/28 | 27/29 | 50/57 (87.7%) | 43 | $9.00 | -11.4% | +4.16 (45.84) | +1.15 (48.85) | `<0.0001` / `1.0000` | 162.9 s |
| `system2_only` | 24/28 | 27/29 | 51/57 (89.5%) | 57 | $10.16 | 0.0% | — | — | `<0.0001` / — | 31.8 s |

### Named policies — Inkling-2-Mini + Claude Opus 5.5

<p align="center">
  <img src="../assets/benchmark-pareto-inkling.png" alt="Cost vs. Solve Rate for Inkling-2-Mini + Claude Opus 5.5 on SWE-bench Verified (n = 57)" width="100%" />
</p>

| Policy (`n = 57` pooled) | Dev (`28`) | Holdout (`29`) | Pooled (`57`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 | Mean wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `system1_only` | 18/28 | 20/29 | 38/57 (66.7%) | 0 | $0.00 | -100.0% | — | — | — / `0.0002` | 165.1 s |
| `auto_escalate_only` | 19/28 | 22/29 | 41/57 (71.9%) | 4 | $1.17 | -88.5% | +2.09 (38.91) | — | `0.2500` / `0.0020` | 167.4 s |
| `pre_route_default` (`>=0.65`) | 22/28 | 22/29 | 44/57 (77.2%) | 26 | $4.36 | -57.1% | +0.07 (43.93) | — | `0.0312` / `0.0156` | 86.3 s |
| `fluency_only` (`tok_out>4500`) | 22/28 | 26/29 | 48/57 (84.2%) | 25 | $4.84 | -52.4% | +4.30 (43.70) | +3.04 (44.96) | `0.0020` / `0.2500` | 177.2 s |
| `cascade_pfails` (`>=0.50`) | 23/28 | 24/29 | 47/57 (82.5%) | 30 | $6.93 | -31.8% | +2.16 (44.84) | +1.09 (45.91) | `0.0039` / `0.1250` | 189.5 s |
| `fluency_plus_decision` | 23/28 | 27/29 | 50/57 (87.7%) | 30 | $5.67 | -44.2% | +5.16 (44.84) | +4.09 (45.91) | `0.0005` / `1.0000` | 184.3 s |
| `hybrid_default` | 24/28 | 27/29 | 51/57 (89.5%) | 42 | $7.21 | -29.0% | +3.42 (47.58) | +2.83 (48.17) | `0.0002` / `1.0000` | 98.1 s |
| `system2_only` | 24/28 | 27/29 | 51/57 (89.5%) | 57 | $10.16 | 0.0% | — | — | `0.0002` / — | 31.8 s |

## Decision-model cascade sweep (`n = 57` pooled)

`escalate_threshold = 0.60` was chosen from the threshold sweep of the earlier Inkling-2-Mini run and was not retuned here. On Inkling it gives **45/57 (`78.9%`) at `$2.98` (`-70.6%` net USD, `15.08` tasks/`$1`)**, `+1.92` tasks above escalating the same number of finished attempts at random. On Qwen4 it gives **45/57 (`78.9%`) at `$6.20` (`-38.9%` net USD, `7.25` tasks/`$1`)**, the same solves as `0.80`, which escalates only the unfinished attempts: the 6 finished attempts it sends to Opus 5.5 cost `$0.83` and add no solve.

### Cascade sweep — Qwen4-35B-A3B-FP8 + Claude Opus 5.5

| `cascade` threshold | Dev (`28`) | Holdout (`29`) | Pooled (`57`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.30` | 23/28 | 26/29 | 49/57 (86.0%) | 46 | $9.02 | -11.2% | +2.05 | -0.31 | `<0.0001` / `0.5000` |
| `0.40` | 23/28 | 26/29 | 49/57 (86.0%) | 41 | $8.58 | -15.6% | +3.90 | +0.46 | `<0.0001` / `0.5000` |
| `0.50` | 22/28 | 25/29 | 47/57 (82.5%) | 32 | $7.34 | -27.7% | +5.21 | -0.15 | `<0.0001` / `0.1250` |
| **`0.60`** | **22/28** | **23/29** | **45/57 (78.9%)** | **24** | **$6.20** | **-38.9%** | **+6.16** | **-0.92** | **`<0.0001` / `0.0312`** |
| `0.70` | 22/28 | 23/29 | 45/57 (78.9%) | 21 | $5.82 | -42.7% | +7.26 | -0.46 | `<0.0001` / `0.0312` |
| `0.80` | 22/28 | 23/29 | 45/57 (78.9%) | 18 | $5.38 | -47.1% | +8.37 | +0.00 | `<0.0001` / `0.0312` |

### Cascade sweep — Inkling-2-Mini + Claude Opus 5.5

| `cascade` threshold | Dev (`28`) | Holdout (`29`) | Pooled (`57`) | S2 calls | Total USD (`Opus 5.5`) | Net USD saved | vs `rand_exp` | vs `rand_auto` | McNemar `p` vs S1 / S2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.30` | 24/28 | 26/29 | 50/57 (87.7%) | 44 | $8.77 | -13.7% | +1.97 | +1.45 | `0.0005` / `1.0000` |
| `0.40` | 24/28 | 25/29 | 49/57 (86.0%) | 36 | $7.67 | -24.5% | +2.79 | +1.96 | `0.0010` / `0.5000` |
| `0.50` | 23/28 | 24/29 | 47/57 (82.5%) | 30 | $6.93 | -31.8% | +2.16 | +1.09 | `0.0039` / `0.1250` |
| **`0.60`** | **21/28** | **24/29** | **45/57 (78.9%)** | **15** | **$2.98** | **-70.6%** | **+3.58** | **+1.92** | **`0.0156` / `0.0312`** |
| `0.70` | 20/28 | 23/29 | 43/57 (75.4%) | 9 | $1.77 | -82.5% | +2.95 | +1.06 | `0.0625` / `0.0078` |
| `0.80` | 20/28 | 22/29 | 42/57 (73.7%) | 6 | $1.41 | -86.1% | +2.63 | +0.62 | `0.1250` / `0.0039` |

## Signal diagnostics (AUROC across Dev, Holdout, Pooled)

### Signal AUROC & split replication — Qwen4-35B-A3B-FP8

<p align="center">
  <img src="../assets/benchmark-signals-qwen4-auroc.png" alt="Routing Signal Predictive Power (AUROC) for Qwen4-35B-A3B-FP8" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-signals-qwen4-splits.png" alt="First Half vs. Held-Out Half Solve Rate for Qwen4-35B-A3B-FP8" width="100%" />
</p>

| Routing signal | Target | Dev (`28`) | Holdout (`29`) | Pooled (`57`) |
| :--- | :--- | ---: | ---: | ---: |
| `pre_route.p_system2` (issue only) | S1 fails | 0.638 | 0.570 | 0.609 |
| `pre_route.p_system2` (issue only) | S2 helps (`S2 & !S1`) | 0.736 | 0.462 | 0.603 |
| `pre_route.difficulty` (issue only) | S2 helps (`S2 & !S1`) | 0.650 | 0.697 | 0.676 |
| `system1.tokens_out` | S1 fails | 0.811 | 0.918 | **0.874** |
| `system1.tokens_out` | S2 helps (`S2 & !S1`) | 0.844 | 0.843 | **0.845** |
| `post_eval.p_fails` | Submitted S1 fails (`n=39`) | 0.386 | 0.578 | 0.444 |
| `post_eval.p_fails` | Submitted S2 helps (`n=39`) | 0.412 | 0.578 | 0.515 |
| `post_eval.p_fails` | All S2 helps (`n=57`) | 0.856 | 0.788 | **0.819** |
| `post_eval.p_system2` | Submitted S1 fails (`n=39`) | 0.321 | 0.547 | 0.441 |

### Signal AUROC & split replication — Inkling-2-Mini

<p align="center">
  <img src="../assets/benchmark-signals-inkling-auroc.png" alt="Routing Signal Predictive Power (AUROC) for Inkling-2-Mini" width="100%" />
</p>

<p align="center">
  <img src="../assets/benchmark-signals-inkling-splits.png" alt="First Half vs. Held-Out Half Solve Rate for Inkling-2-Mini" width="100%" />
</p>

| Routing signal | Target | Dev (`28`) | Holdout (`29`) | Pooled (`57`) |
| :--- | :--- | ---: | ---: | ---: |
| `pre_route.p_system2` (issue only) | S1 fails | 0.553 | 0.503 | 0.535 |
| `pre_route.p_system2` (issue only) | S2 helps (`S2 & !S1`) | 0.689 | 0.360 | 0.526 |
| `pre_route.difficulty` (issue only) | S2 helps (`S2 & !S1`) | 0.523 | 0.513 | 0.521 |
| `system1.tokens_out` | S1 fails | 0.633 | 0.867 | **0.733** |
| `system1.tokens_out` | S2 helps (`S2 & !S1`) | 0.742 | 0.851 | **0.788** |
| `post_eval.p_fails` | Submitted S1 fails (`n=53`) | 0.586 | 0.558 | 0.583 |
| `post_eval.p_fails` | Submitted S2 helps (`n=53`) | 0.809 | 0.486 | 0.677 |
| `post_eval.p_fails` | All S2 helps (`n=57`) | 0.841 | 0.610 | **0.737** |
| `post_eval.p_system2` | Submitted S1 fails (`n=53`) | 0.377 | 0.625 | 0.478 |

`All S2 helps` counts an unfinished attempt as `p_fails = 1.0`, so it measures the unfinished-attempt rule and the score together; the `Submitted` rows measure the score alone.

*Why the two local models behave differently above `auto_escalate_only`:* on `Qwen4-35B-A3B-FP8`, unfinished runs (`18/57`) hold `15` of the `21` `s2_only` rescues, so `auto_escalate_only` already solves `45/57`. The other `6` rescues are among the `39` submitted attempts, where `post_eval.p_fails` ranks failing attempts no better than chance (`0.444` AUROC): `cascade @ 0.60` finds none of them, and the output-token cap finds `5` (`50/57`). On `Inkling-2-Mini`, `10` of the `13` `s2_only` rescues are among the `53` submitted attempts, where `post_eval.p_fails` (`0.677` AUROC for rescues) finds `4` at `0.60` (`41/57 -> 45/57`) and the cap together with the score finds `9` (`50/57`).

## Honest evaluation: when does this pay off?

1. **Best fit — batch / CI / quota-constrained workloads & top-tier frontier models:** Cutting frontier token spend by 38.9%–70.6% saves **`$35–$252` per 1,000 uncached tasks** (`$15–$102` per 1,000 tasks at 80% prompt caching) across `$2/$10` to `$8/$40` tiers while adding `$0.09–$0.12 / 1k` in hosted decision overhead (`$0` self-hosted).
2. **Never exceeds System 2's accuracy ceiling:** Across both 57-task runs, `s1_only = 0` (`30/57` for Qwen4, `38/57` for Inkling, `51/57` for Opus 5.5, union `51/57`). "Solving most" gives up 1 of Opus 5.5's 51 solves for a 20%–44% cost cut; "saving most" gives up 6 for a 39%–71% cut.
3. **The decision score is the weak part of the gate:** On submitted attempts `Decision-1` ranks failing patches at `0.444` AUROC on Qwen4 and `0.583` on Inkling. Most of the gain over the local model alone comes from the two rules that call no model: escalating unfinished attempts and the output-token cap. On Qwen4 the score added no solves to either rule (`45/57` with or without it at `0.60`; `50/57` with or without it above the cap). On Inkling it added `4` to the first (`41/57 -> 45/57`) and `2` to the second (`48/57 -> 50/57`).
4. **Interactive latency penalty if System 1 is slower than the cloud endpoint:** `Inkling-2-Mini` averaged `165.1 s` per task (`173.0 s` cascade mean) and `Qwen4-35B-A3B-FP8` averaged `277.3 s` (`297.9 s` cascade mean) on an NVIDIA DGX Spark vs `31.8 s` for cloud `Claude Opus 5.5`. To win on latency *and* cost in interactive sessions, pair the orchestrator with a fast local coder and enforce a live token/step abort cap.
5. **Act first, decide after:** Across both local models, what is known after the attempt (`tokens_out` AUROC `0.788–0.845`, and `post_eval.p_fails` over all tasks `0.737–0.819`, for S2 rescues) beats issue-only pre-routing (`0.526–0.603` for S2 rescues, `0.535–0.609` for S1 failure).
6. **Small sample, old tasks:** 57 tasks from one benchmark whose issues are public and predate the models. A difference of one or two tasks between policies is within run-to-run variation: of the 41 tasks whose earlier Qwen4 session made no network lookup, 4 changed result between the earlier run and this one (2 gained, 2 lost).

## Product integration (`src/s2gate/`)

* **[decision.py](../src/s2gate/backends/decision.py):** Post-attempt (`score_attempt`, `p_fails`, `score5_risk`, `blend_risk`), per-file overflow (`score_attempt_by_file`), swap-debiased pairwise comparison (`compare_attempts`), mid-run progress (`score_progress`), and pre-task (`route_task`, `p_system2`) client supporting local open-weight vLLM-SR (`provider="vllm_systemone"`, `vllm-sr/d3`), hosted SystemOne (`provider="azure_foundry"`, `decision-1`; `provider="typesafe"`, `jev-latest`), the Gemini Decisions API (`provider="google"`, `gemini-decision-1`) and the OpenAI Decisions API (`provider="openai"`, `gpt-6-luna`). Default character limits (`max_diff_chars=16_000`, `max_context_chars=12_000`) are configurable up to `200,000` in `OrchestratorConfig`.
* **[orchestrator.py](../src/s2gate/orchestrator.py):** `SystemOrchestrator` runs the post-attempt gate (`cascade` above): incomplete-attempt auto-escalation, output-token / time / step caps (`rule_escalation`), `verify_commands`, `risk_mode`, optional 3-zone / failure retries with pairwise comparison, and telemetry events.
* **[diff_context.py](../src/s2gate/diff_context.py):** `build_context_from_git` supports `mode="pre_patch"` (default `±60`-line slices), `"post_patch"` (hunks applied), and `"full_file"`, alongside per-file diff/context helpers.
* **[config.py](../src/s2gate/config.py) & [cli.py](../src/s2gate/cli.py):** `OrchestratorConfig` (a repository's own file is read only in a trusted workspace) and `s2gate route "<task>"`.

## SWE-bench Pro Python subset (`n = 136`, 3 repos, offline)

To evaluate on newer, multi-file repository tasks without network access, 144 V1-compatible SWE-bench Pro V2 Python tasks were rebuilt natively for ARM on the NVIDIA DGX Spark and checked offline; 136 passed both reference-fix and no-fix checks (`31 ansible__ansible`, `45 internetarchive__openlibrary`, `60 qutebrowser__qutebrowser`; `0` errors after retrying two Inkling request timeouts). Both local models kept `50` steps and `450 s`, while `Claude Opus 5.5` used Pro's `250` steps and `3,000 s` (`$3.00` cap per task), solving `130/136` (`95.6%`) for `$60.79`.

| Repo | Tasks | Qwen4 Local (Sub / Inc) | Inkling Local (Sub / Inc) | Opus 5.5 Alone | Opus USD |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ansible__ansible` | `31` | `29/31` (`30` / `1`) | `29/31` (`31` / `0`) | `30/31` | `$8.75` |
| `internetarchive__openlibrary` | `45` | `26/45` (`30` / `15`) | `26/45` (`33` / `12`) | `40/45` | `$28.47` |
| `qutebrowser__qutebrowser` | `60` | `50/60` (`52` / `8`) | `48/60` (`52` / `8`) | `60/60` | `$23.57` |
| **Total** | **`136`** | **`105/136`** (`112` / `24`) | **`103/136`** (`116` / `20`) | **`130/136`** | **`$60.79`** |

Because only `7/112` finished Qwen4 attempts and `13/116` finished Inkling attempts failed tests, bootstrap confidence intervals overlap across all four scored models (`228/228` scored, `0` errors). All four providers scale differently around `0.60`, which motivates the per-provider default thresholds in `PROVIDERS` (`0.30` for `vllm-sr/d3`, `0.50` for `gpt-6-luna` and `jev-latest`, `0.60` for `decision-1`):

| Scorer | Qwen4 AUROC (95% CI) | Inkling AUROC (95% CI) | Default `t` | Qwen4 @ `t` (Saved) | Inkling @ `t` (Saved) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `Decision-1` (`azure_foundry`) | `0.688` (`0.40–0.92`) | `0.403` (`0.25–0.58`) | `0.60` | `130/136` · `$41.90` (-31.1%) | `122/136` · `$37.94` (-37.6%) |
| `GPT-6 Luna` (`openai`) | `0.715` (`0.44–0.94`) | `0.564` (`0.38–0.73`) | `0.50` | `128/136` · `$40.08` (-34.1%) | `125/136` · `$40.20` (-33.9%) |
| `Jev` (`typesafe`) | `0.707` (`0.45–0.93`) | `0.597` (`0.43–0.76`) | `0.50` | `128/136` · `$39.84` (-34.5%) | `124/136` · `$38.70` (-36.3%) |
| `vllm-sr/d3` (`vllm_systemone`) | `0.707` (`0.40–0.98`) | `0.583` (`0.43–0.73`) | `0.30` | `128/136` · `$33.87` (-44.3%) | `123/136` · `$32.05` (-47.3%) |
| Rules: `auto_escalate_only` | – | – | – | `124/136` · `$25.32` (-58.3%) | `119/136` · `$22.23` (-63.4%) |
| Rules: `tokens_out > 4500` | – | – | – | `128/136` · `$48.92` (-19.5%) | `130/136` · `$45.75` (-24.7%) |

An experiment injecting local execution signals (`tokens_out`, step ratio, tool-error counts, and last test output via `rescore_attempts.py --with-trajectory`) lowered AUROC on all three tested hosted scorers (`Decision-1` Q4 `0.688 -> 0.611`, `Luna` Q4 `0.715 -> 0.697` / Ink `0.546 -> 0.475` on 115, `Jev` Q4 `0.707 -> 0.595` / Ink `0.564 -> 0.465` on 115), so `DecisionClient.score_attempt` retains the frozen prompt and `tokens_out` remains an explicit rule outside the prompt.

* SWE-bench Pro reports & 4-way rescores (`n = 136`): [orchestrator-qwen4-pro136.json](results/orchestrator-qwen4-pro136.json) · [orchestrator-inkling-pro136.json](results/orchestrator-inkling-pro136.json) · [rescore-pro-d3.json](results/rescore-pro-d3.json) · [rescore-pro-luna.json](results/rescore-pro-luna.json) · [rescore-pro-jev.json](results/rescore-pro-jev.json)

### Live mid-run abort replay ($0 trajectory simulation, `n = 136`)

Replaying per-turn timestamps and token counts across all `272` saved SWE-bench Pro trajectories (`0` missing sessions via [analyze_abort.py](analyze_abort.py)) measures how much local GPU time `System1Guard` / `TokenCapProxy` saves when aborting mid-run instead of letting over-budget runs finish:

| Rule | Qwen4 Solved / Cloud USD (Saved) | Qwen4 Local Time (Saved) | Inkling Solved / Cloud USD (Saved) | Inkling Local Time (Saved) |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (no abort, `auto_escalate_only`) | `124/136` · `$25.32` (58.3%) | `549.8 min` (–) | `119/136` · `$22.23` (63.4%) | `479.1 min` (–) |
| Live abort `max_output_tokens = 4500` | `128/136` · `$48.92` (19.5%) | `366.9 min` (**-33.3%**) | `130/136` · `$45.75` (24.7%) | `311.2 min` (**-35.0%**) |
| Live abort `max_output_tokens = 6000` | `128/136` · `$42.29` (30.4%) | `430.6 min` (-21.7%) | `127/136` · `$42.60` (29.9%) | `367.9 min` (-23.2%) |
| Live abort `max_seconds = 180` | `128/136` · `$47.88` (21.2%) | `329.7 min` (**-40.0%**) | `127/136` · `$40.33` (33.7%) | `316.2 min` (**-34.0%**) |
| Live abort `max_seconds = 240` | `128/136` · `$40.54` (33.3%) | `398.4 min` (**-27.5%**) | `122/136` · `$33.30` (45.2%) | `366.2 min` (-23.6%) |
| Live abort `max_steps = 20` | `127/136` · `$41.75` (31.3%) | `477.7 min` (-13.1%) | `126/136` · `$38.08` (37.4%) | `390.6 min` (-18.5%) |

Full token, wall-clock, and step sweeps: [abort-pro136.json](results/abort-pro136.json).

### Decision-model optimization strategies (`Jev` and `vllm-sr/d3`)

Four ways to extract more accuracy and savings from the decision model were benchmarked across SWE-bench Verified and SWE-bench Pro ([decision-opt-summary.json](results/decision-opt-summary.json), [experiment_decision.py](experiment_decision.py)):

| Experiment | Outcome | Hosted `jev-latest` | Self-hosted `vllm-sr/d3` | Action in `s2gate` |
| :--- | :--- | :--- | :--- | :--- |
| Frozen `score5` / `blend` / `hybrid` (`risk_mode`) | **Shipped** (`$0` extra calls) | `score5_risk` reaches `0.691` AUROC on Ver Inkling vs `0.638` `p_fails` | On `inkling-pro136` (`95%` recall, `127/130`), `score5` saves **34.4%** (`$39.89`) vs `23.1%` (`$46.76`) `p_fails` | `risk_mode`, `compute_risk`, `calibrate --risk-mode auto` |
| Per-file overflow scoring (`split_large_diffs`) | **Shipped** (opt-in) | Pro truncated `score5` `0.409 -> 0.600` (`mean`); Ver `p_fails` `0.677 -> 0.754` | Pro truncated `score5` `0.538 -> 0.622` (`mean`); Ver `0.692` ties single-call | `DecisionClient.score_attempt_by_file`, `split_large_diffs` |
| Swap-debiased pairwise `A vs B` (`compare_attempts`) | **Shipped** | Swap consistency `71.0%–75.0%`; `9/14` (`64.3%`) on 1-pass/1-fail Pro vs `6/14` `p_fails`; Ver `both_bad` AUROC `0.660` vs `0.500` | Swap consistency `81.8%–92.9%`; `9/14` (`64.3%`) on 1-pass/1-fail Pro vs `7/14` `p_fails`; Ver `neither` AUROC `0.753` vs `0.659` | `DecisionClient.compare_attempts`, `retry_threshold`, `retry_on_failure` |
| Mid-run step-10 progress (`check_progress`) | **Shipped (hosted-recommended)** | Pro (`n=219`) `progress_risk` **`0.734` AUROC**, `will_fail` `0.703` vs `0.457` step-10 tokens | Weak on `d3` (`n=166`): `will_fail` `0.588`, `progress_risk` `0.510` | `DecisionClient.score_progress`, `System1Guard.check_progress` |
| Replace frozen prompt with 6-question audit | **Rejected** | Mixed (`noisy_or` `0.607`/`0.665` on Ver, lower on Pro `0.683`/`0.586`) | Sharp drop (`quality` `0.414–0.515` vs `0.583–0.707` frozen) | `DecisionClient.score_attempt` prompt kept 100% frozen |

### Context-scaling study (`Jev`, `Decision-1`, `GPT-6 Luna`, `n = 320`)

To test whether sending larger or richer context improves static-diff scoring, we extracted clean pre-patch full files and repo tests from all `173/173` task Docker images plus cleaned session logs across all `320` submitted attempts (`92` Verified, `228` Pro; `0` errors across `7,358` live API calls, `$3.90` est. USD; [context-scaling-summary.json](results/context-scaling-summary.json)). Probed context ceilings were `~32,768` tokens (`90k` chars accepted, `100k` HTTP `400`/`422`) for `Jev` and `Decision-1`, and `200k+` chars (`69.5k` tokens) for `GPT-6 Luna` (`Gemini` returned HTTP `402` credits depleted):

| Context arm (`Luna` avg tok) | `Jev` Ver92 / Pro228 (`pf` / `sc5`) | `Decision-1` Ver92 / Pro228 (`pf` / `sc5`) | `GPT-6 Luna` Ver92 / Pro228 (`pf` / `sc5`) | Pro Inkling `95%` Recall Cloud Saved (`Jev` / `D1` / `Luna` `pf`) |
| :--- | :---: | :---: | :---: | :---: |
| `A0_diff_only` (`1.8k`) | `0.570`/`0.606` · `0.646`/`0.659` | `0.483`/`0.472` · `0.540`/`0.542` | `0.630`/`0.663` · `0.622`/`0.650` | `40.8%` / `38.3%` / `39.5%` |
| `A1_baseline_16k_12k` (`3.9k`) | `0.622`/`0.645` · `0.619`/`0.589` | `0.518`/`0.503` · `0.515`/`0.520` | `0.682`/`0.694` · `0.589`/`0.660` | `37.3%` / `32.7%` / `26.7%` |
| `A2_untrunc_40k` (`4.6k`) | `0.622`/`0.648` · `0.621`/`0.595` | `0.505`/`0.509` · `0.531`/`0.539` | `0.682`/`0.691` · `0.617`/`0.661` | `41.8%` / `31.1%` / `32.2%` |
| **`A3_full_files`** (`13.3k`) | `0.587`/`0.636` · `0.629`/`0.622` | `0.563`/`0.520` · `0.542`/`0.547` | `0.679`/`0.684` · **`0.649`**/`0.662` | **`44.6%`** / **`40.6%`** / **`43.5%`** |
| **`A9_post_patch_40k`** (`4.7k`) | `0.598`/`0.638` · **`0.640`/`0.643`** | `0.559`/`0.522` · `0.511`/**`0.557`** | **`0.703`**/`0.693` · `0.643`/`0.663` | `32.9%` / `31.3%` / `29.9%` |
| `A5_ctx40k_test_runs` (`5.9k`) | `0.604`/`0.645` · `0.494`/`0.572` | **`0.563`/`0.540`** · `0.542`/**`0.583`** | `0.650`/`0.689` · `0.576`/**`0.715`** | `32.6%` / `34.9%` / `35.5%` (`51.8%` `sc5`) |
| `A4_files_plus_tests` (`18.3k`) | `0.588`/`0.634` · `0.529`/`0.619` | – | `0.692`/`0.691` · `0.539`/`0.671` | `30.6%` / – / `25.8%` |
| `A8_kitchen_sink` (`18.9k`, `<=155k` ch) | `0.604`/`0.634` · `0.489`/`0.562` | – | `0.601`/`0.698` · `0.472`/`0.662` | `32.0%` / – / `27.5%` |

Three empirical conclusions govern `v0.6.1`: (1) **Focused code context helps modestly:** reconstructing `post_patch` windows (`context_mode="post_patch"`) or sending full changed files (`context_mode="full_file"` with larger `max_context_chars`) improves AUROC and Inkling calibration across all 3 providers at low extra cost; (2) **Truncated complex diffs aren't fixed by budget alone:** the `95` Pro attempts over `16k/12k` remained hard even at `40k–155k` chars (`p_fails` `0.35–0.49`), confirming multi-file intrinsic complexity rather than simple character cutoff; and (3) **Blanket context dumps hurt `p_fails`:** dumping matched repo tests, full transcripts, or `155k` kitchen-sink context diluted attention across both small classifiers and 200k-capable `GPT-6 Luna`, so defaults stay selective (`pre_patch` / opt-in `post_patch` / `full_file` rather than kitchen-sink prompts).

## Reproduce & records

The file names keep the slice sizes of the sample (30 and 60); the slices hold 28 and 29 usable tasks.

* `Qwen4-35B-A3B-FP8` (`n = 57`):
  * First half (`offset=0..29`, 28 tasks): [orchestrator-qwen4-offline30.json](results/orchestrator-qwen4-offline30.json)
  * Held-out half (`offset=30..59`, 29 tasks): [orchestrator-qwen4-offline30-holdout.json](results/orchestrator-qwen4-offline30-holdout.json)
  * Pooled (`n = 57`): [orchestrator-qwen4-offline60-pooled.json](results/orchestrator-qwen4-offline60-pooled.json)
* `Inkling-2-Mini` (`n = 57`, reusing the Opus 5.5 & pre-route baselines of the Qwen4 run):
  * First half (`offset=0..29`, 28 tasks): [orchestrator-inkling-offline30.json](results/orchestrator-inkling-offline30.json)
  * Held-out half (`offset=30..59`, 29 tasks): [orchestrator-inkling-offline30-holdout.json](results/orchestrator-inkling-offline30-holdout.json)
  * Pooled (`n = 57`): [orchestrator-inkling-offline60-pooled.json](results/orchestrator-inkling-offline60-pooled.json)
* `vllm-sr/d3` on the finished attempts of both runs: [rescore-d3-attempts.json](results/rescore-d3-attempts.json)
* `gpt-6-luna` on the same attempts: [rescore-luna-attempts.json](results/rescore-luna-attempts.json)
* Earlier run with network access in the agent sandboxes (`n = 60`, figures superseded, kept for the record): [orchestrator-qwen4-verified30.json](results/orchestrator-qwen4-verified30.json) · [orchestrator-qwen4-verified30-holdout.json](results/orchestrator-qwen4-verified30-holdout.json) · [orchestrator-qwen4-verified60-pooled.json](results/orchestrator-qwen4-verified60-pooled.json) · [orchestrator-verified30.json](results/orchestrator-verified30.json) · [orchestrator-verified30-holdout.json](results/orchestrator-verified30-holdout.json) · [orchestrator-verified60-pooled.json](results/orchestrator-verified60-pooled.json)
* Runner, task images, charts & offline unit tests: [benchmark_orchestrator.py](benchmark_orchestrator.py) · [arm_images.py](arm_images.py) · [rescore_attempts.py](rescore_attempts.py) · [plot_benchmarks.py](plot_benchmarks.py) · [test_orchestrator.py](../tests/test_orchestrator.py) · [test_orchestrator_benchmark.py](../tests/test_orchestrator_benchmark.py)

```bash
uv run --extra dev pytest -q tests/test_orchestrator.py tests/test_orchestrator_benchmark.py
uv run --with matplotlib python evals/plot_benchmarks.py
uv run python evals/benchmark_orchestrator.py --pool evals/results/orchestrator-qwen4-offline30.json evals/results/orchestrator-qwen4-offline30-holdout.json --output evals/results/orchestrator-qwen4-offline60-pooled.json
```

The run itself, on the ARM machine that serves the local model (`<tasks>` lists the 60 sampled task ids, `<task-repo>` is a checkout of the official task recipes):

```bash
# 1. Build and check the task images; writes arm-images/usable-tasks.txt
python evals/arm_images.py --dataset verified.parquet --task-repo <task-repo> --tasks <tasks> --out arm-images --workers 5 --retry-failed

# 2. One slice (offset 0, then 30), agents without network
python evals/benchmark_orchestrator.py --dataset verified.parquet --offset 0 --limit 30 \
  --s1-base http://127.0.0.1:8011/v1 --s1-model openai/qwen4-35b-a3b --s1-reasoning-effort low \
  --s1-steps 50 --s1-wall-time 450 --jobs 3 \
  --container-cli docker --image-arch arm64 --only-tasks arm-images/usable-tasks.txt \
  --max-usd 7.5 --output out/orchestrator-qwen4-offline30.json
```
