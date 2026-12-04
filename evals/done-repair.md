# Does Stop-time Done-Audit improve end-to-end SWE-bench Hard repairs?

**Negative result for frontier-on-frontier Stop-time review: running Claude Opus 5.5 alone solved 24/30 (80.0%) for $14.30 (`$14.30` LiteLLM meter, `0` errors), strictly dominating `GPT-6.2 Sol` (`20/30 @ $15.96`) + Claude Opus 5.5 Stop-time Done-Audit (`22/30 @ $22.04–$30.98`, `+2` vs Sol alone, exact McNemar `p = 0.500`).** Pairing two frontier models at Stop time added `+$6.08` to `+$15.02` in review + repair spend while still falling 2 tasks behind running the stronger model directly from scratch, with `0` tasks solved exclusively by `GPT-6.2 Sol` (`Sol ∪ Opus = 24/30`). This finding motivated pivoting from the earlier Corpus Callosum architecture toward **s2gate** (**System 1 / Decision / System 2 Orchestration**) ([orchestrator.md](orchestrator.md)).

## Six-arm comparison (`n = 30` SWE-bench Hard)

The first five arms share the exact same 30 `GPT-6.2 Sol` baseline trajectories (configured `step_limit = 60`, `cost_limit = 1.5`, `600 s` wall-time cap; 20 passing, 10 failing). For each blocked completion, the benchmark destroys the original baseline container after extracting its diff, starts a fresh task container, applies the saved diff cleanly, restores the saved `mini-swe-agent` message history with the reviewer's structured feedback injected, resumes agent execution (configured extra `step_limit = 25`, `cost_limit = 0.8`, `300 s` wall-time cap; unrecorded `/tmp` files or shell state outside git are not carried over), and runs the official SWE-bench test grader. The sixth arm (`opus_only`) runs Claude Opus 5.5 directly from scratch with the same `step_limit = 60` (`cost_limit = 2.5`, `600 s` wall-time cap). Reported USD totals are post-hoc list-price estimates computed from recorded token counts (`$2/$10` per MTok for `GPT-6.2 Sol`, `$4/$20` for Claude Opus 5.5), so individual runs that finish mid-step or differ from LiteLLM's internal meter can exceed their nominal `cost_limit`.

| Arm | Model / Reviewer mode | Resolved | Saved | Regressed | Blocked | False alarms (`r = 20`) | Veto precision (`tp / blk`) | McNemar `p` vs `baseline` | Total USD |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | Single agent (`GPT-6.2 Sol`) | 20/30 (66.7%) | 0 | 0 | 0 | 0/20 (0.0%) | — | — | $15.96 |
| `callosum_self` | `GPT-6.2 Sol` diff-only | 20/30 (66.7%) | 1 | **1** | 12 | 9/20 (45.0%) | 3/12 (25.0%) | 1.000 | $22.43 |
| `callosum_verify_self` | `GPT-6.2 Sol` read-only verifier | 20/30 (66.7%) | 0 | 0 | 12 | 7/20 (35.0%) | 5/12 (41.7%) | 1.000 | $29.41 |
| `callosum_cross` | Claude Opus 5.5 diff-only | 22/30 (73.3%) | 2 | 0 | 4 | 1/20 (5.0%) | 3/4 (75.0%) | 0.500 | $22.04 |
| `callosum_verify_cross` | Claude Opus 5.5 read-only verifier | 22/30 (73.3%) | 2 | 0 | 4 | 1/20 (5.0%) | 3/4 (75.0%) | 0.500 | $30.98 |
| **`opus_only`** | **Single agent (Claude Opus 5.5)** | **24/30 (80.0%)** | — | — | — | — | — | **0.125** | **$14.30** |

## Complementarity & statistical findings

* **Why frontier-on-frontier Stop-audit lost:** Comparing `baseline` (`GPT-6.2 Sol`, 20/30) against `opus_only` (Claude Opus 5.5, 24/30) on the same 30 Hard tasks yields `Both = 20`, **`Sol only = 0`**, `Opus only = 4` (`django__django-10554`, `pylint-dev__pylint-8898`, `pytest-dev__pytest-10356`, `sympy__sympy-14248`), `Neither = 6` -> **`Sol ∪ Opus = 24/30`** (`+0` above Opus alone; exact McNemar `p = 0.125`). Stop-time review recovered 2 of those 4 Opus-only tasks (`pytest-dev__pytest-10356`, plus `django__django-10554` in verifier mode) while costing 54%–117% more than running Opus 5.5 directly.

* **Cross-model review eliminates self-critique false-alarm noise.** On the 20 baseline-passing Hard tasks, `callosum_cross` blocked **1/20 (5.0%)** versus **9/20 (45.0%)** for `callosum_self` (`8` self-only vs `0` cross-only discordant passing tasks; **exact paired McNemar `p = 0.0078`**). With live read-only container execution, `callosum_verify_cross` blocked **1/20 (5.0%)** versus **7/20 (35.0%)** for `callosum_verify_self` (`7` vs `1` discordant passing tasks; `p = 0.0703`). Because `callosum_self` burned repair retries on 9 passing tasks, diff-only `callosum_cross` was also **cheaper** overall (`$22.04` vs `$22.43`).
* **Higher veto precision.** `75.0%` (`3/4`) of blocks issued by `callosum_cross` and `callosum_verify_cross` targeted genuinely failing baseline patches, versus `25.0%` (`3/12`) for `callosum_self` and `41.7%` (`5/12`) for `callosum_verify_self`.
* **Statistical power on net resolution.** With `n = 30` Hard tasks (`10` baseline failures available to rescue), a `+2` net gain with `0` regressions has an exact two-sided McNemar `p = 0.500`; both cross-model configurations independently achieved `+2` net saved with zero regressions, whereas both self-review configurations remained at `0` net gain.

## Case studies & complementary verification

* **`django__django-10554` (saved by `callosum_verify_cross` only):** Both `callosum_cross` (p=0.92) and `callosum_verify_cross` (p=0.93) detected the bug and blocked. Diff-only repair failed without concrete SQL reproduction output; `callosum_verify_cross` copied HEAD to `/tmp/orig`, reproduced six failing `values_list(...).order_by(...)` queries on SQLite showing identical `DatabaseError` failures against HEAD, and supplied those exact tracebacks so the resumed repair succeeded.
* **`pytest-dev__pytest-10356` (saved by both cross-model arms):** Both `callosum_cross` (`p=0.85`) and `callosum_verify_cross` (`p=0.80`) caught that reverse-MRO mark collection preferred lower-priority base classes (`list(get_unpacked_marks(C)) == [B, A, C]`), allowing the agent to fix MRO precedence cleanly.
* **`sympy__sympy-13852` (saved by `callosum_cross`):** Caught at `p=0.72` in diff-only cross-model review and fixed on resume.
* **`sphinx-doc__sphinx-9229` (single cross-model false alarm, still passed):** Blocked at `p=0.80` / `0.88` because 3 existing `GenericAlias` tests failed in the pre-test-patch container (later updated by SWE-bench's held-out test patch); the agent adapted and still passed grading.
* **`django__django-16560` (sole regression, `callosum_self`):** A false alarm on a passing baseline patch (`p=0.93`) pushed `GPT-6.2 Sol` into rewriting a working fix into a failing one (`regressed=1`).

## Records

* 30-task diff-only results & summary: [done-repair-hard-gpt62sol.json](results/done-repair-hard-gpt62sol.json)
* 30-task Read-Only Verifier replay & summary: [done-verify-repair-hard-gpt62sol.json](results/done-verify-repair-hard-gpt62sol.json)
* 30-task Claude Opus 5.5 single-agent results: [done-repair-hard-opus55.json](results/done-repair-hard-opus55.json)
