# Contributing to s2gate

Bug reports, fixes and measurements with other models are welcome. Open an issue first for anything larger than a small fix, so the direction can be agreed before you write the code.

## Set up

```bash
git clone https://github.com/EmanueleMeazzo/s2gate
cd s2gate
uv sync --locked --extra dev
```

## Before you open a pull request

```bash
uv run ruff check src tests evals
uv run mypy
uv run pytest -q
```

CI runs the same three commands on Linux and Windows with Python 3.11, 3.12 and 3.13, and builds the package.

- **Tests run offline.** No test calls a model, a decision endpoint or a container. `tests/conftest.py` has a fake decision endpoint (`FakeDecisionServer`); use it for anything that talks to a decision model.
- **Say what changed in `CHANGELOG.md`**, under "Unreleased". A change that breaks existing callers or config files goes under "Breaking" with what to do about it. Breaking changes are acceptable before 1.0, undocumented ones are not.
- **Keep the published figures reproducible.** `tests/test_orchestrator_benchmark.py` recomputes every summary in `evals/results` from its saved records. If your change alters one, that is either a bug or a change to say out loud in the pull request.

## Where things are

| Path | What it holds |
| --- | --- |
| `src/s2gate/orchestrator.py` | The gate: local attempt, verdict, cloud model when needed |
| `src/s2gate/backends/decision.py` | The decision-model client and the table of providers |
| `src/s2gate/config.py`, `cli.py` | Settings, workspace trust, the `s2gate` commands |
| `src/s2gate/monitor.py` | The terminal view and the event log |
| `evals/` | The benchmark harness, its saved results and the reports written from them |

## Adding a decision provider

Add one `ProviderSpec` to `PROVIDERS` in `src/s2gate/backends/decision.py`, and its name to the `DecisionProvider` type above it. A provider that speaks an existing wire format (`systemone`, `google`, `openai`) needs nothing else; a new format also needs its request and reply handled in `DecisionClient`. Add a test with `FakeDecisionServer` that checks the URL, the key header and the parsed probabilities, and say in the pull request whether you checked it against the live endpoint.

## Benchmark changes

Runs cost money and take hours, so results are committed as JSON under `evals/results` and every figure in the README is computed from those files. If you add a run, add its report file, state the models, limits and task list in `evals/orchestrator.md`, and keep agent sandboxes without network access (the harness default).
