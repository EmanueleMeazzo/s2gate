"""Offline end-to-end tests for `s2gate.runner`, `s2gate.calibrate`, `judge`, `run`, and `calibrate`."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from conftest import FakeDecisionServer, decision_payload
from typer.testing import CliRunner

from s2gate.cli import app
from s2gate.monitor import JsonlEventSink

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _init_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, 'bad math'\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    return repo


def test_cli_judge_check_failed_checks_passed_worktree_and_errors(
    decision_server: FakeDecisionServer, monkeypatch, tmp_path: Path
) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setenv("COLUMNS", "240")

    # Broken working-tree edit -> fails verify -> exit code 2 without touching decision server
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a * b\n", encoding="utf-8")
    res_fail = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "Fix add",
            "--repo",
            str(repo),
            "--provider",
            "none",
            "--verify",
            f'"{sys.executable}" test_calc.py',
            "--json",
        ],
    )
    assert res_fail.exit_code == 2, res_fail.output
    parsed_fail = json.loads(res_fail.stdout)
    assert parsed_fail["decided_by"] == "check_failed"
    assert parsed_fail["should_escalate"] is True
    assert "bad math" in parsed_fail["verification"]["checks"][0]["stderr"]
    assert decision_server.requests == []

    # Working patch in a diff file verified cleanly inside detached worktree while repo is reset
    good_text = "def add(a: int, b: int) -> int:\n    return a + b\n"
    (repo / "calc.py").write_text(good_text, encoding="utf-8")
    diff_text = subprocess.run(
        ["git", "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    diff_file = tmp_path / "good.diff"
    diff_file.write_text(diff_text, encoding="utf-8")
    subprocess.run(["git", "checkout", "--", "calc.py"], cwd=repo, check=True)

    res_accept = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "Fix add",
            "--repo",
            str(repo),
            "--diff",
            str(diff_file),
            "--verify-in-worktree",
            "--verify",
            f'"{sys.executable}" test_calc.py',
            "--on-checks-pass",
            "accept",
            "--provider",
            "none",
        ],
    )
    assert res_accept.exit_code == 0, res_accept.output
    assert "checks_passed" in res_accept.output

    # Passing checks + on_checks_pass=continue queries decision model
    decision_server.reply(decision_payload(p_fails=0.12))
    res_dm = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "Fix add",
            "--repo",
            str(repo),
            "--diff",
            str(diff_file),
            "--verify-in-worktree",
            "--verify",
            f'"{sys.executable}" test_calc.py',
            "--on-checks-pass",
            "continue",
            "--provider",
            "vllm_systemone",
            "--threshold",
            "0.30",
        ],
    )
    assert res_dm.exit_code == 0, res_dm.output
    assert len(decision_server.requests) == 1

    # Missing diff file -> exit code 1
    bad_diff = runner.invoke(
        app,
        ["judge", "--goal", "Fix", "--repo", str(repo), "--diff", str(tmp_path / "missing.diff")],
    )
    assert bad_diff.exit_code == 1


def test_cli_run_local_accept_with_untracked_file_and_apply(monkeypatch, tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))

    s1_script = tmp_path / "s1_good.py"
    s1_script.write_text(
        "from pathlib import Path\n"
        "Path('helper.py').write_text('def plus(a, b):\\n    return a + b\\n', encoding='utf-8')\n"
        "Path('calc.py').write_text('from helper import plus\\ndef add(a: int, b: int) -> int:\\n    return plus(a, b)\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    s2_script = tmp_path / "s2_unused.py"
    s2_script.write_text("raise SystemExit(9)\n", encoding="utf-8")

    out_patch = tmp_path / "out.diff"
    events_log = tmp_path / "events.jsonl"
    res = runner.invoke(
        app,
        [
            "run",
            "--goal",
            "Fix add using helper",
            "--repo",
            str(repo),
            "--s1-cmd",
            f'"{sys.executable}" "{s1_script}"',
            "--s2-cmd",
            f'"{sys.executable}" "{s2_script}"',
            "--verify",
            f'"{sys.executable}" test_calc.py',
            "--on-checks-pass",
            "accept",
            "--provider",
            "none",
            "--events",
            str(events_log),
            "--output",
            str(out_patch),
            "--apply",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed["selected_system"] == "system1"
    assert parsed["escalated"] is False
    assert parsed["post_eval"]["decided_by"] == "checks_passed"
    assert "helper.py" in out_patch.read_text(encoding="utf-8")

    # Winning patch (including newly created untracked helper.py) was applied cleanly to repo
    subprocess.run([sys.executable, "test_calc.py"], cwd=repo, check=True)
    events = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines()]
    assert any(ev["event_type"] == "orchestrator_verify_done" for ev in events)

    # All temporary worktrees were cleaned up
    wt = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert wt.count("worktree ") == 1


def test_cli_run_check_failed_escalates_to_clean_s2_worktree_with_handoff(
    monkeypatch, tmp_path: Path
) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))

    s1_script = tmp_path / "s1_bad.py"
    s1_script.write_text(
        "from pathlib import Path\n"
        "Path('s1_junk.txt').write_text('junk', encoding='utf-8')\n"
        "Path('calc.py').write_text('def add(a: int, b: int) -> int:\\n    return a * b\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    s2_script = tmp_path / "s2_fix.py"
    s2_script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "assert not Path('s1_junk.txt').exists(), 'S2 worktree must start clean!'\n"
        "handoff = Path(os.environ['S2GATE_HANDOFF_FILE']).read_text(encoding='utf-8')\n"
        "assert 'bad math' in handoff\n"
        "assert os.environ['S2GATE_ESCALATION_DECIDED_BY'] == 'check_failed'\n"
        "Path('calc.py').write_text('def add(a: int, b: int) -> int:\\n    return a + b\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    res = runner.invoke(
        app,
        [
            "run",
            "--goal",
            "Fix add",
            "--repo",
            str(repo),
            "--s1-cmd",
            f'"{sys.executable}" "{s1_script}"',
            "--s2-cmd",
            f'"{sys.executable}" "{s2_script}"',
            "--verify",
            f'"{sys.executable}" test_calc.py',
            "--provider",
            "none",
            "--apply",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed["selected_system"] == "system2"
    assert parsed["escalated"] is True
    assert parsed["post_eval"]["decided_by"] == "check_failed"
    subprocess.run([sys.executable, "test_calc.py"], cwd=repo, check=True)
    assert not (repo / "s1_junk.txt").exists()


def test_cli_run_live_abort_via_s1_upstream_proxy(monkeypatch, tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.setenv("S2GATE_CONFIG", str(tmp_path / "missing.toml"))

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "id": "c1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 250},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        s1_script = tmp_path / "s1_proxy.py"
        s1_script.write_text(
            "import json, os, time, urllib.error, urllib.request\n"
            "url = os.environ['OPENAI_BASE_URL'] + '/chat/completions'\n"
            "req = urllib.request.Request(url, data=json.dumps({'messages': []}).encode(), headers={'Content-Type': 'application/json'})\n"
            "try:\n"
            "    urllib.request.urlopen(req, timeout=5)\n"
            "except urllib.error.HTTPError:\n"
            "    pass\n"
            "time.sleep(2.0)\n",
            encoding="utf-8",
        )
        s2_script = tmp_path / "s2_proxy_fix.py"
        s2_script.write_text(
            "import os\n"
            "from pathlib import Path\n"
            "assert os.environ['S2GATE_ESCALATION_DECIDED_BY'] == 'token_cap'\n"
            "Path('calc.py').write_text('def add(a: int, b: int) -> int:\\n    return a + b\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )

        events_log = tmp_path / "proxy-events.jsonl"
        res = runner.invoke(
            app,
            [
                "run",
                "--goal",
                "Fix add",
                "--repo",
                str(repo),
                "--s1-cmd",
                f'"{sys.executable}" "{s1_script}"',
                "--s2-cmd",
                f'"{sys.executable}" "{s2_script}"',
                "--s1-upstream",
                f"http://127.0.0.1:{port}/v1",
                "--max-tokens",
                "100",
                "--provider",
                "none",
                "--events",
                str(events_log),
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.stdout)
        assert parsed["selected_system"] == "system2"
        assert parsed["post_eval"]["decided_by"] == "token_cap"
        assert "live-abort" in parsed["post_eval"]["reason"]
        assert parsed["system1"]["completed"] is False
        events = [json.loads(ln) for ln in events_log.read_text(encoding="utf-8").splitlines()]
        assert any(ev["event_type"] == "orchestrator_s1_abort" for ev in events)
    finally:
        server.shutdown()
        server.server_close()


def test_cli_calibrate_pro_report_rescore_jsonl_and_errors(tmp_path: Path) -> None:
    pro_rep = ROOT / "evals" / "results" / "orchestrator-qwen4-pro136.json"
    d3_rescore = ROOT / "evals" / "results" / "rescore-pro-d3.json"

    res_pro = runner.invoke(
        app,
        ["calibrate", str(pro_rep), "--rescore", str(d3_rescore), "--json"],
    )
    assert res_pro.exit_code == 0, res_pro.output
    parsed_pro = json.loads(res_pro.stdout)
    assert parsed_pro["tasks"] == 136
    assert parsed_pro["has_labels"] is True
    assert parsed_pro["recommended_threshold"] is not None

    # Rich table mode without --json
    res_table = runner.invoke(app, ["calibrate", str(pro_rep)])
    assert res_table.exit_code == 0, res_table.output
    assert "Threshold Sweep" in res_table.output
    assert "Rules-Only Caps" in res_table.output

    # JsonlEventSink calibration without ground-truth resolved labels
    log_path = tmp_path / "events.jsonl"
    sink = JsonlEventSink(log_path)
    sink(
        {
            "event_type": "orchestrator_task_done",
            "payload": {
                "goal": "Fix a",
                "decided_by": "decision_model",
                "p_fails": 0.2,
                "tokens_out": 800,
                "s1_seconds": 30.0,
                "s2_usd": 0.0,
                "baseline_s2_usd": 0.40,
            },
        }
    )
    sink(
        {
            "event_type": "orchestrator_task_done",
            "payload": {
                "goal": "Fix b",
                "decided_by": "decision_model",
                "p_fails": 0.7,
                "tokens_out": 5000,
                "s1_seconds": 190.0,
                "s2_usd": 0.50,
                "baseline_s2_usd": 0.50,
            },
        }
    )
    res_jsonl = runner.invoke(app, ["calibrate", str(log_path), "--json"])
    assert res_jsonl.exit_code == 0, res_jsonl.output
    parsed_jsonl = json.loads(res_jsonl.stdout)
    assert parsed_jsonl["tasks"] == 2
    assert parsed_jsonl["has_labels"] is False
    assert parsed_jsonl["recommended_threshold"] is None

    assert runner.invoke(app, ["calibrate", str(tmp_path / "missing.json")]).exit_code == 1
    assert runner.invoke(app, ["calibrate", str(pro_rep), "--target-recall", "1.5"]).exit_code == 1


def test_doctor_reports_guard_and_verification_settings(monkeypatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[orchestrator]\n'
        'decision_provider = "none"\n'
        "max_system1_seconds = 180\n"
        "max_system1_steps = 40\n"
        'verify_commands = ["pytest -q"]\n'
        'on_checks_pass = "accept"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))
    monkeypatch.setenv("COLUMNS", "240")
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "time_cap=180s" in res.output
    assert "step_cap=40" in res.output
    assert "verify_checks=1 (on_pass=accept)" in res.output
