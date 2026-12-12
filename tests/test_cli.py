import os
import subprocess
import sys
import json


def run(*args, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace"
    return subprocess.run([sys.executable, "-m", "pnp_api", *args],
                          capture_output=True, text=True, cwd=cwd or "/workspace",
                          env=env)


def _payload():
    return {
        "label": "cli-case",
        "species": [
            {"name": "Na", "charge": 1, "diffusivity_m2_s": 1e-9,
             "partition_segments": [{"x0": 0, "x1": 1, "coefficient": 1.0}]},
            {"name": "Cl", "charge": -1, "diffusivity_m2_s": 1e-9,
             "partition_segments": [{"x0": 0, "x1": 1, "coefficient": 0.1}]},
        ],
        "left": {"concentrations": [10, 10]},
        "right": {"concentrations": [10, 10], "potential_v": 0.2},
        "mesh": {"nodes": 801, "points_per_debye": 1.0},
    }


def test_cli_solve_prints_report(tmp_path):
    p = tmp_path / "problem.json"
    ledger = tmp_path / "ledger.jsonl"
    p.write_text(json.dumps(_payload()))
    proc = run("solve", str(p), "--ledger", str(ledger))
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["problem"]["label"] == "cli-case"
    assert report["acceptance"]["all_passed"]["pass"] is True
    assert ledger.exists()


def test_cli_solve_writes_out_file(tmp_path):
    p = tmp_path / "problem.json"
    out = tmp_path / "report.json"
    p.write_text(json.dumps(_payload()))
    proc = run("solve", str(p), "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    assert json.loads(out.read_text())["input_hash"]


def test_cli_solve_reports_invalid_spec(tmp_path):
    p = tmp_path / "bad.json"
    body = _payload()
    body["species"][0]["diffusivity_m2_s"] = -1
    p.write_text(json.dumps(body))
    proc = run("solve", str(p))
    assert proc.returncode == 2
    assert "error:" in proc.stderr


def test_cli_verify_detects_tamper(tmp_path):
    p = tmp_path / "problem.json"
    ledger = tmp_path / "ledger.jsonl"
    p.write_text(json.dumps(_payload()))
    assert run("solve", str(p), "--ledger", str(ledger)).returncode == 0
    ok = run("verify", "--ledger", str(ledger))
    assert ok.returncode == 0
    assert json.loads(ok.stdout)["ok"] is True

    # Edit one record; verify must fail with a non-zero status.
    lines = ledger.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["report"]["actor"] = "mallory"
    lines[0] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    ledger.write_text("\n".join(lines) + "\n")
    bad = run("verify", "--ledger", str(ledger))
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["ok"] is False
