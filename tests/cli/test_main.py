"""Command-line help and installed module entry point."""

import json
import subprocess
import sys
from importlib.metadata import version

import pytest

from qc4c.cli.main import main


def test_help(capsys):
    assert main([]) == 0
    assert "Quantum Computing for Chemistry" in capsys.readouterr().out


def test_module_version():
    result = subprocess.run(
        [sys.executable, "-m", "qc4c", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == f"qc4c {version('qc4c')}"


@pytest.mark.parametrize(
    ("configuration", "message"),
    [
        ({"molecule": []}, "The molecule setting must be a JSON object or null."),
        ({"method": {"kind": 42}}, "Calculation method kind must be a string."),
    ],
)
def test_solve_reports_invalid_settings(tmp_path, capsys, configuration, message):
    source = tmp_path / "input.json"
    source.write_text(json.dumps(configuration), encoding="utf-8")
    output = tmp_path / "run.json"

    with pytest.raises(SystemExit) as exc:
        main(["solve", str(source), "--output", str(output)])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_resources_human_and_json(monkeypatch, capsys):
    report = {
        "observed_at_utc": "2026-11-30T12:00:00+00:00",
        "read_only": True,
        "accounts": [
            {
                "profile": "research",
                "instances": [],
                "usage": {"usage_remaining_seconds": 600, "usage_limit_seconds": 1200},
                "backends": [
                    {
                        "name": "ibm_test",
                        "num_qubits": 10,
                        "operational": True,
                        "pending_jobs": 2,
                        "status": "active",
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr("qc4c.inspect_ibm_resources", lambda accounts, backends: report)
    assert main(["resources", "--account", "research"]) == 0
    output = capsys.readouterr().out
    assert "10.0 min remaining" in output
    assert "ibm_test" in output and "queue    2" in output
    assert main(["resources", "--json"]) == 0
    assert '"read_only": true' in capsys.readouterr().out
