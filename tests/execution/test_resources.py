"""IBM resource inspection is read-only and strips account credentials."""

from types import SimpleNamespace

import pytest

from qc4c.execution import resources


def test_resource_report_uses_saved_profiles(monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")

    class Service:
        @staticmethod
        def saved_accounts():
            return {"test": {"token": "secret"}}

        def __init__(self, name):
            assert name == "test"

        def usage(self):
            return {"usage_remaining_seconds": 90, "usage_limit_seconds": 120}

        def instances(self):
            return [{"name": "instance", "region": "eu-de", "crn": "secret"}]

        def backends(self, **kwargs):
            assert kwargs == {"use_fractional_gates": False}
            return [
                SimpleNamespace(
                    name="ibm_test",
                    num_qubits=12,
                    status=lambda: SimpleNamespace(
                        operational=True, pending_jobs=3, status_msg="active"
                    ),
                )
            ]

    monkeypatch.setattr(runtime, "QiskitRuntimeService", Service)
    report = resources.inspect_ibm_resources()
    assert report["read_only"]
    assert report["accounts"][0]["usage"]["usage_remaining_seconds"] == 90
    assert report["accounts"][0]["backends"][0]["pending_jobs"] == 3
    assert "crn" not in report["accounts"][0]["instances"][0]
    assert "token" not in str(report)
