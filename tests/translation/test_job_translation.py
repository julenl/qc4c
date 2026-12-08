"""Universal job schema, lineage, persistence and plugin behavior."""

import json
from datetime import UTC, datetime

import pytest

from qc4c.translation import (
    JobRecord,
    TranslationContext,
    TranslationRegistry,
    WorkflowLineage,
    load_job_record,
    retrieve_job,
    save_job_record,
    translate_job,
)


class FakeConfiguration:
    def to_dict(self):
        return {"backend_name": "fake_backend", "simulator": False, "num_qubits": 127}


class FakeBackend:
    __module__ = "qiskit.providers.fake"
    name = "fake_backend"

    def configuration(self):
        return FakeConfiguration()


class FakeResult:
    __module__ = "qiskit.result"
    date = datetime(2026, 1, 2, tzinfo=UTC)

    def to_dict(self):
        return {
            "success": True,
            "status": "COMPLETED",
            "results": [{"data": {"counts": {"0": 10}}}],
        }


class FakeJob:
    __module__ = "qiskit_ibm_runtime.fake"

    def __init__(self):
        self.result_calls = 0
        self.inputs = {
            "options": {"default_shots": 1024, "token": "must-not-survive"},
            "precision": 0.03125,
        }
        self.creation_date = datetime(2026, 1, 1, tzinfo=UTC)
        self.session_id = "session-1"
        self.tags = ["chemistry"]

    def job_id(self):
        return "job-123"

    def status(self):
        return "DONE"

    def backend(self):
        return FakeBackend()

    def metrics(self):
        return {
            "timestamps": {"running": "2026-01-01T00:01:00Z"},
            "usage": {"quantum_seconds": 12.5},
        }

    def result(self):
        self.result_calls += 1
        return FakeResult()


def test_lineage_models_manual_and_driver_workflows():
    manual = WorkflowLineage.manual_circuit(framework="qiskit", name="bell")
    assert manual.to_dict()["nodes"][0]["origin"] == "manual"
    generated = WorkflowLineage.driver_generated(
        driver="PySCFDriver", framework="qiskit", molecule={"formula": "H2"}
    )
    assert [node["kind"] for node in generated.nodes] == [
        "molecular_input",
        "chemistry_driver",
        "electronic_problem",
        "circuit",
    ]
    assert len(generated.edges) == 3
    with pytest.raises(ValueError, match="parents"):
        generated.add("mapping", parents=("missing",))


def test_fake_runtime_job_is_nonblocking_redacted_and_portable(tmp_path):
    job = FakeJob()
    context = TranslationContext(
        lineage=WorkflowLineage.driver_generated(
            driver="PySCFDriver", framework="qiskit"
        ).to_dict(),
        scientific={"molecule": {"formula": "H2"}},
        annotations={"campaign": "test"},
    )
    record = translate_job(job, context=context, output="record")
    assert isinstance(record, JobRecord)
    assert job.result_calls == 0
    assert record.identity["native_job_id"] == "job-123"
    assert record.lifecycle["status"] == "completed"
    assert record.execution["target"]["kind"] == "hardware"
    assert record.execution["options"]["precision"] == 0.03125
    assert record.native["job"]["inputs"]["options"]["token"] == {"$redacted": True}
    assert record.capture["result_policy"] == "not_requested"
    assert any("redacted" in issue["reason"] for issue in record.capture["issues"])

    path = save_job_record(record, tmp_path / "job.json")
    assert path.read_bytes().isascii()
    assert load_job_record(path).to_dict() == record.to_dict()
    with pytest.raises(FileExistsError):
        save_job_record(record, path)


def test_result_capture_is_explicit_and_mybm_is_a_lossy_projection():
    job = FakeJob()
    record = translate_job(job, include_result=True, output="record")
    assert job.result_calls == 1
    assert record.results["available"]
    assert record.native["result"]["success"] is True
    projection = translate_job(job, result=FakeResult(), output="mybm-v2")
    assert job.result_calls == 1
    assert set(projection) == {
        "schema_version",
        "system",
        "transpilation",
        "backend_snapshot",
        "execution",
        "result",
        "_qc4c_translation",
    }
    assert projection["_qc4c_translation"]["lossy_projection"]
    json.dumps(projection, allow_nan=False)
    legacy = translate_job(job, result=FakeResult(), output="mybm-legacy")
    assert set(legacy) == {"Properties", "Results"}
    assert legacy["Properties"]["runtime"] is True
    assert legacy["Results"]["JobIDs"] == ["job-123"]


def test_retrieval_requires_explicit_service_and_marks_source():
    job = FakeJob()

    class Service:
        def __init__(self):
            self.requested = []

        def job(self, job_id):
            self.requested.append(job_id)
            return job

    service = Service()
    record = retrieve_job("job-123", service=service, output="record")
    assert service.requested == ["job-123"]
    assert record.capture["source"] == "retrieved"
    with pytest.raises(TypeError, match="service"):
        retrieve_job("job-123", service=object())


def test_registry_rejects_collisions_and_accepts_independent_plugins():
    class Format:
        name = "minimal"

        def export(self, record):
            return {"id": record.record_id}

    registry = TranslationRegistry()
    formatter = Format()
    registry.register_format(formatter)
    assert registry.formatter("minimal") is formatter
    with pytest.raises(ValueError, match="already"):
        registry.register_format(formatter)
    with pytest.raises(ValueError, match="Unknown"):
        registry.translator("missing")


def test_job_record_rejects_unknown_status_and_fields():
    with pytest.raises(ValueError, match="status"):
        JobRecord(
            identity={"framework": "future", "native_type": "future.Job"},
            lifecycle={"status": "invented"},
            execution={},
        )
    record = translate_job(FakeJob(), output="record").to_dict()
    record["unexpected"] = True
    with pytest.raises(ValueError, match="Unknown job-record"):
        JobRecord.from_dict(record)
