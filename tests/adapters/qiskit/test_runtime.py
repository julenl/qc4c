"""Runtime execution policies tested without accounts, network or submitted jobs."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qiskit_ibm_runtime")

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp

from qc4c import VQE, MolecularExperiment
from qc4c.adapters.qiskit import runtime
from qc4c.execution.backend import Backend

pytestmark = pytest.mark.integration


class FakeJob:
    session_id = "session-test"

    def job_id(self):
        return "job-test"

    def metrics(self):
        return {"usage": {"quantum_seconds": 0.25}}

    def result(self):
        data = SimpleNamespace(evs=np.array([0.5]), stds=np.array([0.125]))
        return [SimpleNamespace(data=data, metadata={"fake": True})]


class FakeEstimator:
    instances = []

    def __init__(self, mode, options):
        self.mode = mode
        self.options = options
        self.calls = []
        self.__class__.instances.append(self)

    def run(self, pubs, precision):
        self.calls.append((pubs, precision))
        return FakeJob()


class FakeSession:
    instances = []

    def __init__(self, backend, max_time=None):
        self.backend = backend
        self.max_time = max_time
        self.closed = False
        self.__class__.instances.append(self)

    def close(self):
        self.closed = True


class FakeService:
    instances = []

    def __init__(self, name=None):
        self.name = name
        self.request = None
        self.__class__.instances.append(self)

    def backend(self, name, instance=None):
        self.request = (name, instance)
        return GenericBackendV2(2, basis_gates=["rz", "sx", "x", "cx"])


@pytest.fixture(autouse=True)
def fake_runtime(monkeypatch):
    FakeEstimator.instances.clear()
    FakeSession.instances.clear()
    FakeService.instances.clear()
    monkeypatch.setattr(
        runtime,
        "_runtime_classes",
        lambda: (FakeService, FakeSession, FakeEstimator),
    )


def settings(**changes):
    values = {
        "name": "hardware",
        "runtime_backend": "ibm_test",
        "runtime_account": "profile",
        "runtime_instance": "instance",
        "shots": 64,
        "transpilation": "backend",
    }
    values.update(changes)
    return Backend(**values)


def circuit_and_observable():
    circuit = QuantumCircuit(1)
    parameter = Parameter("theta")
    circuit.ry(parameter, 0)
    return circuit, SparsePauliOp("Z")


def test_job_mode_submits_standalone_estimator_jobs():
    circuit, observable = circuit_and_observable()
    evaluator = runtime.RuntimeEvaluator(settings(), circuit, observable)
    result = evaluator.evaluate([0.0])
    assert not FakeSession.instances
    assert FakeEstimator.instances[0].mode is evaluator.backend
    assert FakeService.instances[0].request == ("ibm_test", "instance")
    assert result["native"]["execution_mode"] == "job"
    assert result["native"]["job_id"] == "job-test"
    assert result["native"]["precision"] == pytest.approx(0.125)


def test_session_and_per_evaluation_transpilation_are_explicit():
    circuit, observable = circuit_and_observable()
    evaluator = runtime.RuntimeEvaluator(
        settings(
            execution_mode="session",
            session_max_time="20m",
            transpilation_policy="per_evaluation",
            seed_transpiler_policy="sequence",
            seed_transpiler=9,
            refresh_target_each_evaluation=True,
        ),
        circuit,
        observable,
    )
    first = evaluator.evaluate([0.0])
    second = evaluator.evaluate([0.1])
    assert evaluator.compile_count == 2
    assert len(FakeService.instances) == 1
    assert first["native"]["transpilation"]["target_refreshed"]
    assert (
        first["native"]["transpilation"]["seed_transpiler"]
        != second["native"]["transpilation"]["seed_transpiler"]
    )
    assert FakeEstimator.instances[0].mode is FakeSession.instances[0]
    assert FakeSession.instances[0].max_time == "20m"
    evaluator.close()
    assert FakeSession.instances[0].closed


def test_complete_vqe_session_workflow_uses_runtime_jobs_and_closes_session():
    experiment = MolecularExperiment(
        backend=settings(execution_mode="session"),
        method=VQE(optimizer="COBYLA", maxiter=3, final_evaluation=False),
    )
    run = experiment.solve()
    assert run["status"] == "completed"
    assert run["resolved"]["backend"]["execution_mode"] == "session"
    assert run["evaluations"][0]["native"]["job_id"] == "job-test"
    assert FakeSession.instances[0].closed


def test_vqe_closes_runtime_session_when_estimator_fails(monkeypatch):
    def fail_run(self, pubs, precision):
        raise RuntimeError("estimator failed")

    monkeypatch.setattr(FakeEstimator, "run", fail_run)
    experiment = MolecularExperiment(
        backend=settings(execution_mode="session"),
        method=VQE(optimizer="COBYLA", maxiter=3, final_evaluation=False),
    )

    with pytest.raises(RuntimeError, match="estimator failed"):
        experiment.solve()

    assert experiment.runs[-1]["status"] == "failed"
    assert FakeSession.instances[0].closed
