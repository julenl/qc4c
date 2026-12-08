"""Real local Qiskit job and circuit retention checks."""

import base64
import io
import json

import pytest

pytest.importorskip("qiskit_aer")

from qiskit import QuantumCircuit, qpy
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

from qc4c.translation import TranslationContext, WorkflowLineage, translate_job

pytestmark = pytest.mark.integration


def test_aer_job_result_and_circuit_are_retained_without_pickle():
    circuit = QuantumCircuit(2, 2, name="bell")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    job = AerSimulator().run(circuit, shots=32, seed_simulator=7)
    record = translate_job(
        job,
        result=job.result(),
        context=TranslationContext(
            lineage=WorkflowLineage.manual_circuit(framework="qiskit", name="bell").to_dict(),
            program={"circuits": [circuit], "transpilation": {"optimization_level": 0}},
        ),
        capture_backend="full",
        output="record",
    )
    assert record.identity["framework"] == "qiskit"
    assert record.lifecycle["status"] == "completed"
    assert record.execution["target"]["kind"] == "simulator"
    assert record.native["result"]["success"]
    assert record.results["standardized"]["counts"][0]
    reference = record.program["circuits"][0]
    assert list(record.artifacts) == [reference["$artifact"]]
    snapshot = record.artifacts[reference["$artifact"]]
    assert snapshot["openqasm3"].startswith("OPENQASM 3")
    restored = qpy.load(io.BytesIO(base64.b64decode(snapshot["qpy_base64"])))
    assert restored[0] == circuit
    json.dumps(record.to_dict(), allow_nan=False)


def test_estimator_values_are_only_called_energy_with_scientific_context():
    circuit = QuantumCircuit(1)
    job = StatevectorEstimator().run([(circuit, SparsePauliOp("Z"))])
    result = job.result()
    generic = translate_job(job, result=result)
    assert generic.results["standardized"]["expectation_values"] == [1.0]
    assert "energy" not in generic.results["standardized"]
    energy = translate_job(
        job,
        result=result,
        context=TranslationContext(scientific={"observable_role": "electronic_energy"}),
    )
    assert energy.results["standardized"]["energy"] == 1.0
    assert energy.results["standardized"]["energy_role"] == "electronic_energy"
