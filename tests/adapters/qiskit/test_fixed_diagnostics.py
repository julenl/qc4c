"""Frozen diagnostic artifacts, Clifford controls and exact QWC partitions."""

import json

import numpy as np
import pytest

from qc4c.adapters.qiskit.fixed_diagnostics import (
    PLAN_KIND,
    clifford_proxies,
    freeze_diagnostic_case,
    freeze_diagnostic_job,
    partition_observable_qwc,
    prepare_diagnostic_replay,
    validate_diagnostic_plan,
)


def test_partition_is_disjoint_exact_and_group_preserving():
    qiskit = pytest.importorskip("qiskit")
    observable = qiskit.quantum_info.SparsePauliOp.from_list(
        [("II", 0.2), ("ZI", 0.3), ("IZ", -0.4), ("XX", 0.5), ("YY", 0.6)]
    )
    parts = partition_observable_qwc(observable, 3)
    terms = [label for part in parts for label, _ in part.to_list()]
    assert sorted(terms) == sorted(label for label, _ in observable.to_list())
    assert len(terms) == len(set(terms))
    rebuilt = sum(parts[1:], parts[0]).simplify()
    np.testing.assert_allclose(rebuilt.to_matrix(), observable.to_matrix(), atol=1e-12)


def test_clifford_controls_preserve_layout_and_have_exact_values():
    qiskit = pytest.importorskip("qiskit")
    circuit = qiskit.QuantumCircuit(2)
    circuit.h(0)
    circuit.rz(0.37, 0)
    circuit.cx(0, 1)
    observable = qiskit.quantum_info.SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 0.5)])
    controls = clifford_proxies(circuit, observable, count=2, seed=7)
    assert len(controls) == 2
    assert all(row["circuit"].num_qubits == 2 for row in controls)
    assert controls[0]["pauli_expectations"] != controls[1]["pauli_expectations"]


def test_clifford_controls_compact_sparse_physical_layout():
    qiskit = pytest.importorskip("qiskit")
    circuit = qiskit.QuantumCircuit(20)
    circuit.h(3)
    circuit.rz(0.37, 3)
    circuit.cx(3, 17)
    label = ["I"] * 20
    label[-1 - 3] = "Z"
    label[-1 - 17] = "Z"
    observable = qiskit.quantum_info.SparsePauliOp("".join(label))
    controls = clifford_proxies(circuit, observable, count=1, seed=7)
    assert controls[0]["circuit"].num_qubits == 20
    assert controls[0]["physical_qubits"] == [3, 17]


def test_frozen_plan_validates_digests_options_and_budget(tmp_path):
    qiskit = pytest.importorskip("qiskit")
    circuit = qiskit.QuantumCircuit(1)
    circuit.rz(0.0, 0)
    observable = qiskit.quantum_info.SparsePauliOp("Z")
    case = freeze_diagnostic_case(
        tmp_path,
        case_id="raw-1",
        circuit=circuit,
        observable=observable,
        options={"default_shots": 128, "resilience_level": 0},
        max_execution_time=20,
    )
    plan = {
        "schema_version": 1,
        "kind": PLAN_KIND,
        "account": "profile",
        "backend": "ibm_test",
        "budget_seconds": 30,
        "cases": [case],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert validate_diagnostic_plan(path)["cases"][0]["id"] == "raw-1"
    (tmp_path / case["circuit"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        validate_diagnostic_plan(path)


def test_schema_v2_supports_estimator_and_sampler_multi_pubs(tmp_path):
    qiskit = pytest.importorskip("qiskit")
    estimator_circuit = qiskit.QuantumCircuit(1)
    estimator_circuit.rz(0.0, 0)
    observable = qiskit.quantum_info.SparsePauliOp("Z")
    estimator = freeze_diagnostic_job(
        tmp_path,
        job_id="estimator",
        primitive="estimator",
        pubs=[
            {"circuit": estimator_circuit, "observable": observable},
            {"circuit": estimator_circuit, "observable": observable},
        ],
        options={"default_shots": 128, "resilience_level": 0},
        max_execution_time=20,
    )
    sampler_circuit = qiskit.QuantumCircuit(1, 1)
    sampler_circuit.measure(0, 0)
    sampler = freeze_diagnostic_job(
        tmp_path,
        job_id="sampler",
        primitive="sampler",
        pubs=[{"circuit": sampler_circuit}, {"circuit": sampler_circuit}],
        options={"default_shots": 128},
        max_execution_time=10,
    )
    plan = {
        "schema_version": 2,
        "kind": PLAN_KIND,
        "account": "profile",
        "backend": "ibm_test",
        "budget_seconds": 30,
        "jobs": [estimator, sampler],
    }
    path = tmp_path / "plan-v2.json"
    path.write_text(json.dumps(plan))
    validated = validate_diagnostic_plan(path)
    assert [job["primitive"] for job in validated["jobs"]] == ["estimator", "sampler"]
    receipt = tmp_path / estimator["destination"] / "job.json"
    receipt.parent.mkdir()
    receipt.write_text('{"id": "previous-job"}')
    destination = tmp_path / "second-window"
    replay = prepare_diagnostic_replay(path, destination)
    assert validate_diagnostic_plan(replay) == plan
    expected = {path.name} | {pub["circuit"] for job in plan["jobs"] for pub in job["pubs"]}
    assert {
        file.relative_to(destination).as_posix()
        for file in destination.rglob("*")
        if file.is_file()
    } == expected
    with pytest.raises(FileExistsError, match="already exists"):
        prepare_diagnostic_replay(path, destination)
