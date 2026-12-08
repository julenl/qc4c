"""Exact regression tests for the ErrorBudgetQC QST compatibility profile."""

import numpy as np
import pytest

from qc4c.adapters.qiskit.error_budget_qst import (
    partition_observable_qwc_round_robin,
    qst_clifford_proxies,
    qst_revision_schedule,
    qst_runtime_options,
)


def _case():
    qiskit = pytest.importorskip("qiskit")
    circuit = qiskit.QuantumCircuit(3)
    circuit.h(0)
    circuit.rz(0.37, 0)
    circuit.cx(0, 1)
    circuit.rz(0.81, 1)
    circuit.h(2)
    circuit.rz(-0.41, 2)
    circuit.cx(1, 2)
    circuit.rz(1.1, 2)
    observable = qiskit.quantum_info.SparsePauliOp.from_list(
        [("ZZI", 0.7), ("IXX", -0.4), ("XYZ", 0.2), ("ZII", 0.3)]
    )
    return circuit, observable


def _base_options():
    common = {
        "execution": {"init_qubits": True, "rep_delay": 0.00025},
        "dynamical_decoupling": {"enable": False},
    }
    return {
        "raw": common
        | {
            "resilience_level": 0,
            "twirling": {"enable_gates": False, "enable_measure": False},
            "resilience": {
                "measure_mitigation": False,
                "zne_mitigation": False,
                "pec_mitigation": False,
            },
        },
        "trex": common
        | {
            "resilience_level": 1,
            "twirling": {
                "enable_gates": False,
                "enable_measure": True,
                "num_randomizations": 32,
                "shots_per_randomization": 32,
            },
            "resilience": {
                "measure_mitigation": True,
                "zne_mitigation": False,
                "pec_mitigation": False,
                "measure_noise_learning": {
                    "num_randomizations": 32,
                    "shots_per_randomization": "auto",
                },
            },
        },
        "zne": common
        | {
            "resilience_level": 2,
            "twirling": {
                "enable_gates": True,
                "enable_measure": True,
                "num_randomizations": 32,
                "shots_per_randomization": 32,
            },
            "resilience": {
                "measure_mitigation": True,
                "zne_mitigation": True,
                "pec_mitigation": False,
                "measure_noise_learning": {
                    "num_randomizations": 32,
                    "shots_per_randomization": "auto",
                },
                "zne": {
                    "noise_factors": [1, 3, 5],
                    "extrapolator": ["exponential", "linear"],
                },
            },
        },
    }


def test_proxy_rng_selection_and_ideal_values_are_frozen():
    circuit, observable = _case()
    rows = qst_clifford_proxies(circuit, observable, 0.5)
    assert [row["perturbed_rz_instructions"] for row in rows] == [[], [3, 7]]
    np.testing.assert_allclose([row["ideal_hartree"] for row in rows], [0.5, 0.1], atol=1e-14)
    assert all(row["circuit"].num_qubits == circuit.num_qubits for row in rows)


def test_options_and_seeded_job_order_match_qst_protocol():
    circuit, observable = _case()
    base = _base_options()
    zne = qst_runtime_options(base, "zne", 512)
    assert zne["execution"] == {"init_qubits": True, "rep_delay": 0.00025}
    assert zne["twirling"]["shots_per_randomization"] == 16
    assert zne["resilience"]["zne"]["extrapolated_noise_factors"] == [0]
    molecules = {
        "O2": ({"offset_hartree": 0.5}, circuit, observable),
        "BeH2": ({"offset_hartree": 0.5}, circuit, observable),
    }
    jobs = qst_revision_schedule(molecules, base)
    assert [(job["kind"], job["molecule"], job["arm"]) for job in jobs] == [
        ("readout", "both", "readout"),
        ("target", "O2", "dd"),
        ("target", "BeH2", "dd"),
        ("target", "BeH2", "raw"),
        ("target", "O2", "raw"),
        ("target", "O2", "trex"),
        ("proxy", "O2", "trex"),
        ("target", "BeH2", "trex"),
        ("proxy", "BeH2", "trex"),
        ("target", "BeH2", "zne"),
        ("proxy", "BeH2", "zne"),
        ("target", "O2", "zne"),
        ("proxy", "O2", "zne"),
        ("target", "BeH2", "twirl"),
        ("proxy", "BeH2", "twirl"),
        ("target", "O2", "twirl"),
        ("proxy", "O2", "twirl"),
    ]
    assert len(jobs[0]["pubs"]) == 4
    assert len(jobs[6]["pubs"]) == 2


def test_round_robin_qwc_partition_is_exact_and_stable():
    qiskit = pytest.importorskip("qiskit")
    observable = qiskit.quantum_info.SparsePauliOp.from_list(
        [("II", 0.2), ("ZI", 0.3), ("IZ", -0.4), ("XX", 0.5), ("YY", 0.6)]
    )
    parts = partition_observable_qwc_round_robin(observable, 3)
    assert [part.to_list() for part in parts] == [
        [("XX", 0.5 + 0j), ("II", 0.2 + 0j)],
        [("ZI", 0.3 + 0j), ("IZ", -0.4 + 0j)],
        [("YY", 0.6 + 0j)],
    ]
    rebuilt = sum(parts[1:], parts[0]).simplify()
    np.testing.assert_allclose(rebuilt.to_matrix(), observable.to_matrix(), atol=1e-12)
