"""Exact compatibility helpers for the ErrorBudgetQC QST acquisition protocol."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from math import ceil, pi, sqrt
from pathlib import Path

import numpy as np

QST_ARMS = ("raw", "dd", "twirl", "trex", "zne")
QST_PROXY_ARMS = ("twirl", "trex", "zne")
QST_SEED = 106440
QST_ESTIMATES = {"O2": (6, 6, 6, 15, 24), "BeH2": (12, 12, 12, 23, 75)}


def compact_isa_artifacts(circuit, observable, *, maximum_qubits: int = 10):
    """Compact sparse physical wires while preserving little-endian Pauli order."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp

    used = {
        circuit.find_bit(qubit).index
        for instruction in circuit.data
        for qubit in instruction.qubits
    }
    for label, _ in observable.to_list():
        used.update(i for i, character in enumerate(reversed(label)) if character != "I")
    used = sorted(used)
    if len(used) > maximum_qubits:
        raise ValueError(f"Dense Clifford replay is limited to {maximum_qubits} occupied qubits")
    compact = QuantumCircuit(len(used))
    compact.global_phase = circuit.global_phase
    positions = {physical: compact for compact, physical in enumerate(used)}
    for instruction in circuit.data:
        compact.append(
            instruction.operation,
            [positions[circuit.find_bit(qubit).index] for qubit in instruction.qubits],
        )
    operator = SparsePauliOp.from_list(
        [
            ("".join(label[-1 - i] for i in reversed(used)), coefficient)
            for label, coefficient in observable.to_list()
        ]
    )
    return compact, operator, used


def qst_clifford_proxies(
    circuit,
    observable,
    offset: float,
    *,
    seed: int = QST_SEED,
    candidates: int = 24,
):
    """Reproduce the article's two deterministic Clifford control circuits exactly."""
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Clifford, Statevector

    _, compact_observable, used = compact_isa_artifacts(circuit, observable)
    rz_indices = [
        index
        for index, instruction in enumerate(circuit.data)
        if instruction.operation.name == "rz"
    ]
    if len(rz_indices) < 2:
        raise ValueError("The QST proxy protocol requires at least two RZ instructions")
    rng = random.Random(seed)
    changes = [()] + [tuple(rng.sample(rz_indices, 2)) for _ in range(candidates)]
    variants = []
    for edits in changes:
        shadow = circuit.copy()
        for index in rz_indices:
            instruction = circuit.data[index]
            angle = float(instruction.operation.params[0])
            multiple = round(angle / (pi / 2))
            if index in edits:
                multiple += 1 if angle >= multiple * pi / 2 else -1
            shadow.data[index] = instruction.replace(operation=RZGate(multiple * pi / 2))
        compact, _, replay_used = compact_isa_artifacts(shadow, observable)
        if replay_used != used:
            raise RuntimeError("Clifford substitution changed occupied physical wires")
        state = Statevector.from_instruction(Clifford(compact))
        expectations = np.array(
            [float(state.expectation_value(pauli).real) for pauli in compact_observable.paulis]
        )
        variants.append((shadow, expectations, edits))
    first = variants[0]
    missing = np.abs(compact_observable.coeffs) * (np.abs(first[1]) < 0.5)
    second = max(variants[1:], key=lambda variant: float(missing @ np.abs(variant[1])))
    if float(missing @ np.abs(second[1])) <= 0:
        raise ValueError("Second proxy adds no ideal Pauli support")
    return [
        {
            "circuit": shadow,
            "ideal_hartree": float(compact_observable.coeffs.real @ expectations) + offset,
            "offset_hartree": float(offset),
            "perturbed_rz_instructions": list(edits),
            "ideal_pauli_evs": expectations.tolist(),
        }
        for shadow, expectations, edits in (first, second)
    ]


def qst_runtime_options(base_options: dict, arm: str, shots: int) -> dict:
    """Resolve byte-for-byte-equivalent option dictionaries for the QST ladder."""
    from qiskit_ibm_runtime.options import EstimatorOptions

    if arm not in QST_ARMS:
        raise ValueError(f"arm must be one of {QST_ARMS}")
    if type(shots) is not int or shots <= 0 or (arm in QST_PROXY_ARMS and shots % 32):
        raise ValueError("shots must be positive and divisible by 32 for twirled arms")
    source = arm if arm in {"trex", "zne"} else "raw"
    if source not in base_options:
        raise ValueError(f"Missing {source!r} base options")
    options = copy.deepcopy(base_options[source])
    options["dynamical_decoupling"] = {"enable": arm != "raw"}
    if arm != "raw":
        options["dynamical_decoupling"].update(
            sequence_type="XX",
            scheduling_method="alap",
            extra_slack_distribution="middle",
            skip_reset_qubits=False,
        )
    if arm in QST_PROXY_ARMS:
        options["twirling"].update(
            enable_gates=True,
            num_randomizations=32,
            shots_per_randomization=shots // 32,
        )
    if arm == "zne":
        options["resilience"]["zne"].update(
            amplifier="gate_folding", extrapolated_noise_factors=[0]
        )
    options["default_shots"] = shots
    EstimatorOptions(**options)
    return options


def partition_observable_qwc_round_robin(observable, partitions: int = 4):
    """Reproduce the article's payload-recovery QWC partition order exactly."""
    from qiskit.quantum_info import SparsePauliOp

    if type(partitions) is not int or partitions < 1:
        raise ValueError("partitions must be a positive integer")
    groups = observable.group_commuting(qubit_wise=True)
    chunks = [[] for _ in range(partitions)]
    for index, group in enumerate(sorted(groups, key=lambda item: -len(item))):
        chunks[index % partitions].extend(group.to_list())
    parts = [SparsePauliOp.from_list(chunk) for chunk in chunks if chunk]
    rebuilt = [term for part in parts for term in part.to_list()]
    original = dict(observable.to_list())
    if len(rebuilt) != len(original) or dict(rebuilt) != original:
        raise RuntimeError("Partition duplicated, omitted or changed a Pauli term")
    difference = (sum(parts[1:], parts[0]) - observable).simplify()
    if not np.allclose(difference.coeffs, 0, atol=1e-12, rtol=0):
        raise RuntimeError("Partitions do not reconstruct the full observable")
    return parts


def qst_revision_schedule(
    molecules: dict,
    base_options: dict,
    *,
    estimates: dict | None = None,
    seed: int = QST_SEED,
):
    """Build the article's randomized first-window job order and multi-PUB payloads."""
    from qiskit import QuantumCircuit
    from qiskit_ibm_runtime.options import SamplerOptions

    estimates = estimates or QST_ESTIMATES
    if set(molecules) != {"O2", "BeH2"}:
        raise ValueError("The QST revision profile requires O2 and BeH2")
    proxies = {
        name: qst_clifford_proxies(circuit, observable, metadata["offset_hartree"], seed=seed)
        for name, (metadata, circuit, observable) in molecules.items()
    }
    width = molecules["BeH2"][1].num_qubits
    wires = sorted(
        {
            wire
            for _, circuit, observable in molecules.values()
            for wire in compact_isa_artifacts(circuit, observable)[2]
        }
    )
    patterns = (
        [0] * len(wires),
        [1] * len(wires),
        [index % 2 for index in range(len(wires))],
        [(index + 1) % 2 for index in range(len(wires))],
    )
    readout = []
    for pattern in patterns:
        circuit = QuantumCircuit(width, len(wires))
        for wire, bit in zip(wires, pattern, strict=True):
            if bit:
                circuit.x(wire)
        circuit.measure(wires, range(len(wires)))
        readout.append(
            {
                "circuit": circuit,
                "observable": None,
                "metadata": {
                    "physical_qubits_by_classical_bit": wires,
                    "prepared_bits": pattern,
                },
            }
        )
    sampler_options = {
        "default_shots": 1024,
        "execution": copy.deepcopy(base_options["raw"]["execution"]),
        "dynamical_decoupling": {"enable": False},
        "twirling": {"enable_gates": False, "enable_measure": False},
    }
    SamplerOptions(**sampler_options)
    jobs = [
        {
            "kind": "readout",
            "molecule": "both",
            "arm": "readout",
            "estimated_billed_seconds": 8,
            "primitive": "sampler",
            "options": sampler_options,
            "pubs": readout,
        }
    ]
    rng = random.Random(seed)
    arms = list(QST_ARMS)
    rng.shuffle(arms)
    for arm in arms:
        for name in rng.sample(tuple(molecules), len(molecules)):
            metadata, circuit, observable = molecules[name]
            estimate = estimates[name][QST_ARMS.index(arm)]
            jobs.append(
                {
                    "kind": "target",
                    "molecule": name,
                    "arm": arm,
                    "estimated_billed_seconds": estimate,
                    "primitive": "estimator",
                    "options": qst_runtime_options(base_options, arm, 1024),
                    "pubs": [
                        {
                            "circuit": circuit,
                            "observable": observable,
                            "metadata": {
                                key: value
                                for key, value in metadata.items()
                                if key != "ideal_hartree"
                            },
                        }
                    ],
                }
            )
            if arm in QST_PROXY_ARMS:
                jobs.append(
                    {
                        "kind": "proxy",
                        "molecule": name,
                        "arm": arm,
                        "estimated_billed_seconds": ceil(estimate * 1.12),
                        "primitive": "estimator",
                        "options": qst_runtime_options(base_options, arm, 512),
                        "pubs": [
                            {
                                "circuit": row["circuit"],
                                "observable": observable,
                                "metadata": {
                                    key: value for key, value in row.items() if key != "circuit"
                                },
                            }
                            for row in proxies[name]
                        ],
                    }
                )
    return jobs


def verify_qst_revision_run(path: str | Path, *, base_options: dict | None = None) -> dict:
    """Independently validate an ErrorBudgetQC QST revision acquisition directory."""
    from qiskit import qpy
    from qiskit_ibm_runtime.options import EstimatorOptions, SamplerOptions

    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    jobs = manifest.get("jobs", [])
    if manifest.get("status") != "completed" or not jobs:
        raise ValueError("Expected a completed QST revision manifest")
    if [job.get("index") for job in jobs] != list(range(len(jobs))):
        raise ValueError("Manifest job indexes are not contiguous")
    billed = sum(float(job.get("billed_qpu_seconds", 0)) for job in jobs)
    if not np.isclose(billed, manifest.get("known_billed_seconds"), atol=0, rtol=0):
        raise ValueError("Known billing does not equal the reconciled job charges")
    if billed > manifest.get("cap_billed_seconds", 0):
        raise ValueError("Acquisition exceeded its declared billed-second cap")
    completed = 0
    for job in jobs:
        options = copy.deepcopy(job["options"])
        if job["kind"] == "readout":
            SamplerOptions(**options)
        else:
            EstimatorOptions(**options)
        if base_options is not None and job["arm"] in QST_ARMS:
            expected = qst_runtime_options(base_options, job["arm"], int(options["default_shots"]))
            observed = copy.deepcopy(options)
            observed.pop("max_execution_time", None)
            if observed != expected:
                raise ValueError(f"Resolved options differ for job {job['index']}")
        for pub in job["pubs"]:
            artifact = root / pub["circuit"]
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != pub["sha256"]:
                raise ValueError(f"Circuit digest mismatch in job {job['index']}")
            with artifact.open("rb") as stream:
                (circuit,) = qpy.load(stream)
            if pub["observable"] is not None:
                observable = _observable(pub["observable"])
                if circuit.num_qubits != observable.num_qubits:
                    raise ValueError(f"Circuit/observable width mismatch in job {job['index']}")
        if job["status"] == "completed":
            result = json.loads(
                (root / f"job-{job['index']:02d}-result.json").read_text(encoding="utf-8")
            )
            if len(result.get("pubs", [])) != len(job["pubs"]):
                raise ValueError(f"Partial result for job {job['index']}")
            if job["arm"] == "zne" and any(
                "evs_noise_factors" not in pub["data"] for pub in result["pubs"]
            ):
                raise ValueError(f"Missing ZNE noise-factor trace in job {job['index']}")
            completed += 1
    recombined = []
    recovery = [job for job in jobs if "partition" in job]
    for parent_index in sorted({job["parent_index"] for job in recovery}):
        parent = jobs[parent_index]
        parts = sorted(
            (job for job in recovery if job["parent_index"] == parent_index),
            key=lambda job: job["partition"],
        )
        if [job["partition"] for job in parts] != list(range(parts[0]["partition_count"])):
            raise ValueError(f"Incomplete partition set for parent job {parent_index}")
        for pub_index, parent_pub in enumerate(parent["pubs"]):
            expected = partition_observable_qwc_round_robin(
                _observable(parent_pub["observable"]), len(parts)
            )
            for job, observable in zip(parts, expected, strict=True):
                if dict(_observable(job["pubs"][pub_index]["observable"]).to_list()) != dict(
                    observable.to_list()
                ):
                    raise ValueError(f"Partition terms differ for parent job {parent_index}")
            results = [
                json.loads(
                    (root / f"job-{job['index']:02d}-result.json").read_text(encoding="utf-8")
                )["pubs"][pub_index]["data"]
                for job in parts
            ]
            offset = float(parts[0]["pubs"][pub_index]["parent_offset_hartree"])
            recombined.append(
                {
                    "parent_index": parent_index,
                    "pub_index": pub_index,
                    "energy_hartree": sum(float(result["evs"]) for result in results) + offset,
                    "standard_error_hartree": sqrt(
                        sum(float(result["stds"]) ** 2 for result in results)
                    ),
                    "billed_seconds": sum(float(job.get("billed_qpu_seconds", 0)) for job in parts),
                }
            )
    return {
        "status": "verified",
        "jobs": len(jobs),
        "completed_jobs": completed,
        "billed_qpu_seconds": billed,
        "cap_billed_seconds": manifest["cap_billed_seconds"],
        "recombined_partition_results": recombined,
    }


def _observable(value):
    from qiskit.quantum_info import SparsePauliOp

    terms = []
    for label, coefficient in value:
        if isinstance(coefficient, dict):
            number = complex(coefficient.get("real", 0), coefficient.get("imag", 0))
        else:
            number = complex(*coefficient)
        terms.append((label, number))
    return SparsePauliOp.from_list(terms)
