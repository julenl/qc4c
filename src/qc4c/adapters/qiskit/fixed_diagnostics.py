"""Frozen-circuit Runtime diagnostics with portable, restartable job plans."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

import numpy as np

PLAN_KIND = "qc4c.fixed_parameter_campaign"


def _store(path: Path, value: object) -> None:
    from qiskit_ibm_runtime.json import RuntimeEncoder

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(value, stream, cls=RuntimeEncoder, ensure_ascii=True, allow_nan=False, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def partition_observable_qwc(observable, partitions: int):
    """Split a SparsePauliOp into exact disjoint partitions of complete QWC groups."""
    from qiskit.quantum_info import SparsePauliOp

    if type(partitions) is not int or partitions < 1:
        raise ValueError("partitions must be a positive integer")
    groups = sorted(observable.group_commuting(qubit_wise=True), key=len, reverse=True)
    buckets = [[] for _ in range(min(partitions, len(groups)))]
    loads = [0] * len(buckets)
    for group in groups:
        index = min(range(len(buckets)), key=loads.__getitem__)
        buckets[index].extend(group.to_list())
        loads[index] += len(group)
    result = [SparsePauliOp.from_list(bucket) for bucket in buckets]
    original = {label: coefficient for label, coefficient in observable.to_list()}
    rebuilt = {label: coefficient for part in result for label, coefficient in part.to_list()}
    if original.keys() != rebuilt.keys() or any(
        not np.isclose(original[label], rebuilt[label], atol=1e-12, rtol=0) for label in original
    ):
        raise RuntimeError("Observable partitioning lost or changed a Pauli term")
    return result


def clifford_proxies(circuit, observable, *, count: int = 2, seed: int = 0):
    """Create deterministic same-layout Clifford controls by snapping RZ angles."""
    from math import pi

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Clifford, SparsePauliOp, Statevector

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    rz_indices = [
        i for i, instruction in enumerate(circuit.data) if instruction.operation.name == "rz"
    ]
    rng = np.random.default_rng(seed)
    candidates = [()] + [
        tuple(sorted(rng.choice(rz_indices, size=min(2, len(rz_indices)), replace=False).tolist()))
        for _ in range(max(24, count * 8))
    ]
    rows = []
    for edits in candidates:
        proxy = circuit.copy()
        for index in rz_indices:
            instruction = circuit.data[index]
            angle = float(instruction.operation.params[0])
            multiple = round(angle / (pi / 2))
            if index in edits:
                multiple += 1 if angle >= multiple * pi / 2 else -1
            proxy.data[index] = instruction.replace(operation=RZGate(multiple * pi / 2))
        used = {
            proxy.find_bit(qubit).index
            for instruction in proxy.data
            for qubit in instruction.qubits
        }
        for label, _ in observable.to_list():
            used.update(i for i, letter in enumerate(reversed(label)) if letter != "I")
        used = sorted(used)
        compact = QuantumCircuit(len(used))
        compact.global_phase = proxy.global_phase
        for instruction in proxy.data:
            compact.append(
                instruction.operation,
                [used.index(proxy.find_bit(qubit).index) for qubit in instruction.qubits],
            )
        compact_observable = SparsePauliOp.from_list(
            [
                ("".join(label[-1 - i] for i in reversed(used)), coefficient)
                for label, coefficient in observable.to_list()
            ]
        )
        stabilizer = Clifford(compact)
        state = Statevector.from_instruction(stabilizer)
        expectations = np.array(
            [float(state.expectation_value(pauli).real) for pauli in compact_observable.paulis]
        )
        score = float(np.abs(observable.coeffs) @ (np.abs(expectations) > 0.5))
        rows.append((score, proxy, expectations))
    selected = []
    seen = set()
    for score, proxy, expectations in sorted(rows, key=lambda row: row[0], reverse=True):
        signature = tuple(np.rint(expectations).astype(int))
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(
            {
                "circuit": proxy,
                "ideal_expectation": float(np.real(observable.coeffs @ expectations)),
                "pauli_expectations": expectations.tolist(),
                "covered_weight": score,
                "physical_qubits": used,
            }
        )
        if len(selected) == count:
            return selected
    raise ValueError("The circuit does not provide enough distinct Clifford controls")


def freeze_diagnostic_case(
    directory: str | Path,
    *,
    case_id: str,
    circuit,
    observable,
    options: dict,
    max_execution_time: int,
    metadata: dict | None = None,
) -> dict:
    """Write one immutable QPY artifact and return its portable plan entry."""
    from qiskit import qpy
    from qiskit_ibm_runtime.options import EstimatorOptions

    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not case_id or any(character not in allowed for character in case_id):
        raise ValueError("case_id must contain only letters, digits, hyphens and underscores")
    if type(max_execution_time) is not int or max_execution_time <= 0:
        raise ValueError("max_execution_time must be a positive integer")
    EstimatorOptions(**options, max_execution_time=max_execution_time)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / f"{case_id}.qpy"
    if artifact.exists():
        raise FileExistsError(artifact)
    with artifact.open("xb") as stream:
        qpy.dump(circuit, stream)
    return {
        "id": case_id,
        "circuit": artifact.name,
        "circuit_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "observable": [
            [label, [float(coefficient.real), float(coefficient.imag)]]
            for label, coefficient in observable.to_list()
        ],
        "options": options,
        "max_execution_time": max_execution_time,
        "destination": case_id,
        "metadata": metadata or {},
    }


def freeze_diagnostic_job(
    directory: str | Path,
    *,
    job_id: str,
    primitive: str,
    pubs: list[dict],
    options: dict,
    max_execution_time: int,
    metadata: dict | None = None,
) -> dict:
    """Freeze one multi-PUB Estimator or Sampler job for a schema-v2 plan."""
    from qiskit import qpy
    from qiskit_ibm_runtime.options import EstimatorOptions, SamplerOptions

    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not job_id or any(character not in allowed for character in job_id):
        raise ValueError("job_id must contain only letters, digits, hyphens and underscores")
    if primitive not in {"estimator", "sampler"}:
        raise ValueError("primitive must be estimator or sampler")
    if type(max_execution_time) is not int or max_execution_time <= 0:
        raise ValueError("max_execution_time must be a positive integer")
    if not pubs:
        raise ValueError("A diagnostic job requires at least one PUB")
    validator = EstimatorOptions if primitive == "estimator" else SamplerOptions
    validator(**options, max_execution_time=max_execution_time)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frozen = []
    for index, pub in enumerate(pubs):
        if "circuit" not in pub:
            raise ValueError("Every PUB requires a circuit")
        observable = pub.get("observable")
        if (primitive == "estimator") != (observable is not None):
            raise ValueError("Estimator PUBs require observables; Sampler PUBs must omit them")
        artifact = directory / f"{job_id}-pub-{index}.qpy"
        if artifact.exists():
            raise FileExistsError(artifact)
        with artifact.open("xb") as stream:
            qpy.dump(pub["circuit"], stream)
        item = {
            "circuit": artifact.name,
            "circuit_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "metadata": pub.get("metadata", {}),
        }
        if observable is not None:
            item["observable"] = [
                [label, [float(coefficient.real), float(coefficient.imag)]]
                for label, coefficient in observable.to_list()
            ]
        frozen.append(item)
    return {
        "id": job_id,
        "primitive": primitive,
        "pubs": frozen,
        "options": options,
        "max_execution_time": max_execution_time,
        "destination": job_id,
        "metadata": metadata or {},
    }


def validate_diagnostic_plan(path: str | Path) -> dict:
    """Validate a campaign and its frozen artifacts without contacting IBM."""
    from qiskit import qpy
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_ibm_runtime.options import EstimatorOptions, SamplerOptions

    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    version = plan.get("schema_version")
    if version not in {1, 2} or plan.get("kind") != PLAN_KIND:
        raise ValueError("Expected a qc4c.fixed_parameter_campaign schema version 1 or 2 plan")
    if not plan.get("account") or not plan.get("backend"):
        raise ValueError("Plan requires saved account and backend names")
    entries = plan.get("cases" if version == 1 else "jobs")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Plan requires at least one case or job")
    ids = [entry.get("id") for entry in entries]
    destinations = [entry.get("destination") for entry in entries]
    if len(set(ids)) != len(ids) or len(set(destinations)) != len(destinations):
        raise ValueError("Ids and destinations must be unique")
    maximum = 0
    for entry in entries:
        primitive = "estimator" if version == 1 else entry.get("primitive")
        if primitive not in {"estimator", "sampler"}:
            raise ValueError(f"Unknown primitive for {entry['id']}")
        pubs = [entry] if version == 1 else entry.get("pubs", [])
        if not pubs:
            raise ValueError(f"Job {entry['id']} requires at least one PUB")
        for pub in pubs:
            artifact = path.parent / pub["circuit"]
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != pub["circuit_sha256"]:
                raise ValueError(f"Circuit digest mismatch for {entry['id']}")
            with artifact.open("rb") as stream:
                (circuit,) = qpy.load(stream)
            if primitive == "estimator":
                observable = SparsePauliOp.from_list(
                    [(label, complex(*coefficient)) for label, coefficient in pub["observable"]]
                )
                if circuit.num_qubits != observable.num_qubits:
                    raise ValueError(f"Circuit and observable widths differ for {entry['id']}")
            elif "observable" in pub:
                raise ValueError(f"Sampler PUB {entry['id']} must not contain an observable")
        validator = EstimatorOptions if primitive == "estimator" else SamplerOptions
        validator(**entry["options"], max_execution_time=entry["max_execution_time"])
        maximum += entry["max_execution_time"]
    budget = plan.get("budget_seconds")
    if type(budget) is not int or budget <= 0 or maximum > budget:
        raise ValueError("The sum of per-job maximum execution times exceeds the campaign budget")
    return plan


def prepare_diagnostic_replay(path: str | Path, destination: str | Path) -> Path:
    """Copy a validated plan and its circuit files to a new run directory."""
    path = Path(path).resolve()
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Replay directory already exists: {destination}")
    plan = validate_diagnostic_plan(path)
    entries = plan["cases"] if plan["schema_version"] == 1 else plan["jobs"]
    circuits = {
        Path(pub["circuit"])
        for entry in entries
        for pub in ([entry] if plan["schema_version"] == 1 else entry["pubs"])
    }
    for artifact in circuits:
        if (
            artifact.is_absolute()
            or ".." in artifact.parts
            or not (path.parent / artifact).resolve().is_relative_to(path.parent)
        ):
            raise ValueError(f"Circuit path must stay in the original run: {artifact}")

    destination.mkdir()
    for artifact in sorted(circuits):
        target = destination / artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path.parent / artifact, target)
    replay_plan = destination / path.name
    copyfile(path, replay_plan)
    validate_diagnostic_plan(replay_plan)
    return replay_plan


def run_diagnostic_plan(path: str | Path, action: str) -> list[str]:
    """Submit or collect standalone frozen primitive jobs with restart reconciliation."""
    from qiskit import qpy
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, SamplerV2
    from qiskit_ibm_runtime.utils.validations import validate_isa_circuits

    if action not in {"submit", "submit-next", "collect"}:
        raise ValueError("action must be submit, submit-next or collect")
    path = Path(path)
    plan = validate_diagnostic_plan(path)
    service = QiskitRuntimeService(name=plan["account"])
    scope = {"instance": plan["instance"]} if plan.get("instance") else {}
    backend = service.backend(plan["backend"], use_fractional_gates=False, **scope)
    job_ids = []
    version = plan["schema_version"]
    entries = plan["cases"] if version == 1 else plan["jobs"]
    for case in entries:
        destination = path.parent / case["destination"]
        destination.mkdir(parents=True, exist_ok=True)
        request_path = destination / "request.json"
        request = {key: case[key] for key in case if key != "metadata"} | {
            "metadata": case.get("metadata", {})
        }
        if request_path.exists() and json.loads(request_path.read_text()) != request:
            raise ValueError(f"Stored request differs for {case['id']}")
        if not request_path.exists():
            _store(request_path, request)
        receipt = destination / "job.json"
        identity = f"{path.resolve()}:{case['id']}".encode()
        tag = f"qc4c-{hashlib.sha256(identity).hexdigest()[:24]}"
        if receipt.exists():
            if action == "submit-next":
                continue
            job = service.job(json.loads(receipt.read_text())["id"])
        else:
            matches = service.jobs(job_tags=[tag], limit=2, **scope)
            if len(matches) > 1:
                raise RuntimeError(f"Ambiguous prior submission for {case['id']}")
            if matches:
                job = matches[0]
            elif action == "collect":
                raise RuntimeError(f"No submitted job exists for {case['id']}")
            else:
                primitive = "estimator" if version == 1 else case["primitive"]
                frozen_pubs = [case] if version == 1 else case["pubs"]
                circuits = []
                observables = []
                for pub in frozen_pubs:
                    with (path.parent / pub["circuit"]).open("rb") as stream:
                        (circuit,) = qpy.load(stream)
                    circuits.append(circuit)
                    if primitive == "estimator":
                        observables.append(
                            SparsePauliOp.from_list(
                                [
                                    (label, complex(*coefficient))
                                    for label, coefficient in pub["observable"]
                                ]
                            )
                        )
                validate_isa_circuits(circuits, backend.target)
                options = dict(case["options"])
                options["max_execution_time"] = case["max_execution_time"]
                options.setdefault("environment", {})["job_tags"] = [tag]
                _store(destination / "submission_calibration.json", backend.properties().to_dict())
                if primitive == "estimator":
                    job = EstimatorV2(mode=backend, options=options).run(
                        list(zip(circuits, observables, strict=True))
                    )
                else:
                    job = SamplerV2(mode=backend, options=options).run(circuits)
            _store(receipt, {"id": job.job_id(), "tag": tag})
        job_ids.append(job.job_id())
        if action == "submit-next":
            break
        if action == "collect":
            result = job.result()
            expected_pubs = 1 if version == 1 else len(case["pubs"])
            if len(result) != expected_pubs:
                raise RuntimeError(f"Expected {expected_pubs} PUBs for {case['id']}")
            payload = {
                "job_id": job.job_id(),
                "status": str(job.status()),
                "metadata": result.metadata,
                "metrics": job.metrics(),
                "usage_seconds": job.usage(partial=False),
            }
            if version == 1:
                payload.update(
                    pub_metadata=result[0].metadata,
                    data=dict(result[0].data.items()),
                )
            else:
                payload["pubs"] = [
                    {"metadata": pub.metadata, "data": dict(pub.data.items())} for pub in result
                ]
            _store(destination / "result.json", payload)
            properties = job.properties()
            _store(
                destination / "execution_calibration.json",
                properties.to_dict() if properties else None,
            )
    return job_ids
