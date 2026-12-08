"""Translate Qiskit and IBM Runtime jobs into the universal QC4C job schema."""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from qc4c.results.record import environment
from qc4c.translation.model import JobRecord, TranslationContext
from qc4c.translation.serialization import PortableEncoder


class QiskitJobTranslator:
    """Selective, credential-safe snapshotter for Qiskit-family job objects."""

    name = "qiskit"

    def accepts(self, job: Any) -> bool:
        module = type(job).__module__
        return module == "qiskit" or module.startswith(("qiskit.", "qiskit_aer.", "qiskit_ibm_"))

    def translate(
        self,
        job: Any,
        *,
        context: TranslationContext,
        result: Any = None,
        include_result: bool = False,
        capture_backend: str = "summary",
        source: str = "live",
    ) -> JobRecord:
        if capture_backend not in ("none", "summary", "full"):
            raise ValueError("capture_backend must be none, summary or full.")
        if source not in ("live", "retrieved"):
            raise ValueError("source must be live or retrieved.")
        issues: list[dict[str, str]] = []
        artifacts: dict[str, dict] = {}
        native_job_id = _read(job, "job_id", issues)
        status = _read(job, "status", issues)
        backend = None if capture_backend == "none" else _read(job, "backend", issues)
        inputs = _read(job, "inputs", issues, missing_ok=True)
        if inputs is None:
            issues.append(
                {
                    "path": "$.native.job.inputs",
                    "reason": "provider did not expose submitted inputs",
                }
            )
        metrics = _read(job, "metrics", issues, missing_ok=True)
        usage = _read(job, "usage", issues, missing_ok=True)
        queue_position = _read(job, "queue_position", issues, missing_ok=True)
        creation_date = _read(job, "creation_date", issues, missing_ok=True)
        error_message = _read(job, "error_message", issues, missing_ok=True)
        session_id = _read(job, "session_id", issues, missing_ok=True)
        tags = _read(job, "tags", issues, missing_ok=True)
        metadata = _read(job, "metadata", issues, missing_ok=True)
        runtime_fields = {
            name: _read(job, name, issues, missing_ok=True)
            for name in (
                "primitive_id",
                "image",
                "instance",
                "private",
                "usage_estimation",
                "version",
            )
        }

        result_policy = "supplied" if result is not None else "not_requested"
        if result is None and include_result:
            result_policy = "requested"
            try:
                result = job.result()
                result_policy = "captured"
            except Exception as error:
                result_policy = "unavailable"
                issues.append(
                    {
                        "path": "$.native.result",
                        "reason": f"job.result failed: {type(error).__name__}: {error}",
                    }
                )

        encoded_inputs, input_issues = _encode_qiskit(inputs, "$.native.job.inputs", artifacts)
        encoded_metadata, metadata_issues = _encode_qiskit(
            metadata, "$.native.job.metadata", artifacts
        )
        encoded_metrics, metric_issues = _encode_qiskit(metrics, "$.native.job.metrics", artifacts)
        encoded_usage, usage_issues = _encode_qiskit(usage, "$.native.job.usage", artifacts)
        issues.extend(input_issues + metadata_issues + metric_issues + usage_issues)
        encoded_context = {}
        for field, value in (
            ("lineage", context.lineage),
            ("scientific", context.scientific),
            ("program", context.program),
            ("annotations", context.annotations),
        ):
            encoded_context[field], context_issues = _encode_qiskit(value, f"$.{field}", artifacts)
            issues.extend(context_issues)
        backend_snapshot = _backend_snapshot(backend, capture_backend, issues)
        native_result, standardized = _result_snapshot(
            result, context.scientific, issues, artifacts
        )
        canonical_status = _status_name(status)
        native_job = {
            "native_type": _native_type(job),
            "job_id": native_job_id,
            "status": _display(status),
            "session_id": session_id,
            "tags": _plain(tags, "$.native.job.tags", issues),
            "queue_position": queue_position,
            "creation_date": _display(creation_date),
            "metadata": encoded_metadata,
            "metrics": encoded_metrics,
            "usage": encoded_usage,
            "inputs": encoded_inputs,
            **{
                name: _plain(value, f"$.native.job.{name}", issues)
                for name, value in runtime_fields.items()
                if value is not None
            },
        }
        if capture_backend == "full":
            for name in ("properties", "logs"):
                value = _read(job, name, issues, missing_ok=True)
                if value is not None:
                    native_job[name] = _to_dict(value, f"$.native.job.{name}", issues)
        provider = "ibm-quantum" if type(job).__module__.startswith("qiskit_ibm_") else "local"
        options = {
            "shots": _first_not_none(
                _find_first(encoded_inputs, "shots"),
                _find_first(encoded_inputs, "default_shots"),
            ),
            "precision": _first_not_none(
                _find_first(encoded_inputs, "precision"),
                _find_first(encoded_inputs, "default_precision"),
            ),
            "resilience_level": _find_first(encoded_inputs, "resilience_level"),
            "seed": _first_not_none(
                _find_first(encoded_inputs, "seed_simulator"),
                _find_first(encoded_inputs, "seed"),
            ),
            "seed_transpiler": _find_first(encoded_inputs, "seed_transpiler"),
        }
        local_environment = environment()
        return JobRecord(
            identity={
                "framework": "qiskit",
                "provider": provider,
                "native_type": _native_type(job),
                "native_job_id": native_job_id,
                "session_id": session_id,
            },
            lifecycle={
                "status": canonical_status,
                "native_status": _display(status),
                "submitted_at": _display(creation_date),
                "started_at": _metric_time(encoded_metrics, "running"),
                "completed_at": _completion_time(result, encoded_metrics),
                "queue_position": queue_position,
                "error": error_message,
            },
            execution={
                "target": backend_snapshot,
                "primitive": runtime_fields.get("primitive_id")
                or _primitive_name(job, encoded_inputs),
                "options": {key: value for key, value in options.items() if value is not None},
                "session": {"id": session_id, "tags": _plain(tags, "$.execution.tags", issues)},
                "usage": encoded_usage or _extract_usage(encoded_metrics),
            },
            artifacts=artifacts,
            lineage=encoded_context["lineage"],
            scientific=encoded_context["scientific"],
            program=encoded_context["program"],
            results={
                "available": result is not None,
                "standardized": standardized,
            },
            native={"job": native_job, "result": native_result},
            environment={
                **local_environment,
                "packages": {**local_environment["packages"], **_qiskit_versions()},
            },
            capture={
                "source": source,
                "captured_backend": capture_backend,
                "result_policy": result_policy,
                "preservation": {
                    "semantic_record": "normalized",
                    "native_job": "selective public snapshot",
                    "native_result": "complete when the SDK exposes to_dict; otherwise structural",
                    "reconstructable_native_object": False,
                },
                "issues": issues,
            },
            annotations=encoded_context["annotations"],
        )


def _read(obj: Any, name: str, issues: list, *, missing_ok: bool = False) -> Any:
    try:
        value = getattr(obj, name)
    except AttributeError:
        if not missing_ok:
            issues.append({"path": f"$.native.job.{name}", "reason": "attribute unavailable"})
        return None
    except Exception as error:
        issues.append(
            {
                "path": f"$.native.job.{name}",
                "reason": f"attribute failed: {type(error).__name__}: {error}",
            }
        )
        return None
    if not callable(value):
        return value
    try:
        return value()
    except Exception as error:
        issues.append(
            {
                "path": f"$.native.job.{name}",
                "reason": f"method failed: {type(error).__name__}: {error}",
            }
        )
        return None


def _backend_snapshot(backend: Any, level: str, issues: list) -> dict:
    if backend is None:
        return {"kind": "unknown", "name": None, "captured": level}
    name = _read(backend, "name", issues, missing_ok=True)
    if name is None:
        name = type(backend).__name__
    module = type(backend).__module__
    simulator = module.startswith("qiskit_aer.")
    snapshot = {
        "kind": "simulator" if simulator else "hardware",
        "name": name,
        "native_type": _native_type(backend),
        "captured": level,
    }
    configuration = _read(backend, "configuration", issues, missing_ok=True)
    if configuration is not None:
        configuration = _to_dict(configuration, "$.execution.target.configuration", issues)
        snapshot["configuration"] = configuration
        if isinstance(configuration, dict) and "simulator" in configuration:
            snapshot["kind"] = "simulator" if configuration["simulator"] else "hardware"
    if level == "full":
        for field in ("properties", "defaults"):
            value = _read(backend, field, issues, missing_ok=True)
            if value is not None:
                snapshot[field] = _to_dict(value, f"$.execution.target.{field}", issues)
        target = getattr(backend, "target", None)
        if target is not None:
            target_data = {
                "num_qubits": getattr(target, "num_qubits", None),
                "dt": getattr(target, "dt", None),
                "operation_names": sorted(getattr(target, "operation_names", ()) or ()),
            }
            snapshot["target"] = _plain(target_data, "$.execution.target.target", issues)
    return snapshot


def _result_snapshot(
    result: Any, scientific: dict, issues: list, artifacts: dict
) -> tuple[Any, dict]:
    if result is None:
        return None, {}
    native, result_issues = _encode_qiskit(result, "$.native.result", artifacts)
    issues.extend(result_issues)
    standardized = {}
    expectations, standard_errors = _estimator_values(result)
    if expectations is not None:
        standardized["expectation_values"] = expectations
        standardized["standard_errors"] = standard_errors
        role = scientific.get("observable_role") if isinstance(scientific, dict) else None
        if role in ("energy", "electronic_energy", "total_energy") and expectations:
            standardized["energy"] = expectations[0]
            standardized["energy_role"] = role
    if isinstance(native, dict):
        standardized["success"] = native.get("success")
        standardized["status"] = native.get("status")
        experiments = native.get("results")
        if isinstance(experiments, list):
            counts = [
                entry.get("data", {}).get("counts")
                for entry in experiments
                if isinstance(entry, dict) and isinstance(entry.get("data"), dict)
            ]
            if any(value is not None for value in counts):
                standardized["counts"] = counts
    return native, standardized


def _encode_qiskit(
    value: Any, path: str, artifacts: dict[str, dict]
) -> tuple[Any, list[dict[str, str]]]:
    issues: list[dict[str, str]] = []
    prepared = _prepare_qiskit(value, path, issues, set(), artifacts)
    encoder = PortableEncoder()
    encoded = encoder.encode(prepared, path=path)
    return encoded, issues + encoder.issues


def _prepare_qiskit(
    value: Any, path: str, issues: list, active: set[int], artifacts: dict[str, dict]
) -> Any:
    if value is None or isinstance(value, (str, bool, int, float, complex)):
        return value
    identifier = id(value)
    if identifier in active:
        issues.append({"path": path, "reason": "cyclic native reference omitted"})
        return {"$unavailable": "cyclic native reference", "$native_type": _native_type(value)}
    active.add(identifier)
    try:
        module = type(value).__module__
        name = type(value).__name__
        if module.startswith("qiskit") and name == "QuantumCircuit":
            return _circuit_reference(value, path, issues, artifacts)
        if module.startswith("qiskit") and name == "SparsePauliOp":
            return {
                "$native_type": _native_type(value),
                "num_qubits": value.num_qubits,
                "terms": [
                    {"pauli": label, "coefficient": coefficient}
                    for label, coefficient in value.to_list()
                ],
            }
        if module.startswith("qiskit") and name == "BitArray":
            return {
                "$native_type": _native_type(value),
                "array": getattr(value, "array", None),
                "num_bits": getattr(value, "num_bits", None),
                "shape": list(getattr(value, "shape", ()) or ()),
            }
        if module.startswith("qiskit") and name.endswith("Array") and hasattr(value, "array"):
            return {
                "$native_type": _native_type(value),
                "array": _prepare_qiskit(value.array, f"{path}.array", issues, active, artifacts),
                "shape": list(getattr(value, "shape", ()) or ()),
            }
        if isinstance(value, Mapping):
            return {
                str(key): _prepare_qiskit(item, f"{path}.{key}", issues, active, artifacts)
                for key, item in value.items()
            }
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [
                _prepare_qiskit(item, f"{path}[{index}]", issues, active, artifacts)
                for index, item in enumerate(value)
            ]
        if module.startswith("qiskit") and callable(getattr(value, "model_dump", None)):
            try:
                converted = value.model_dump()
            except Exception as error:
                issues.append(
                    {
                        "path": path,
                        "reason": f"model_dump failed: {type(error).__name__}: {error}",
                    }
                )
            else:
                return _prepare_qiskit(converted, path, issues, active, artifacts)
        if module.startswith("qiskit") and callable(getattr(value, "to_dict", None)):
            try:
                converted = value.to_dict()
            except Exception as error:
                issues.append(
                    {"path": path, "reason": f"to_dict failed: {type(error).__name__}: {error}"}
                )
            else:
                return _prepare_qiskit(converted, path, issues, active, artifacts)
        if module.startswith("qiskit") and callable(getattr(value, "items", None)):
            try:
                converted = dict(value.items())
            except Exception:
                pass
            else:
                return _prepare_qiskit(converted, path, issues, active, artifacts)
        if module.startswith("qiskit") and hasattr(value, "data"):
            return {
                "$native_type": _native_type(value),
                "data": _prepare_qiskit(value.data, f"{path}.data", issues, active, artifacts),
                "metadata": _prepare_qiskit(
                    getattr(value, "metadata", None),
                    f"{path}.metadata",
                    issues,
                    active,
                    artifacts,
                ),
            }
        if module.startswith("qiskit") and hasattr(value, "metadata"):
            try:
                entries = list(value)
            except Exception:
                entries = None
            if entries is not None:
                return {
                    "$native_type": _native_type(value),
                    "entries": _prepare_qiskit(
                        entries, f"{path}.entries", issues, active, artifacts
                    ),
                    "metadata": _prepare_qiskit(
                        getattr(value, "metadata", None),
                        f"{path}.metadata",
                        issues,
                        active,
                        artifacts,
                    ),
                }
        return value
    finally:
        active.remove(identifier)


def _circuit_reference(circuit: Any, path: str, issues: list, artifacts: dict) -> dict:
    from qiskit import qasm3, qpy

    artifact = {
        "kind": "circuit",
        "framework": "qiskit",
        "$native_type": _native_type(circuit),
        "name": circuit.name,
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "parameters": [str(parameter) for parameter in circuit.parameters],
        "metadata": circuit.metadata,
    }
    buffer = io.BytesIO()
    try:
        qpy.dump(circuit, buffer)
        qpy_bytes = buffer.getvalue()
        artifact["qpy_base64"] = base64.b64encode(qpy_bytes).decode("ascii")
    except Exception as error:
        issues.append(
            {"path": path, "reason": f"QPY export failed: {type(error).__name__}: {error}"}
        )
    try:
        artifact["openqasm3"] = qasm3.dumps(circuit)
    except Exception as error:
        issues.append(
            {"path": path, "reason": f"OpenQASM 3 export failed: {type(error).__name__}: {error}"}
        )
    digest_source = buffer.getvalue() or artifact.get("openqasm3", "").encode("utf-8")
    if not digest_source:
        issues.append({"path": path, "reason": "circuit has no portable encoding"})
        return artifact
    artifact_id = f"sha256:{hashlib.sha256(digest_source).hexdigest()}"
    artifacts.setdefault(artifact_id, artifact)
    return {"$artifact": artifact_id}


def _to_dict(value: Any, path: str, issues: list) -> Any:
    if callable(getattr(value, "to_dict", None)):
        try:
            value = value.to_dict()
        except Exception as error:
            issues.append(
                {"path": path, "reason": f"to_dict failed: {type(error).__name__}: {error}"}
            )
    return _plain(value, path, issues)


def _plain(value: Any, path: str, issues: list) -> Any:
    encoder = PortableEncoder()
    result = encoder.encode(value, path=path)
    issues.extend(encoder.issues)
    return result


def _estimator_values(result: Any) -> tuple[list[float] | None, list[float] | None]:
    try:
        entries = list(result)
        values, errors = [], []
        for entry in entries:
            evs = entry.data.evs
            flattened = evs.reshape(-1) if hasattr(evs, "reshape") else evs
            values.extend(float(value) for value in flattened)
            stds = getattr(entry.data, "stds", None)
            if stds is not None:
                flattened_stds = stds.reshape(-1) if hasattr(stds, "reshape") else stds
                errors.extend(float(value) for value in flattened_stds)
        return values, errors or None
    except (AttributeError, IndexError, TypeError, ValueError):
        return None, None


def _status_name(value: Any) -> str:
    name = getattr(value, "name", None) or str(value).split(".")[-1]
    key = str(name).upper()
    return {
        "INITIALIZING": "initializing",
        "QUEUED": "queued",
        "VALIDATING": "validating",
        "RUNNING": "running",
        "DONE": "completed",
        "COMPLETED": "completed",
        "CANCELLED": "cancelled",
        "CANCELED": "cancelled",
        "ERROR": "failed",
        "FAILED": "failed",
    }.get(key, "unknown")


def _display(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return getattr(value, "name", None) or str(value)


def _native_type(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _qiskit_versions() -> dict:
    values = {}
    for package in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime"):
        try:
            values[package] = version(package)
        except PackageNotFoundError:
            values[package] = None
    return values


def _primitive_name(job: Any, inputs: Any) -> str | None:
    value = _find_first(inputs, "primitive_id") or _find_first(inputs, "primitive")
    if value is not None:
        return str(value)
    name = type(job).__name__.lower()
    if "primitive" in name or "runtime" in name:
        return "unknown-runtime-primitive"
    return "backend-run"


def _find_first(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find_first(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_first(child, key)
            if found is not None:
                return found
    return None


def _first_not_none(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _metric_time(metrics: Any, name: str) -> Any:
    if not isinstance(metrics, dict):
        return None
    timestamps = metrics.get("timestamps", {})
    return timestamps.get(name) if isinstance(timestamps, dict) else None


def _completion_time(result: Any, metrics: Any) -> Any:
    value = getattr(result, "date", None) if result is not None else None
    return (
        _display(value) or _metric_time(metrics, "finished") or _metric_time(metrics, "completed")
    )


def _extract_usage(metrics: Any) -> Any:
    return metrics.get("usage") if isinstance(metrics, dict) else None
