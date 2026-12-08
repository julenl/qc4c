"""Execute frozen IBM Sampler circuits and recover ordered shots by job tag."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from qc4c.io.sqd_samples import save_counts


def _store(path: Path, value: object) -> None:
    from qiskit_ibm_runtime.json import RuntimeEncoder

    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(value, stream, cls=RuntimeEncoder, indent=2)
    Path(stream.name).replace(path)


def archive_samples(pub, destination: Path, metadata: dict) -> None:
    """Save a single measured register in shot order and as a frequency table."""
    import numpy as np

    bits = pub.data.meas
    if bits.num_shots != metadata["shots"] or bits.num_bits != len(metadata["layout"]):
        raise ValueError("Unexpected shot count or measurement width")
    with NamedTemporaryFile(dir=destination, delete=False) as stream:
        np.save(stream, bits.array, allow_pickle=False)
    Path(stream.name).replace(destination / "ordered_uint8.npy")
    save_counts(destination / "counts.json", bits.get_counts(), metadata)
    _store(destination / "pub.json", pub.metadata)


def run_sampler_plan(path: str | Path, action: Literal["submit", "collect"]) -> list[str]:
    """Submit a reviewed JSON plan once or collect its jobs, resolving paths by plan location."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    if action not in {"submit", "collect"}:
        raise ValueError("Choose submit or collect")
    path = Path(path)
    rows = json.loads(path.read_text())
    for row in rows:
        for filename, expected in row["sha256"].items():
            if hashlib.sha256((path.parent / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Archive mismatch: {filename}")
        if row["sha256"].get(row["isa"]) != row["request"]["isa_sha256"]:
            raise ValueError("Circuit digest does not match the request")
    ids = []
    for row in rows:
        request = row["request"]
        scope = {}
        if "instance_name" in request:
            service = QiskitRuntimeService(
                name=request["account"], instance=request["instance_name"]
            )
            matches = [
                r["crn"] for r in service.instances() if r["name"] == request["instance_name"]
            ]
            if len(matches) != 1:
                raise ValueError("Runtime instance name must resolve uniquely")
            scope["instance"] = matches[0]
        else:
            service = QiskitRuntimeService(name=request["account"])
        ids.append(_run(path.parent, row, action, service, scope))
    return ids


def _run(base, row, action, service, scope):
    from qiskit import qpy
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.utils.validations import validate_isa_circuits

    request = row["request"]
    dest = base / row["destination"]
    (tag,) = request["options"]["environment"]["job_tags"]
    receipt = dest / "job.json"
    if dest.exists():
        if json.loads((dest / "request.json").read_text()) != request:
            raise ValueError("Stored request differs from plan")
        if receipt.exists():
            job_id = json.loads(receipt.read_text())["id"]
            if action == "submit":
                return job_id
            job = service.job(job_id)
        else:
            matches = service.jobs(job_tags=[tag], limit=2, **scope)
            if len(matches) != 1:
                raise RuntimeError("Ambiguous submission; reconcile the job tag before retry")
            job = matches[0]
    elif action == "submit":
        backend = service.backend(request["backend"], **scope)
        if not backend.status().operational or service.jobs(job_tags=[tag], limit=1, **scope):
            raise RuntimeError("Backend unavailable or job tag already used")
        with (base / row["isa"]).open("rb") as stream:
            (circuit,) = qpy.load(stream)
        validate_isa_circuits([circuit], backend.target)
        dest.mkdir(parents=True, exist_ok=False)
        _store(dest / "request.json", request)
        _store(dest / "submission_calibration.json", backend.properties().to_dict())
        job = SamplerV2(mode=backend, options=request["options"]).run(
            [circuit], shots=request["shots"]
        )
    else:
        raise FileNotFoundError(dest)
    job_id = job.job_id()
    _store(receipt, {"id": job_id})
    if action == "collect":
        try:
            result = job.result()
            archive_samples(result[0], dest, dict(request, job_id=job_id))
            _store(dest / "metrics.json", job.metrics())
            _store(dest / "result_metadata.json", result.metadata)
            calibration = job.properties()
            _store(
                dest / "execution_calibration.json", calibration.to_dict() if calibration else None
            )
        finally:
            _store(dest / "status.json", {"status": str(job.status()), "job_id": job_id})
    return job_id
