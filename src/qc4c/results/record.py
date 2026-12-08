"""Plain-data run records and discoverable local environment information."""

import os
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4


def timestamp() -> str:
    """Return a UTC timestamp with timezone information."""
    return datetime.now(UTC).isoformat()


def _timing(wall_start: int, cpu_start: int, *, scope: str) -> dict:
    """Return high-resolution elapsed clocks without serializing clock origins."""
    return {
        "scope": scope,
        "wall_time_seconds": (time.perf_counter_ns() - wall_start) / 1_000_000_000,
        "cpu_time_seconds": (time.process_time_ns() - cpu_start) / 1_000_000_000,
        "clock": "perf_counter_ns/process_time_ns",
    }


def environment() -> dict:
    """Collect local simulator host and package versions, without credentials."""
    packages = {}
    for name in ("qc4c", "qiskit", "qiskit-nature", "qiskit-aer", "pyscf", "numpy", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    processor = platform.processor() or None
    if processor is None and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                processor = line.partition(":")[2].strip()
                break
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": processor,
        "logical_cpus": os.cpu_count(),
        "device": "CPU",
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "packages": packages,
    }


def new_run(requested: dict) -> dict:
    """Create a run record before preparation, including failures in the lifecycle."""
    return {
        "id": str(uuid4()),
        "started_at": timestamp(),
        "finished_at": None,
        "status": "running",
        "requested": requested,
        "environment": environment(),
        "resolved": {},
        "evaluations": [],
        "results": None,
        "error": None,
    }
