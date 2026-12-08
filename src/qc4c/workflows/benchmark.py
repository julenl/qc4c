"""Explicit Cartesian benchmark campaigns with a conservative local preflight."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import inf
from pathlib import Path

from qc4c.workflows.molecular_experiment import MolecularExperiment


class BenchmarkSafetyError(RuntimeError):
    """Raised when a benchmark case exceeds its configured preflight budget."""


def _available_memory_bytes() -> int | None:
    """Read host memory without adding a monitoring dependency."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def estimate_runtime(experiment: MolecularExperiment) -> dict:
    """Estimate one local case before chemistry or simulation starts.

    This is a conservative screening estimate, not a performance prediction. It
    combines the mapped state size, requested evaluations and host memory. Hardware
    queue time is unknowable locally and is therefore marked unsafe by default.
    """
    backend = experiment.backend()
    method = experiment.calculation_method()
    molecule = experiment.molecule()
    mapping = experiment.mapper()
    spatial_orbitals = molecule.active_orbitals or max(1, 2 * len(molecule.atoms))
    qubits = max(1, 2 * spatial_orbitals)
    if mapping.name == "parity" and mapping.tapering in ("auto", "yes"):
        qubits = max(1, qubits - 2)
    evaluations = getattr(method, "maxiter", 1) + (
        1 if getattr(method, "final_evaluation", False) else 0
    )
    state_bytes = 16 * (
        4**qubits if backend.resolved_simulator_method == "density_matrix" else 2**qubits
    )
    shots_factor = max(1.0, (backend.shots or 1) / 1024)
    estimated_seconds = 5.0 + evaluations * 0.005 * max(1, state_bytes / 16_384) * shots_factor
    memory = _available_memory_bytes()
    memory_safe = memory is None or state_bytes <= int(memory * 0.5)
    queue_safe = backend.name != "hardware"
    safe = memory_safe and queue_safe
    reason = None
    if not queue_safe:
        reason = "hardware_queue_time_unknown"
    elif not memory_safe:
        reason = "estimated_simulator_state_exceeds_half_available_memory"
    return {
        "safe": safe,
        "reason": reason,
        "estimated_wall_time_seconds": float(estimated_seconds) if queue_safe else inf,
        "estimated_state_bytes": state_bytes,
        "estimated_qubits": qubits,
        "estimated_evaluations": evaluations,
        "hardware": {
            "logical_cpus": os.cpu_count(),
            "available_memory_bytes": memory,
            "backend": backend.name,
            "simulator_method": backend.resolved_simulator_method
            if backend.name != "hardware"
            else None,
        },
    }


@dataclass(frozen=True)
class BenchmarkCase:
    """One fully configured calculation in a benchmark matrix."""

    repeat: int
    mapper: str
    shots: int
    optimizer: str
    experiment: MolecularExperiment
    parameters: dict
    max_estimated_seconds: float
    allow_long_runs: bool

    def safety(self) -> dict:
        """Return the local preflight report without running the case."""
        report = estimate_runtime(self.experiment)
        report["budget_seconds"] = self.max_estimated_seconds
        if (
            report["reason"] is None
            and report["estimated_wall_time_seconds"] > self.max_estimated_seconds
        ):
            report["safe"] = False
            report["reason"] = "estimated_time_exceeds_budget"
        return report

    def solve(self) -> dict:
        """Run this case after safety screening and label its QC4C record."""
        safety = self.safety()
        if not safety["safe"] and not self.allow_long_runs:
            raise BenchmarkSafetyError(
                f"Benchmark case exceeds safety limits: {safety['reason']}. "
                "Inspect case.safety() or set allow_long_runs=True."
            )
        label = {"repeat": self.repeat, **self.parameters, "safety": safety}
        try:
            record = self.experiment.solve()
        finally:
            if self.experiment.runs:
                self.experiment.runs[-1]["benchmark"] = label
        return record


class BenchmarkCampaign:
    """Lazily generate Cartesian benchmark matrices.

    ``matrix`` accepts scalar values or lists. Scalars become fixed dimensions;
    lists become dimensions whose Cartesian product is enumerated. The legacy
    ``mapper_keys``, ``shots`` and ``optimizers`` arguments remain supported.
    """

    def __init__(
        self,
        *,
        mapper_keys=("PT",),
        shots=(1024,),
        optimizers=("COBYLA",),
        repeats: int = 1,
        maxiter: int = 40,
        seed: int | None = None,
        seed_mode: str = "random",
        max_estimated_seconds: float = 300.0,
        allow_long_runs: bool = False,
        parameter_grid: dict | None = None,
        **molecular_settings,
    ) -> None:
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer.")
        if not isinstance(max_estimated_seconds, (int, float)) or max_estimated_seconds <= 0:
            raise ValueError("max_estimated_seconds must be positive.")
        if seed_mode not in ("fixed", "random"):
            raise ValueError("seed_mode must be fixed or random.")
        if seed_mode == "fixed" and seed is None:
            raise ValueError("Fixed seed mode requires seed to be an integer.")
        self.repeats = repeats
        self.maxiter = maxiter
        self.seed = seed
        self.seed_mode = seed_mode
        self.max_estimated_seconds = float(max_estimated_seconds)
        self.allow_long_runs = allow_long_runs
        self.molecular_settings = molecular_settings
        if parameter_grid is None:
            self._grid = None
            self.mapper_keys = tuple(str(value).upper() for value in mapper_keys)
            self.shots = tuple(shots)
            self.optimizers = tuple(str(value).upper() for value in optimizers)
            if not self.mapper_keys or not self.shots or not self.optimizers:
                raise ValueError("mapper_keys, shots, and optimizers must not be empty.")
        else:
            if not isinstance(parameter_grid, dict) or not parameter_grid:
                raise ValueError("parameter_grid must be a nonempty dictionary.")
            forbidden = {"mapper_keys", "optimizers", "parameter_grid", "repeats"}
            if forbidden.intersection(parameter_grid):
                raise ValueError("Use mapper, optimizer, and repeats in matrix settings.")
            values = dict(parameter_grid)
            values.setdefault("mapper", "PT")
            values.setdefault("shots", 1024)
            values.setdefault("optimizer", "COBYLA")
            values.setdefault("maxiter", maxiter)
            values.setdefault("seed", seed)
            values.setdefault("seed_mode", seed_mode)
            self._grid = {
                key: tuple(value) if isinstance(value, list) else (value,)
                for key, value in values.items()
            }
            if any(not values for values in self._grid.values()):
                raise ValueError("Matrix value lists must not be empty.")
            self.mapper_keys = tuple(str(value).upper() for value in self._grid["mapper"])
            self.shots = tuple(self._grid["shots"])
            self.optimizers = tuple(str(value).upper() for value in self._grid["optimizer"])
        for parameters in self._parameter_combinations():
            MolecularExperiment.benchmark(**parameters, **self.molecular_settings)

    @classmethod
    def matrix(
        cls,
        *,
        repeats: int = 1,
        max_estimated_seconds: float = 300.0,
        allow_long_runs: bool = False,
        **parameters,
    ) -> BenchmarkCampaign:
        """Build a benchmark matrix from scalar and list-valued parameters."""
        return cls(
            parameter_grid=parameters,
            repeats=repeats,
            max_estimated_seconds=max_estimated_seconds,
            allow_long_runs=allow_long_runs,
        )

    def _parameter_combinations(self) -> Iterator[dict]:
        if self._grid is None:
            for mapper, nominal_shots, optimizer in product(
                self.mapper_keys, self.shots, self.optimizers
            ):
                yield {
                    "mapper": mapper,
                    "shots": nominal_shots,
                    "optimizer": optimizer,
                    "maxiter": self.maxiter,
                    "seed": self.seed,
                    "seed_mode": self.seed_mode,
                }
        else:
            keys = tuple(self._grid)
            for values in product(*(self._grid[key] for key in keys)):
                yield dict(zip(keys, values, strict=True))

    def __len__(self) -> int:
        combinations = (
            len(self.mapper_keys) * len(self.shots) * len(self.optimizers)
            if self._grid is None
            else _product_length(self._grid)
        )
        return self.repeats * combinations

    def __iter__(self) -> Iterator[BenchmarkCase]:
        for repeat in range(self.repeats):
            for parameters in self._parameter_combinations():
                experiment = MolecularExperiment.benchmark(**parameters, **self.molecular_settings)
                yield BenchmarkCase(
                    repeat,
                    str(parameters["mapper"]).upper(),
                    parameters["shots"],
                    str(parameters["optimizer"]).upper(),
                    experiment,
                    parameters,
                    self.max_estimated_seconds,
                    self.allow_long_runs,
                )

    def preflight(self) -> list[dict]:
        """Estimate every case without running chemistry, simulation, or hardware."""
        return [
            {"repeat": case.repeat, **case.parameters, "safety": case.safety()} for case in self
        ]

    def run(self) -> list[dict]:
        """Run safe cases and return explicit skipped records for unsafe cases."""
        records = []
        for case in self:
            safety = case.safety()
            if not safety["safe"] and not self.allow_long_runs:
                records.append(
                    {
                        "status": "skipped",
                        "benchmark": {"repeat": case.repeat, **case.parameters},
                        "benchmark_safety": safety,
                    }
                )
                continue
            records.append(case.solve())
        return records


def _product_length(grid: dict[str, tuple]) -> int:
    """Return the number of combinations without materializing them."""
    result = 1
    for values in grid.values():
        result *= len(values)
    return result
