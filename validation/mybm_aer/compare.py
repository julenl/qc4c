#!/usr/bin/env python3
"""Run paired, local-only MyBM and QC4C Aer workflows and compare them."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from qc4c import MolecularExperiment


@dataclass(frozen=True)
class ComparisonSettings:
    """One deliberately small, exactly paired research workflow."""

    geometry: str = "H 0.0 0.0 0.0; H 0.0 0.0 0.735"
    basis: str = "sto3g"
    charge: int = 0
    spin: int = 0
    mapper: str = "PT"
    shots: int = 256
    maxiter: int = 8
    optimizer: str = "COBYLA"
    resilience: int = 0
    seed_simulator: int = 7
    seed_transpiler: int = 7
    seed_optimizer: int = 7
    p1: float = 0.003
    p2: float = 0.02


@contextlib.contextmanager
def working_directory(path: Path):
    """Temporarily satisfy MyBM's relative defaults.yaml lookup."""
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def build_backend(mode: str, settings: ComparisonSettings) -> AerSimulator:
    """Construct the backend recipe used by MyBM's Simulator_result.py."""
    if mode == "noiseless":
        return AerSimulator(method="statevector", seed_simulator=settings.seed_simulator)
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(
        depolarizing_error(settings.p1, 1),
        ["u1", "u2", "u3", "rz", "sx", "x"],
    )
    noise.add_all_qubit_quantum_error(depolarizing_error(settings.p2, 2), ["cx"])
    return AerSimulator(
        method="automatic",
        noise_model=noise,
        seed_simulator=settings.seed_simulator,
    )


def import_mybm(root: Path):
    """Import MyBM while making any Runtime construction fail closed."""
    if not (root / "myBM.py").is_file():
        raise FileNotFoundError(f"MyBM checkout not found: {root}")
    runtime = types.ModuleType("qiskit_ibm_runtime")

    class RuntimeDisabled:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("IBM Runtime is disabled in the Aer equivalence laboratory.")

    runtime.QiskitRuntimeService = RuntimeDisabled
    sys.modules["qiskit_ibm_runtime"] = runtime
    for location in (root / "utils", root):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    with working_directory(root):
        import utils.MyExperiment as module
        from utils.io_rw import loadDefaults

    return module, loadDefaults


def run_mybm(module, load_defaults, root: Path, mode: str, settings: ComparisonSettings):
    """Run the same MyExp path orchestrated by myBM.py, with an Aer-only factory."""
    from qiskit_algorithms.utils import algorithm_globals

    module.getBackend = lambda *args, **kwargs: build_backend(mode, settings)
    with working_directory(root):
        requested = load_defaults()
    requested.update(
        {
            "runtime": False,
            "simulated": True,
            "on_session": False,
            "runNoiseless": mode == "noiseless",
            "atom": settings.geometry,
            "basis": settings.basis,
            "charge": settings.charge,
            "spin": settings.spin,
            "active_space": "none",
            "shots": settings.shots,
            "maxiter": settings.maxiter,
            "resilience": settings.resilience,
            "seed": settings.seed_simulator,
            "seed_transpiler": settings.seed_transpiler,
            "random_seed": False,
            "hw_backend": None,
            "mock_backend": None,
            "forceAccount": None,
            "checkpoint_each_eval": False,
            "no_progress": True,
            "results_dir": None,
            "testRun": False,
        }
    )
    experiment = module.MyExp(**requested)
    # MyExp.reset() intentionally randomizes these in normal campaigns. The paired
    # fixed-seed case makes all three sources explicit after construction.
    experiment.seed = settings.seed_simulator
    experiment.seed_transpiler = settings.seed_transpiler
    algorithm_globals.random_seed = settings.seed_optimizer
    experiment.backend = build_backend(mode, settings)
    experiment.build(mapper_key=settings.mapper)
    result = experiment.run(optimizer_str=settings.optimizer)
    native = json.loads(experiment.save(toFile=False))
    return experiment, result, native


def run_qc4c(mode: str, settings: ComparisonSettings):
    """Run the QC4C compatibility profile with the same resolved values."""
    kwargs = {
        "mapper": settings.mapper,
        "shots": settings.shots,
        "optimizer": settings.optimizer,
        "maxiter": settings.maxiter,
        "seed": settings.seed_simulator,
        "seed_mode": "fixed",
        "seed_transpiler": settings.seed_transpiler,
        "seed_optimizer": settings.seed_optimizer,
        "geometry": settings.geometry,
        "basis": settings.basis,
        "charge": settings.charge,
        "multiplicity": settings.spin + 1,
    }
    if mode == "noisy":
        kwargs.update(noise_p1=settings.p1, noise_p2=settings.p2)
    experiment = MolecularExperiment.benchmark(**kwargs)
    record = experiment.solve()
    native = {
        "schema_version": 1,
        "kind": "qc4c.molecular_experiment",
        "configuration": experiment.configuration(),
        "runs": [record],
    }
    return experiment, record, native


def canonical_operator(labels, coefficients):
    """Normalize Pauli order and complex representation for direct comparison."""
    rows = []
    for label, coefficient in zip(labels, coefficients, strict=True):
        if isinstance(coefficient, complex):
            value = [float(coefficient.real), float(coefficient.imag)]
        else:
            value = [float(coefficient[0]), float(coefficient[1])]
        rows.append([label, value])
    return sorted(rows)


def strip_noise_ids(value: Any) -> Any:
    """Remove random Aer QuantumError UUIDs while retaining model semantics."""
    if isinstance(value, dict):
        return {key: strip_noise_ids(item) for key, item in value.items() if key != "id"}
    if isinstance(value, list):
        return [strip_noise_ids(item) for item in value]
    if type(value).__module__.startswith("numpy"):
        return value.item()
    return value


def effective_mybm(experiment, settings: ComparisonSettings) -> dict:
    """Extract only settings that affect this calculation."""
    operator = experiment.operator.to_list()
    noise = getattr(experiment.backend.options, "noise_model", None)
    return {
        "chemistry": {
            "geometry": settings.geometry,
            "basis": experiment.basis,
            "charge": experiment.charge,
            "spin": experiment.spin,
            "num_particles": list(experiment.problem.num_particles),
            "num_spatial_orbitals": experiment.problem.num_spatial_orbitals,
        },
        "mapping": {
            "key": experiment.mapper_key,
            "class": type(experiment.mapper).__name__,
            "qubits": experiment.operator.num_qubits,
        },
        "method": {
            "ansatz": type(experiment.ansatz).__name__,
            "excitations": experiment.ansatz.excitations,
            "parameters": experiment.ansatz.num_parameters,
            "initial_point": list(experiment.x0),
            "optimizer": experiment.optimizer_str,
            "maxiter": experiment.maxiter,
        },
        "execution": {
            "primitive": type(experiment.estimator).__name__,
            "shots": experiment.shots,
            "precision": experiment.precision,
            "optimization_level": experiment.optimization_level,
            "seed_simulator": experiment.seed,
            "seed_transpiler": experiment.seed_transpiler,
            "seed_optimizer": settings.seed_optimizer,
            "simulator_method": experiment.backend.options.method,
        },
        "operator": canonical_operator(
            [label for label, _ in operator], [coefficient for _, coefficient in operator]
        ),
        "circuit": {
            "operations": dict(experiment.ansatz_isa.count_ops()),
            "depth": experiment.ansatz_isa.depth(),
            "size": experiment.ansatz_isa.size(),
        },
        "noise_model": strip_noise_ids(noise.to_dict() if noise is not None else {"errors": []}),
    }


def effective_qc4c(record: dict) -> dict:
    """Project QC4C's resolved record onto the same effective calculation fields."""
    resolved = record["resolved"]
    backend = resolved["backend"]
    return {
        "chemistry": {
            "geometry": "H 0.0 0.0 0.0; H 0.0 0.0 0.735",
            "basis": record["requested"]["molecule"]["basis"],
            "charge": record["requested"]["molecule"]["charge"],
            "spin": record["requested"]["molecule"]["multiplicity"] - 1,
            "num_particles": resolved["num_particles"],
            "num_spatial_orbitals": resolved["num_spatial_orbitals"],
        },
        "mapping": {
            "key": "PT",
            "class": resolved["mapper_class"],
            "qubits": resolved["qubits"],
        },
        "method": {
            "ansatz": "UCC",
            "excitations": "d",
            "parameters": len(resolved["parameter_names"]),
            "initial_point": resolved["initial_point"],
            "optimizer": resolved["optimizer"],
            "maxiter": record["requested"]["method"]["maxiter"],
        },
        "execution": {
            "primitive": "EstimatorV2",
            "shots": backend["nominal_shots"],
            "precision": backend["estimator_precision"],
            "optimization_level": backend["transpiler_optimization_level"],
            "seed_simulator": backend["seed_simulator"],
            "seed_transpiler": backend["seed_transpiler"],
            "seed_optimizer": backend["seed_optimizer"],
            "simulator_method": backend["simulator_method"],
        },
        "operator": canonical_operator(
            resolved["hamiltonian"]["paulis"], resolved["hamiltonian"]["coefficients"]
        ),
        "circuit": {
            "operations": resolved["circuit"]["operations"],
            "depth": resolved["circuit"]["depth"],
            "size": sum(resolved["circuit"]["operations"].values()),
        },
        "noise_model": strip_noise_ids(backend["noise_model"]),
    }


def compare_case(mode, my_experiment, my_result, my_native, qc_record, qc_native) -> dict:
    """Compare effective code, every objective evaluation, result and schema."""
    settings = ComparisonSettings()
    my_effective = effective_mybm(my_experiment, settings)
    qc_effective = effective_qc4c(qc_record)
    my_history = [float(value) for value in my_experiment.cost_hist["energies"]]
    qc_history = [float(row["electronic_energy"]) for row in qc_record["evaluations"]]
    checks = {
        "chemistry": my_effective["chemistry"] == qc_effective["chemistry"],
        "mapping": my_effective["mapping"] == qc_effective["mapping"],
        "method": my_effective["method"] == qc_effective["method"],
        "execution": my_effective["execution"] == qc_effective["execution"],
        "operator": np.allclose(
            [row[1] for row in my_effective["operator"]],
            [row[1] for row in qc_effective["operator"]],
            atol=1e-12,
            rtol=0,
        )
        and [row[0] for row in my_effective["operator"]]
        == [row[0] for row in qc_effective["operator"]],
        "circuit": my_effective["circuit"] == qc_effective["circuit"],
        "noise_model": my_effective["noise_model"] == qc_effective["noise_model"],
        "evaluation_history": len(my_history) == len(qc_history)
        and np.allclose(my_history, qc_history, atol=1e-12, rtol=0),
        "optimizer_result": math.isclose(
            float(my_result.fun),
            float(qc_record["results"]["electronic_energy"]),
            abs_tol=1e-12,
            rel_tol=0,
        ),
    }
    return {
        "mode": mode,
        "checks": checks,
        "all_equivalent": all(checks.values()),
        "effective": {"mybm": my_effective, "qc4c": qc_effective},
        "results": {
            "mybm_energy": float(my_result.fun),
            "qc4c_energy": qc_record["results"]["electronic_energy"],
            "absolute_difference": abs(
                float(my_result.fun) - qc_record["results"]["electronic_energy"]
            ),
            "mybm_evaluations": my_history,
            "qc4c_evaluations": qc_history,
        },
        "formats": {
            "mybm_top_level": list(my_native),
            "mybm_sections": {
                key: list(value) if isinstance(value, dict) else type(value).__name__
                for key, value in my_native.items()
            },
            "qc4c_top_level": list(qc_native),
            "qc4c_run_sections": list(qc_record),
            "equivalent_field_paths": {
                "energy": ["result.energy", "runs[-1].results.electronic_energy"],
                "history": [
                    "execution.observed.cost_function_history.energies",
                    "runs[-1].evaluations[*].electronic_energy",
                ],
                "backend": ["backend_snapshot", "runs[-1].resolved.backend"],
            },
        },
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n")


def run(mybm_root: Path, output: Path) -> dict:
    """Execute both paired cases, write evidence and return the full report."""
    output.mkdir(parents=True, exist_ok=True)
    module, load_defaults = import_mybm(mybm_root)
    settings = ComparisonSettings()
    cases = []
    for mode in ("noiseless", "noisy"):
        my_experiment, my_result, my_native = run_mybm(
            module, load_defaults, mybm_root, mode, settings
        )
        _, qc_record, qc_native = run_qc4c(mode, settings)
        write_json(output / f"mybm-{mode}.json", my_native)
        write_json(output / f"qc4c-{mode}.json", qc_native)
        cases.append(compare_case(mode, my_experiment, my_result, my_native, qc_record, qc_native))
    report = {
        "scope": "local Aer only; no provider service or credentials",
        "settings": asdict(settings),
        "cases": cases,
        "all_equivalent": all(case["all_equivalent"] for case in cases),
    }
    write_json(output / "report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mybm-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.mybm_root.resolve(), args.output.resolve())
    print(
        json.dumps(
            {
                "all_equivalent": report["all_equivalent"],
                "cases": [
                    {
                        "mode": case["mode"],
                        "energy_difference": case["results"]["absolute_difference"],
                        "checks": case["checks"],
                    }
                    for case in report["cases"]
                ],
            },
            indent=2,
        )
    )
    return 0 if report["all_equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
