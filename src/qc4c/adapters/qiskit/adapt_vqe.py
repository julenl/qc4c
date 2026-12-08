"""Qiskit implementation of chemistry-oriented ADAPT-VQE."""

import math

import numpy as np

from qc4c.adapters.qiskit.chemistry import prepare_problem
from qc4c.adapters.qiskit.mapping import build_mapper
from qc4c.adapters.qiskit.simulation import noise_model
from qc4c.io.archive import plain_data
from qc4c.results.record import timestamp


def solve(molecule, mapping, backend, method, record: dict):
    """Run ADAPT-VQE locally and save adaptive and inner-VQE diagnostics."""
    if backend.name == "hardware":
        raise NotImplementedError(
            "ADAPT-VQE hardware execution is not enabled yet; use local statevector or Aer."
        )
    if backend.evaluation != "estimator":
        raise ValueError("ADAPT-VQE requires estimator evaluation.")

    from pyscf import lib
    from qiskit import QuantumCircuit
    from qiskit.primitives import StatevectorEstimator
    from qiskit_algorithms import VQE as NativeVQE
    from qiskit_algorithms import AdaptVQE as NativeAdaptVQE
    from qiskit_algorithms.optimizers import COBYLA, SLSQP, SPSA
    from qiskit_algorithms.utils import algorithm_globals
    from qiskit_nature.second_q.circuit.library import UCC, HartreeFock

    problem = prepare_problem(molecule)
    native_mapper = build_mapper(mapping, problem=problem)
    operator = native_mapper.map(problem.hamiltonian.second_q_op()).sort()
    initial_state = HartreeFock(
        problem.num_spatial_orbitals,
        problem.num_particles,
        native_mapper,
    )
    pool = UCC(
        problem.num_spatial_orbitals,
        problem.num_particles,
        "d" if method.excitation_pool == "UCCD" else "sd",
        native_mapper,
    )
    precision = 0.0 if backend.shots is None else 1.0 / math.sqrt(backend.shots)
    transpiler = None
    if backend.name == "statevector":
        estimator = StatevectorEstimator(default_precision=precision, seed=backend.seed)
    else:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import EstimatorV2

        options = {
            "method": backend.resolved_simulator_method,
            "device": "CPU",
            "max_parallel_threads": 1,
            "seed_simulator": backend.seed,
        }
        if backend.has_noise:
            options["noise_model"] = noise_model(backend)
        aer = AerSimulator(**options)
        estimator = EstimatorV2.from_backend(aer)
        estimator.options.run_options["seed_simulator"] = backend.seed
        if backend.transpilation == "backend":
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

            transpiler = generate_preset_pass_manager(
                target=aer.target,
                optimization_level=backend.optimization_level,
                seed_transpiler=backend.seed_transpiler,
            )

    optimizers = {
        "SLSQP": lambda: SLSQP(maxiter=method.maxiter),
        "COBYLA": lambda: COBYLA(maxiter=method.maxiter),
        "SPSA": lambda: SPSA(maxiter=method.maxiter),
    }
    algorithm_globals.random_seed = backend.resolved_optimizer_seed
    offset = sum(float(value) for value in problem.hamiltonian.constants.values())

    def callback(count, parameters, energy, metadata):
        record["evaluations"].append(
            {
                "index": len(record["evaluations"]),
                "inner_vqe_evaluation": int(count),
                "parameters": np.asarray(parameters, dtype=float).reshape(-1).tolist(),
                "electronic_energy": float(energy),
                "total_energy": float(energy) + offset,
                "standard_error": None,
                "seed_simulator": backend.seed,
                "started_at": None,
                "finished_at": timestamp(),
                "native": {"metadata": plain_data(metadata)},
            }
        )

    inner = NativeVQE(
        estimator,
        QuantumCircuit(operator.num_qubits),
        optimizers[method.optimizer](),
        callback=callback,
        transpiler=transpiler,
    )
    adaptive = NativeAdaptVQE(
        inner,
        gradient_threshold=method.gradient_threshold,
        eigenvalue_threshold=method.eigenvalue_threshold,
        max_iterations=method.max_adapt_iterations,
        operators=pool.operators,
        initial_state=initial_state,
    )
    result = adaptive.compute_minimum_eigenvalue(operator)
    electronic_energy = float(np.real(result.eigenvalue))
    optimum = np.asarray(result.optimal_point, dtype=float)
    record["resolved"] = {
        "framework": "qiskit",
        "method": "ADAPT-VQE",
        "optimizer": method.optimizer,
        "optimizer_seed": backend.resolved_optimizer_seed,
        "chemistry_engine": "pyscf",
        "scf_settings": {"threads": lib.num_threads(), "converged": True},
        "num_particles": list(problem.num_particles),
        "num_spatial_orbitals": problem.num_spatial_orbitals,
        "energy_constants_hartree": {
            key: float(value) for key, value in problem.hamiltonian.constants.items()
        },
        "mapper_class": type(native_mapper).__name__,
        "qubits": operator.num_qubits,
        "excitation_pool": method.excitation_pool,
        "pool_size": len(pool.operators),
        "transpilation_policy": "per_ansatz_growth" if transpiler else "none",
        "backend": {
            "name": backend.name,
            "evaluation": backend.evaluation,
            "nominal_shots": backend.shots,
            "estimator_precision": precision,
            "noise_strength": backend.strength,
            "two_qubit_noise_strength": backend.two_qubit_strength,
            "seed_simulator": backend.seed,
            "seed_transpiler": backend.seed_transpiler,
        },
    }
    record["parameter_selection"] = {
        "optimizer_result": {
            "parameters": optimum.tolist(),
            "electronic_energy": electronic_energy,
        },
        "reported_source": "adapt_vqe_result",
    }
    record["results"] = {
        "energy_unit": "hartree",
        "total_energy": electronic_energy + offset,
        "electronic_energy": electronic_energy,
        "standard_error": None,
        "parameters": optimum.tolist(),
        "converged": getattr(result.termination_criterion, "name", "") == "CONVERGED",
        "adaptive_iterations": int(result.num_iterations),
        "final_max_gradient": float(result.final_max_gradient),
        "termination_criterion": str(result.termination_criterion),
        "selected_operator_count": int(result.optimal_circuit.num_parameters),
        "uncertainty_scope": "primitive and adaptive-algorithm metadata; no combined error bar",
    }
    return problem
