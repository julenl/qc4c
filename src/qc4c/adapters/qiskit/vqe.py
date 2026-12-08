"""Prepare a molecular problem and run Estimator-based VQE."""

import numpy as np

from qc4c.adapters.qiskit.chemistry import prepare_problem
from qc4c.adapters.qiskit.mapping import build_mapper
from qc4c.adapters.qiskit.reference import exact_reference
from qc4c.adapters.qiskit.runtime import RuntimeEvaluator
from qc4c.adapters.qiskit.simulation import Evaluator


def solve(molecule, mapping, backend, method, record: dict):
    """Execute VQE, updating a plain-data record; return the prepared native problem."""
    from pyscf import lib
    from qiskit_nature.second_q.circuit.library import UCC, HartreeFock

    problem = prepare_problem(molecule)
    native_mapper = build_mapper(mapping, problem=problem)
    operator = native_mapper.map(problem.hamiltonian.second_q_op())
    if operator is None or operator.num_qubits == 0:
        raise ValueError("This initial VQE implementation requires at least one mapped qubit.")
    # Native construction can emit equivalent Pauli terms in a process-dependent
    # order. Canonical ordering makes shot allocation and seeded measurements stable.
    operator = operator.sort()
    constants = {key: float(value) for key, value in problem.hamiltonian.constants.items()}
    offset = sum(constants.values())
    reference = exact_reference(operator, offset)
    ansatz = UCC(
        problem.num_spatial_orbitals,
        problem.num_particles,
        "d" if method.ansatz == "UCCD" else "sd",
        native_mapper,
        initial_state=HartreeFock(
            problem.num_spatial_orbitals, problem.num_particles, native_mapper
        ),
    )
    initial = (
        np.zeros(ansatz.num_parameters)
        if method.initial_point is None
        else np.array(method.initial_point, dtype=float)
    )
    if initial.shape != (ansatz.num_parameters,):
        raise ValueError(
            f"initial_point must contain {ansatz.num_parameters} {method.ansatz} parameters."
        )
    if backend.name == "hardware":
        evaluator = RuntimeEvaluator(backend, ansatz, operator)
    else:
        evaluator = Evaluator(backend, ansatz, operator)
    try:
        optimizer_name = method.optimizer
        if optimizer_name == "AUTO":
            optimizer_name = "COBYLA" if backend.shots is not None else "SLSQP"
        from qiskit_algorithms.utils import algorithm_globals

        algorithm_globals.random_seed = backend.resolved_optimizer_seed
        record["resolved"] = {
            "framework": "qiskit",
            "optimizer": optimizer_name,
            "optimizer_seed": backend.resolved_optimizer_seed,
            "scf_settings": {
                "tolerance": 1e-9,
                "max_cycle": 50,
                "converged": True,
                "threads": lib.num_threads(),
            },
            "chemistry_engine": "pyscf",
            "hf_method": "RHF" if molecule.multiplicity == 1 else "ROHF",
            "num_particles": list(problem.num_particles),
            "num_spatial_orbitals": problem.num_spatial_orbitals,
            "energy_constants_hartree": constants,
            "hartree_fock_energy": float(problem.reference_energy),
            "exact_reference": reference,
            "mapper_class": type(native_mapper).__name__,
            "mapping": {
                "name": mapping.name,
                "particles": list(problem.num_particles)
                if mapping.particles == "auto" and mapping.name == "parity"
                else mapping.particles,
                "tapering": mapping.tapering,
            },
            "qubits": operator.num_qubits,
            "ansatz": method.ansatz,
            "initial_state": "HartreeFock",
            "initial_point": initial.tolist(),
            "parameter_names": [str(p) for p in ansatz.parameters],
            "backend": {
                "name": backend.name,
                "device": "QPU" if backend.name == "hardware" else "CPU",
                "shots_per_pauli_term": backend.shots if backend.evaluation == "pauli" else None,
                "evaluation": backend.evaluation,
                "nominal_shots": backend.shots if backend.evaluation == "estimator" else None,
                "estimator_precision": (
                    1.0 / np.sqrt(backend.shots)
                    if backend.evaluation == "estimator" and backend.shots is not None
                    else 0.0
                    if backend.evaluation == "estimator"
                    else None
                ),
                "method": None if backend.name == "hardware" else backend.resolved_simulator_method,
                "noise_strength": backend.strength,
                "two_qubit_noise_strength": backend.two_qubit_strength,
                "one_qubit_noise_gates": list(backend.one_qubit_noise_gates),
                "two_qubit_noise_gates": list(backend.two_qubit_noise_gates),
                "noise_model": evaluator.noise_snapshot,
                "coupling_map": (
                    None
                    if backend.name != "hardware"
                    else [list(edge) for edge in evaluator.backend.coupling_map.get_edges()]
                    if getattr(evaluator.backend, "coupling_map", None) is not None
                    else None
                ),
                "connectivity": "hardware-target" if backend.name == "hardware" else "all-to-all",
                "physical_qubit_layout": None,
                "calibration": None,
                "basis_gates": (
                    sorted(evaluator.backend.target.operation_names)
                    if backend.transpilation == "backend"
                    else ["rz", "sx", "x", "cx", "id"]
                ),
                "transpiler_optimization_level": backend.optimization_level,
                "transpilation": backend.transpilation,
                "transpilation_policy": backend.transpilation_policy,
                "seed_transpiler_policy": backend.seed_transpiler_policy,
                "refresh_target_each_evaluation": backend.refresh_target_each_evaluation,
                "seed_simulator": backend.seed,
                "seed_transpiler": backend.seed_transpiler,
                "seed_optimizer": backend.resolved_optimizer_seed,
                "simulator_method": (
                    None if backend.name == "hardware" else backend.resolved_simulator_method
                ),
                "max_parallel_threads": 1 if backend.name == "aer" else None,
                "runtime_backend": backend.runtime_backend,
                "runtime_account": backend.runtime_account,
                "runtime_instance": backend.runtime_instance,
                "execution_mode": backend.execution_mode,
                "session_max_time": backend.session_max_time,
                "resilience_level": backend.resilience_level,
            },
            "circuit": {
                "depth": evaluator.circuit.depth(),
                "operations": dict(evaluator.circuit.count_ops()),
                "parameterized_qasm": _qasm(evaluator.circuit),
            },
            "hamiltonian": {
                "paulis": [label for label, _ in operator.to_list()],
                "coefficients": [[float(c.real), float(c.imag)] for _, c in operator.to_list()],
            },
        }

        def objective(point):
            evaluation = evaluator.evaluate(point)
            evaluation["index"] = len(record["evaluations"])
            evaluation["total_energy"] = evaluation["electronic_energy"] + offset
            record["evaluations"].append(evaluation)
            return evaluation["electronic_energy"]

        if ansatz.num_parameters:
            from qiskit_algorithms.optimizers import COBYLA, SLSQP, SPSA

            cobyla_settings = {"maxiter": method.maxiter}
            slsqp_settings = {"maxiter": method.maxiter}
            if method.tolerance is not None:
                cobyla_settings["tol"] = method.tolerance
                slsqp_settings.update(ftol=method.tolerance, tol=method.tolerance)
            optimizers = {
                "COBYLA": lambda: COBYLA(**cobyla_settings),
                "SLSQP": lambda: SLSQP(**slsqp_settings),
                "SPSA": lambda: SPSA(maxiter=method.maxiter),
            }
            result = optimizers[optimizer_name]().minimize(objective, initial)
            optimum = result.x
            optimizer = {
                "success": (
                    bool(result.success) if getattr(result, "success", None) is not None else None
                ),
                "message": str(result.message) if getattr(result, "message", None) else None,
                "nfev": int(result.nfev) if getattr(result, "nfev", None) is not None else None,
                "nit": int(result.nit) if getattr(result, "nit", None) is not None else None,
                "objective_energy": float(result.fun),
            }
        else:
            optimum = initial
            only_evaluation = objective(optimum)
            optimizer = {
                "success": True,
                "message": "No variational parameters.",
                "nfev": 1,
                "nit": 0,
                "objective_energy": only_evaluation,
            }
        evaluations = record["evaluations"]
        best = (
            min(evaluations, key=lambda entry: entry["electronic_energy"]) if evaluations else None
        )
        last = evaluations[-1] if evaluations else None
        if method.final_evaluation:
            # This explicit estimate is useful for ordinary calculations. The benchmark
            # profile disables it to reproduce MyBM's optimizer-only evaluation history.
            objective(optimum)
            reported = record["evaluations"][-1]
            reported_energy = reported["electronic_energy"]
            standard_error = reported["standard_error"]
            source = "fresh_final_evaluation"
        else:
            reported = None
            reported_energy = optimizer["objective_energy"]
            standard_error = None
            source = "optimizer_result"
        record["parameter_selection"] = {
            "best_observed": _selection(best),
            "last_evaluated": _selection(last),
            "optimizer_result": {
                "parameters": [float(value) for value in optimum],
                "electronic_energy": optimizer["objective_energy"],
            },
            "reported_source": source,
        }
        record["results"] = {
            "energy_unit": "hartree",
            "total_energy": reported_energy + offset,
            "electronic_energy": reported_energy,
            "standard_error": standard_error,
            "parameters": optimum.tolist(),
            "optimizer": optimizer,
            "converged": optimizer["success"],
            "uncertainty_scope": (
                "measurement sampling at freshly evaluated final parameters only; "
                "excludes optimizer and model error"
                if method.final_evaluation
                else "not independently estimated for the optimizer result"
            ),
            "exact_reference": reference,
        }
    finally:
        evaluator.close()
    return problem


def _qasm(circuit) -> str:
    """Store the actual compiled parameterized ansatz as a portable text artifact."""
    from qiskit import qasm3

    return qasm3.dumps(circuit)


def _selection(evaluation: dict | None) -> dict | None:
    """Extract the portable fields needed to distinguish benchmark parameter sets."""
    if evaluation is None:
        return None
    return {
        "index": evaluation["index"],
        "parameters": evaluation["parameters"],
        "electronic_energy": evaluation["electronic_energy"],
        "standard_error": evaluation["standard_error"],
    }
