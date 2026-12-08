"""Qiskit Addon SQD workflow for molecular fermionic Hamiltonians."""

from functools import partial

import numpy as np

from qc4c.adapters.qiskit.chemistry import prepare_problem
from qc4c.adapters.qiskit.simulation import noise_model
from qc4c.results.record import timestamp


def _samples(problem, backend, method):
    """Build explicit uniform reference samples or sample the Hartree-Fock circuit."""
    if method.sample_source == "uniform":
        from qiskit_addon_sqd.counts import generate_bit_array_uniform

        return generate_bit_array_uniform(
            method.num_samples,
            2 * problem.num_spatial_orbitals,
            rand_seed=np.random.default_rng(method.seed),
        ), {"source": "uniform_reference", "job_id": None}
    if backend.name == "hardware":
        raise NotImplementedError("SQD hardware sampling is not enabled yet; use local Aer.")

    from qiskit import transpile
    from qiskit.primitives import BackendSamplerV2, BitArray, StatevectorSampler
    from qiskit_nature.second_q.circuit.library import HartreeFock
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    circuit = HartreeFock(
        problem.num_spatial_orbitals,
        problem.num_particles,
        JordanWignerMapper(),
    )
    circuit.measure_all()
    if backend.name == "statevector":
        sampler = StatevectorSampler(default_shots=method.num_samples, seed=method.seed)
        compiled = circuit
    else:
        from qiskit_aer import AerSimulator

        options = {
            "method": backend.resolved_simulator_method,
            "device": "CPU",
            "max_parallel_threads": 1,
            "seed_simulator": backend.seed,
        }
        if backend.has_noise:
            options["noise_model"] = noise_model(backend)
        aer = AerSimulator(**options)
        compiled = transpile(
            circuit,
            backend=aer,
            optimization_level=backend.optimization_level,
            seed_transpiler=backend.seed_transpiler,
        )
        sampler = BackendSamplerV2(backend=aer, options={"seed_simulator": backend.seed})
    job = sampler.run([compiled], shots=method.num_samples)
    result = job.result()[0]
    counts = result.data.meas.get_counts()
    return BitArray.from_counts(counts, num_bits=2 * problem.num_spatial_orbitals), {
        "source": "hartree_fock_sampler",
        "job_id": job.job_id(),
        "counts": counts,
        "circuit_depth": compiled.depth(),
        "circuit_operations": dict(compiled.count_ops()),
    }


def solve(molecule, mapping, backend, method, record: dict):
    """Sample configurations and run self-consistent fermionic SQD."""
    from pyscf import lib
    from qiskit_addon_sqd.fermion import (
        diagonalize_fermionic_hamiltonian,
        solve_sci_batch,
    )
    from qiskit_nature.second_q.operators.tensor_ordering import to_chemist_ordering

    problem = prepare_problem(molecule)
    integrals = problem.hamiltonian.electronic_integrals
    one_body = np.asarray(integrals.alpha["+-"])
    two_body = np.asarray(to_chemist_ordering(np.asarray(integrals.alpha["++--"])))
    bit_array, sampling = _samples(problem, backend, method)
    offset = sum(float(value) for value in problem.hamiltonian.constants.values())
    history = []

    def callback(results):
        iteration = len(history)
        entries = []
        for batch, result in enumerate(results):
            dimension = int(np.prod(result.sci_state.amplitudes.shape))
            entries.append(
                {
                    "batch": batch,
                    "electronic_energy": float(result.energy),
                    "total_energy": float(result.energy) + offset,
                    "subspace_dimension": dimension,
                    "orbital_occupancies": [
                        np.asarray(values, dtype=float).tolist()
                        for values in result.orbital_occupancies
                    ],
                }
            )
        history.append(entries)
        record["evaluations"].append(
            {
                "index": iteration,
                "parameters": [],
                "electronic_energy": min(entry["electronic_energy"] for entry in entries),
                "total_energy": min(entry["total_energy"] for entry in entries),
                "standard_error": None,
                "seed_simulator": backend.seed,
                "started_at": None,
                "finished_at": timestamp(),
                "native": {"subspaces": entries},
            }
        )

    solver = partial(
        solve_sci_batch,
        spin_sq=method.spin_squared,
        max_cycle=max(100, method.max_iterations),
    )
    result = diagonalize_fermionic_hamiltonian(
        one_body,
        two_body,
        bit_array,
        samples_per_batch=method.samples_per_batch,
        norb=problem.num_spatial_orbitals,
        nelec=problem.num_particles,
        num_batches=method.num_batches,
        energy_tol=method.energy_tolerance,
        occupancies_tol=method.occupancies_tolerance,
        max_iterations=method.max_iterations,
        sci_solver=solver,
        max_dim=method.max_dimension,
        callback=callback,
        seed=method.seed,
    )
    electronic_energy = float(result.energy)
    dimension = int(np.prod(result.sci_state.amplitudes.shape))
    record["resolved"] = {
        "framework": "qiskit",
        "method": "SQD",
        "chemistry_engine": "pyscf",
        "scf_settings": {"threads": lib.num_threads(), "converged": True},
        "num_particles": list(problem.num_particles),
        "num_spatial_orbitals": problem.num_spatial_orbitals,
        "energy_constants_hartree": {
            key: float(value) for key, value in problem.hamiltonian.constants.items()
        },
        "mapping": {
            "name": "occupation-bitstrings",
            "configured_qc4c_mapper_used": False,
            "reason": "Fermionic SQD consumes alpha/beta occupation samples directly.",
        },
        "sampling": sampling,
        "num_samples": bit_array.num_shots,
        "num_sample_bits": bit_array.num_bits,
        "samples_per_batch": method.samples_per_batch,
        "num_batches": method.num_batches,
        "seed_sqd": method.seed,
        "backend": {
            "name": backend.name,
            "noise_strength": backend.strength,
            "two_qubit_noise_strength": backend.two_qubit_strength,
        },
    }
    record["parameter_selection"] = None
    record["results"] = {
        "energy_unit": "hartree",
        "total_energy": electronic_energy + offset,
        "electronic_energy": electronic_energy,
        "standard_error": None,
        "parameters": [],
        "converged": len(history) < method.max_iterations,
        "configuration_recovery_iterations": len(history),
        "subspace_dimension": dimension,
        "orbital_occupancies": [
            np.asarray(values, dtype=float).tolist() for values in result.orbital_occupancies
        ],
        "uncertainty_scope": "SQD subspace estimate; no statistical error bar computed",
    }
    return problem
