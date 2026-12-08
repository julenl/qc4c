"""Local Estimator evaluation with an explicit Pauli-measurement alternative."""

import math
import secrets
import time

import numpy as np

from qc4c.execution.backend import Backend
from qc4c.io.archive import plain_data
from qc4c.results.record import _timing, timestamp


def noise_model(settings: Backend):
    """Construct synthetic errors; presets are illustrative, not device calibrations."""
    from qiskit_aer.noise import (
        NoiseModel,
        ReadoutError,
        amplitude_damping_error,
        depolarizing_error,
        phase_damping_error,
    )

    model = NoiseModel()
    p = settings.strength
    p2 = settings.two_qubit_strength
    if not p and not p2:
        return model
    kind = settings.noise_type
    if kind != "readout":
        if kind in ("depolarizing", "combined"):
            one = depolarizing_error(p, 1) if p else None
            two = depolarizing_error(p2, 2) if p2 else None
        else:
            one = (amplitude_damping_error if kind == "amplitude_damping" else phase_damping_error)(
                p
            )
            two = one.tensor(one)
        if one is not None:
            model.add_all_qubit_quantum_error(one, list(settings.one_qubit_noise_gates))
        if two is not None:
            model.add_all_qubit_quantum_error(two, list(settings.two_qubit_noise_gates))
    if p and kind in ("readout", "combined"):
        model.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return model


class Evaluator:
    """Attach an ansatz and Hamiltonian to an Estimator or explicit sampler."""

    def __init__(self, settings: Backend, circuit, observable):
        self.settings = settings
        self.rng = np.random.default_rng(settings.seed)
        self.transpiler_rng = np.random.default_rng(settings.seed_transpiler)
        self.root_seed = settings.seed if settings.seed is not None else secrets.randbits(32)
        self.backend = None
        self.noise_snapshot = None
        self.source_circuit = circuit
        self.source_observable = observable
        self.compile_count = 0
        if settings.name == "aer":
            from qiskit_aer import AerSimulator

            model = noise_model(settings)
            self.noise_snapshot = plain_data(model.to_dict())
            backend_options = {
                "method": settings.resolved_simulator_method,
                "device": "CPU",
                "max_parallel_threads": 1,
                "seed_simulator": settings.seed,
            }
            if settings.has_noise:
                backend_options["noise_model"] = model
            self.backend = AerSimulator(
                **backend_options,
            )
        if settings.transpilation_policy == "once":
            self.circuit, self.observable, self.transpilation = self._compile()
        else:
            self.circuit = circuit
            self.observable = observable
            self.transpilation = None

    def _transpiler_seed(self) -> int:
        policy = self.settings.seed_transpiler_policy
        if policy == "fixed":
            return self.settings.seed_transpiler
        if policy == "random":
            return secrets.randbits(32)
        return int(self.transpiler_rng.integers(0, 2**32))

    def _compile(self):
        """Compile one circuit and transform its observable with the same layout."""
        settings = self.settings
        seed = self._transpiler_seed()
        if settings.transpilation == "backend":
            if self.backend is None:
                raise ValueError("Backend-target transpilation requires an Aer backend.")
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

            manager = generate_preset_pass_manager(
                target=self.backend.target,
                optimization_level=settings.optimization_level,
                seed_transpiler=seed,
            )
            circuit = manager.run(self.source_circuit)
            layout = circuit.layout
            observable = (
                self.source_observable.apply_layout(layout=layout)
                if layout
                else self.source_observable
            )
        else:
            from qiskit import transpile

            circuit = transpile(
                self.source_circuit,
                basis_gates=["rz", "sx", "x", "cx", "id"],
                optimization_level=settings.optimization_level,
                seed_transpiler=seed,
            )
            observable = self.source_observable
        self.compile_count += 1
        metadata = {
            "index": self.compile_count - 1,
            "seed_transpiler": seed,
            "depth": circuit.depth(),
            "operations": dict(circuit.count_ops()),
            "layout": str(circuit.layout) if circuit.layout else None,
        }
        return circuit, observable, metadata

    def evaluate(self, point) -> dict:
        """Evaluate one parameter point, recording the exact seed and job identity."""
        from qiskit import transpile

        settings = self.settings
        seed = (
            self.root_seed
            if settings.seed_policy == "fixed"
            else secrets.randbits(32)
            if settings.seed_policy == "random"
            else int(self.rng.integers(0, 2**32))
        )
        start = timestamp()
        if settings.transpilation_policy == "per_evaluation":
            circuit, observable, transpilation = self._compile()
            self.circuit, self.observable, self.transpilation = circuit, observable, transpilation
        else:
            circuit, observable, transpilation = (
                self.circuit,
                self.observable,
                self.transpilation,
            )
        bound = circuit.assign_parameters(point)
        native = {"job_id": None}
        error = None
        execution_wall_start = None
        execution_cpu_start = None
        if settings.evaluation == "estimator":
            precision = 0.0 if settings.shots is None else 1.0 / math.sqrt(settings.shots)
            if settings.name == "statevector":
                from qiskit.primitives import StatevectorEstimator

                estimator = StatevectorEstimator(default_precision=precision, seed=seed)
            else:
                from qiskit_aer.primitives import EstimatorV2

                estimator = EstimatorV2.from_backend(self.backend)
                estimator.options.run_options["seed_simulator"] = seed
            execution_wall_start = time.perf_counter_ns()
            execution_cpu_start = time.process_time_ns()
            job = estimator.run([(circuit, [observable], [point])], precision=precision)
            result = job.result()
            energy = float(result[0].data.evs[0])
            error = float(result[0].data.stds[0])
            native = {
                "job_id": job.job_id(),
                "primitive": type(estimator).__name__,
                "precision": precision,
                "metadata": plain_data(result[0].metadata),
                "transpilation": transpilation,
            }
        elif settings.name == "statevector":
            from qiskit.quantum_info import Statevector

            execution_wall_start = time.perf_counter_ns()
            execution_cpu_start = time.process_time_ns()
            energy = float(Statevector.from_instruction(bound).expectation_value(observable).real)
            error = 0.0
        elif settings.shots is None:
            bound.save_expectation_value(observable, range(bound.num_qubits), label="energy")
            execution_wall_start = time.perf_counter_ns()
            execution_cpu_start = time.process_time_ns()
            job = self.backend.run(bound, seed_simulator=seed)
            result = job.result()
            if not result.success:
                raise RuntimeError(f"Aer failed: {result.status}")
            energy = float(result.data(0)["energy"])
            error = 0.0
            native = {
                "job_id": job.job_id(),
                "success": result.success,
                "method": result.results[0].metadata.get("method"),
                "transpilation": transpilation,
            }
        else:
            # Independent measurements avoid confusing precision-based Gaussian noise
            # with actual finite-shot sampling. Each nonidentity term gets `shots`.
            circuits, terms = [], []
            energy, variance = 0.0, 0.0
            for label, coefficient in observable.to_list():
                if abs(coefficient.imag) > 1e-10:
                    raise ValueError("Energy observable must have real Pauli coefficients.")
                if set(label) <= {"I"}:
                    energy += coefficient.real
                    continue
                measured = bound.copy()
                measured.barrier()
                qubits = []
                for qubit, pauli in enumerate(reversed(label)):
                    if pauli != "I":
                        qubits.append(qubit)
                    if pauli == "X":
                        measured.h(qubit)
                    elif pauli == "Y":
                        measured.sdg(qubit)
                        measured.h(qubit)
                measured.measure_all()
                circuits.append(measured)
                terms.append((float(coefficient.real), qubits))
            counts_snapshot = []
            if circuits:
                circuits = transpile(
                    circuits,
                    basis_gates=["rz", "sx", "x", "cx", "id"],
                    optimization_level=settings.optimization_level,
                    seed_transpiler=settings.seed_transpiler,
                )
                execution_wall_start = time.perf_counter_ns()
                execution_cpu_start = time.process_time_ns()
                job = self.backend.run(circuits, shots=settings.shots, seed_simulator=seed)
                result = job.result()
                if not result.success:
                    raise RuntimeError(f"Aer failed: {result.status}")
                for index, (coefficient, qubits) in enumerate(terms):
                    counts = result.get_counts(index)
                    actual_shots = sum(counts.values())
                    mean = (
                        sum(
                            (-1) ** sum((int(bits.replace(" ", ""), 2) >> q) & 1 for q in qubits)
                            * count
                            for bits, count in counts.items()
                        )
                        / actual_shots
                    )
                    energy += coefficient * mean
                    variance += coefficient**2 * max(0.0, 1 - mean**2) / actual_shots
                    counts_snapshot.append(counts)
                native = {
                    "job_id": job.job_id(),
                    "success": result.success,
                    "counts": counts_snapshot,
                    "transpilation": transpilation,
                }
            else:
                execution_wall_start = time.perf_counter_ns()
                execution_cpu_start = time.process_time_ns()
            error = math.sqrt(variance)
        return {
            "parameters": [float(x) for x in point],
            "electronic_energy": float(energy),
            "standard_error": error,
            "seed_simulator": seed,
            "started_at": start,
            "finished_at": timestamp(),
            "timing": _timing(
                execution_wall_start,
                execution_cpu_start,
                scope="simulator_execution",
            ),
            "native": native,
        }

    def close(self) -> None:
        """Local evaluators own no external execution context."""
