"""IBM Runtime Estimator execution with explicit job or session semantics."""

import math
import secrets
import time
import weakref

import numpy as np

from qc4c.execution.backend import Backend
from qc4c.io.archive import plain_data
from qc4c.results.record import _timing, timestamp


def _runtime_classes():
    """Import the optional Runtime client only when hardware execution is requested."""
    from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, Session

    return QiskitRuntimeService, Session, EstimatorV2


class RuntimeEvaluator:
    """Evaluate parameter points on IBM hardware and retain native job provenance."""

    def __init__(self, settings: Backend, circuit, observable):
        if settings.name != "hardware":
            raise ValueError("RuntimeEvaluator requires a hardware backend configuration.")
        service_class, session_class, estimator_class = _runtime_classes()
        self.settings = settings
        self.service = (
            service_class(name=settings.runtime_account)
            if settings.runtime_account
            else service_class()
        )
        self.backend = self.service.backend(
            settings.runtime_backend,
            instance=settings.runtime_instance,
        )
        self.session = None
        self._session_finalizer = None
        mode = self.backend
        if settings.execution_mode == "session":
            self.session = session_class(
                backend=self.backend,
                max_time=settings.session_max_time,
            )
            self._session_finalizer = weakref.finalize(self, self.session.close)
            mode = self.session
        self.estimator = estimator_class(
            mode=mode,
            options={"resilience_level": settings.resilience_level},
        )
        self.source_circuit = circuit
        self.source_observable = observable
        self.transpiler_rng = np.random.default_rng(settings.seed_transpiler)
        self.compile_count = 0
        self.noise_snapshot = None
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
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        seed = self._transpiler_seed()
        target_backend = self.backend
        if self.settings.refresh_target_each_evaluation:
            target_backend = self.service.backend(
                self.settings.runtime_backend,
                instance=self.settings.runtime_instance,
            )
        manager = generate_preset_pass_manager(
            target=target_backend.target,
            optimization_level=self.settings.optimization_level,
            seed_transpiler=seed,
        )
        circuit = manager.run(self.source_circuit)
        layout = circuit.layout
        observable = (
            self.source_observable.apply_layout(layout=layout) if layout else self.source_observable
        )
        self.compile_count += 1
        metadata = {
            "index": self.compile_count - 1,
            "seed_transpiler": seed,
            "depth": circuit.depth(),
            "operations": dict(circuit.count_ops()),
            "layout": str(layout) if layout else None,
            "target_refreshed": self.settings.refresh_target_each_evaluation,
        }
        return circuit, observable, metadata

    def evaluate(self, point) -> dict:
        """Submit one Runtime Estimator job, exactly as MyBM's objective loop does."""
        if self.settings.transpilation_policy == "per_evaluation":
            circuit, observable, transpilation = self._compile()
            self.circuit, self.observable, self.transpilation = circuit, observable, transpilation
        else:
            circuit, observable, transpilation = (
                self.circuit,
                self.observable,
                self.transpilation,
            )
        precision = 0.0 if self.settings.shots is None else 1.0 / math.sqrt(self.settings.shots)
        if precision <= 0:
            raise ValueError("IBM Runtime Estimator requires shots to define positive precision.")
        start = timestamp()
        execution_wall_start = time.perf_counter_ns()
        execution_cpu_start = time.process_time_ns()
        job = self.estimator.run([(circuit, [observable], [point])], precision=precision)
        result = job.result()
        pub = result[0]
        metrics = None
        try:
            metrics = plain_data(job.metrics())
        except Exception as error:
            metrics = {"unavailable": f"{type(error).__name__}: {error}"}
        session_id = getattr(job, "session_id", None)
        if callable(session_id):
            session_id = session_id()
        return {
            "parameters": [float(value) for value in point],
            "electronic_energy": float(pub.data.evs[0]),
            "standard_error": float(pub.data.stds[0]),
            "seed_simulator": None,
            "started_at": start,
            "finished_at": timestamp(),
            "timing": _timing(
                execution_wall_start,
                execution_cpu_start,
                scope="runtime_submission_and_result",
            ),
            "native": {
                "job_id": job.job_id(),
                "session_id": session_id,
                "primitive": type(self.estimator).__name__,
                "precision": precision,
                "metadata": plain_data(pub.metadata),
                "metrics": metrics,
                "execution_mode": self.settings.execution_mode,
                "transpilation": transpilation,
            },
        }

    def close(self) -> None:
        """Close a session owned by this evaluator; job mode owns no session."""
        if self.session is not None:
            if self._session_finalizer is not None and self._session_finalizer.alive:
                self._session_finalizer()
