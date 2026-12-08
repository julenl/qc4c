"""Simulator and seed settings independent of quantum SDKs."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

NOISE_STRENGTHS = {
    "none": 0.0,
    "custom": 0.0,
    "mild": 0.001,
    "moderate": 0.01,
    "strong": 0.05,
}
NOISE_TYPES = ("depolarizing", "amplitude_damping", "phase_damping", "readout", "combined")
SIMULATOR_METHODS = ("automatic", "statevector", "density_matrix")
TRANSPILATION_MODES = ("basis", "backend")
TRANSPILATION_POLICIES = ("once", "per_evaluation")
EXECUTION_MODES = ("job", "session")


@dataclass(frozen=True)
class Backend:
    """Local execution settings.

    ``evaluation="estimator"`` uses a Qiskit Estimator V2. In that mode ``shots``
    is the benchmark's nominal shot count and resolves to precision ``1/sqrt(shots)``;
    it is not a physical shot allocation. ``evaluation="pauli"`` performs explicit,
    ungrouped Pauli measurements with ``shots`` per nonidentity term. None requests
    exact expectations; noisy exact simulation uses a density matrix. Seed policy
    is fixed, sequence (new reproducible seed per evaluation), or random (fresh
    entropy per evaluation, recorded for replay). All simulation runs on CPU.
    """

    name: str = "statevector"
    shots: int | None = None
    noise: str = "none"
    noise_type: str = "depolarizing"
    noise_strength: float | None = None
    two_qubit_noise_strength: float | None = None
    one_qubit_noise_gates: tuple[str, ...] = ("x", "sx", "id")
    two_qubit_noise_gates: tuple[str, ...] = ("cx",)
    seed: int | None = 0
    seed_policy: str = "sequence"
    seed_transpiler: int = 0
    seed_optimizer: int | None = None
    evaluation: str = "estimator"
    optimization_level: int = 0
    simulator_method: str | None = None
    transpilation: str = "basis"
    transpilation_policy: str = "once"
    seed_transpiler_policy: str = "fixed"
    refresh_target_each_evaluation: bool = False
    runtime_backend: str | None = None
    runtime_account: str | None = None
    runtime_instance: str | None = None
    execution_mode: str = "job"
    session_max_time: int | str | None = None
    resilience_level: int = 0

    def __post_init__(self) -> None:
        if self.name not in ("statevector", "aer", "hardware"):
            raise ValueError("Backend name must be 'statevector', 'aer' or 'hardware'.")
        if self.shots is not None and (type(self.shots) is not int or self.shots <= 0):
            raise ValueError("shots must be a positive integer or None.")
        if self.noise not in NOISE_STRENGTHS or self.noise_type not in NOISE_TYPES:
            raise ValueError("Unknown noise level or noise type.")
        if self.noise_strength is not None:
            if (
                isinstance(self.noise_strength, bool)
                or not isinstance(self.noise_strength, Real)
                or not isfinite(self.noise_strength)
                or not 0 <= self.noise_strength <= 1
            ):
                raise ValueError("noise_strength must be a finite number between zero and one.")
        if self.two_qubit_noise_strength is not None:
            if (
                isinstance(self.two_qubit_noise_strength, bool)
                or not isinstance(self.two_qubit_noise_strength, Real)
                or not isfinite(self.two_qubit_noise_strength)
                or not 0 <= self.two_qubit_noise_strength <= 1
            ):
                raise ValueError(
                    "two_qubit_noise_strength must be a finite number between zero and one."
                )
            if self.noise_type not in ("depolarizing", "combined"):
                raise ValueError(
                    "An independent two-qubit strength currently requires depolarizing noise."
                )
        for field_name in ("one_qubit_noise_gates", "two_qubit_noise_gates"):
            gates = tuple(getattr(self, field_name))
            if not gates or any(not isinstance(gate, str) or not gate for gate in gates):
                raise ValueError(f"{field_name} must contain nonempty gate names.")
            object.__setattr__(self, field_name, gates)
        if self.name == "statevector" and (self.shots is not None or self.has_noise):
            raise ValueError("statevector is exact and noiseless; use aer for shots or noise.")
        if self.name == "hardware":
            if not self.runtime_backend:
                raise ValueError("hardware requires runtime_backend, for example 'ibm_fez'.")
            if self.shots is None:
                raise ValueError("hardware requires nominal shots to define Estimator precision.")
            if self.has_noise:
                raise ValueError("Synthetic noise settings cannot be applied to hardware.")
            if self.evaluation != "estimator":
                raise ValueError("Initial hardware support requires evaluation='estimator'.")
            if self.simulator_method is not None:
                raise ValueError("simulator_method does not apply to hardware.")
        if self.shots is None and self.strength and self.noise_type in ("readout", "combined"):
            raise ValueError("Readout noise requires finite shots.")
        if self.seed_policy not in ("fixed", "sequence", "random"):
            raise ValueError("seed_policy must be fixed, sequence or random.")
        if self.evaluation not in ("estimator", "pauli"):
            raise ValueError("evaluation must be 'estimator' or 'pauli'.")
        if type(self.optimization_level) is not int or not 0 <= self.optimization_level <= 3:
            raise ValueError("optimization_level must be an integer from zero to three.")
        for seed in (self.seed, self.seed_transpiler, self.seed_optimizer):
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
                raise ValueError("Seeds must be integers in [0, 2**32), or seed=None.")
        if self.seed_transpiler is None:
            raise ValueError("seed_transpiler must be an integer.")
        if self.simulator_method is not None and self.simulator_method not in SIMULATOR_METHODS:
            raise ValueError(f"simulator_method must be one of {SIMULATOR_METHODS} or None.")
        if self.transpilation not in TRANSPILATION_MODES:
            raise ValueError(f"transpilation must be one of {TRANSPILATION_MODES}.")
        if self.name == "hardware" and self.transpilation != "backend":
            raise ValueError("Hardware requires backend-target transpilation.")
        if self.transpilation_policy not in TRANSPILATION_POLICIES:
            raise ValueError(f"transpilation_policy must be one of {TRANSPILATION_POLICIES}.")
        if self.seed_transpiler_policy not in ("fixed", "sequence", "random"):
            raise ValueError("seed_transpiler_policy must be fixed, sequence or random.")
        if type(self.refresh_target_each_evaluation) is not bool:
            raise ValueError("refresh_target_each_evaluation must be a boolean.")
        if self.refresh_target_each_evaluation and (
            self.name != "hardware" or self.transpilation_policy != "per_evaluation"
        ):
            raise ValueError(
                "refresh_target_each_evaluation requires hardware per-evaluation transpilation."
            )
        if self.execution_mode not in EXECUTION_MODES:
            raise ValueError(f"execution_mode must be one of {EXECUTION_MODES}.")
        if self.name != "hardware" and self.execution_mode != "job":
            raise ValueError("Session execution is only available for hardware.")
        if self.session_max_time is not None and self.execution_mode != "session":
            raise ValueError("session_max_time requires execution_mode='session'.")
        if type(self.resilience_level) is not int or not 0 <= self.resilience_level <= 2:
            raise ValueError("resilience_level must be an integer from zero to two.")

    @property
    def strength(self) -> float:
        """Resolved synthetic one-qubit error probability."""
        return NOISE_STRENGTHS[self.noise] if self.noise_strength is None else self.noise_strength

    @property
    def two_qubit_strength(self) -> float:
        """Resolved two-qubit error probability for synthetic depolarizing noise."""
        if self.two_qubit_noise_strength is not None:
            return self.two_qubit_noise_strength
        return min(10 * self.strength, 1.0)

    @property
    def has_noise(self) -> bool:
        """Whether any configured synthetic error has nonzero probability."""
        return self.strength > 0 or self.two_qubit_strength > 0

    @property
    def resolved_optimizer_seed(self) -> int | None:
        """Use an explicit optimizer seed or fall back to the simulator root seed."""
        return self.seed if self.seed_optimizer is None else self.seed_optimizer

    @property
    def resolved_simulator_method(self) -> str:
        """Select the explicit Aer method or the established QC4C default."""
        if self.simulator_method is not None:
            return self.simulator_method
        return "density_matrix" if self.has_noise else "statevector"
