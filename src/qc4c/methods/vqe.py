"""Portable settings for estimator-based molecular VQE."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class VQE:
    """VQE settings with Hartree-Fock initialization."""

    optimizer: str = "auto"
    maxiter: int = 100
    tolerance: float | None = 1e-6
    initial_point: tuple[float, ...] | None = None
    ansatz: str = "UCCD"
    final_evaluation: bool = True

    def __post_init__(self) -> None:
        name = self.optimizer.upper()
        if name not in ("AUTO", "SLSQP", "COBYLA", "SPSA"):
            raise ValueError("Supported optimizers: auto, SLSQP, COBYLA and SPSA.")
        object.__setattr__(self, "optimizer", name)
        if type(self.maxiter) is not int or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer.")
        if self.tolerance is not None and (not isfinite(self.tolerance) or self.tolerance <= 0):
            raise ValueError("tolerance must be finite and positive.")
        if self.initial_point is not None:
            values = tuple(float(x) for x in self.initial_point)
            if not all(isfinite(x) for x in values):
                raise ValueError("Initial parameters must be finite.")
            object.__setattr__(self, "initial_point", values)
        ansatz = self.ansatz.upper()
        if ansatz not in ("UCCD", "UCCSD"):
            raise ValueError("Supported ansatze: UCCD and UCCSD.")
        object.__setattr__(self, "ansatz", ansatz)
        if type(self.final_evaluation) is not bool:
            raise ValueError("final_evaluation must be a boolean.")
