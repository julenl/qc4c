"""Portable settings for adaptive VQE."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AdaptVQE:
    """Grow a chemistry excitation ansatz according to measured gradients."""

    optimizer: str = "SLSQP"
    maxiter: int = 100
    excitation_pool: str = "UCCSD"
    gradient_threshold: float = 1e-5
    eigenvalue_threshold: float = 1e-5
    max_adapt_iterations: int | None = None

    def __post_init__(self) -> None:
        optimizer = self.optimizer.upper()
        if optimizer not in ("SLSQP", "COBYLA", "SPSA"):
            raise ValueError("ADAPT-VQE supports SLSQP, COBYLA and SPSA.")
        object.__setattr__(self, "optimizer", optimizer)
        pool = self.excitation_pool.upper()
        if pool not in ("UCCD", "UCCSD"):
            raise ValueError("excitation_pool must be UCCD or UCCSD.")
        object.__setattr__(self, "excitation_pool", pool)
        if type(self.maxiter) is not int or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer.")
        if self.max_adapt_iterations is not None and (
            type(self.max_adapt_iterations) is not int or self.max_adapt_iterations < 1
        ):
            raise ValueError("max_adapt_iterations must be a positive integer or None.")
        for name in ("gradient_threshold", "eigenvalue_threshold"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
