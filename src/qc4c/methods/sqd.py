"""Portable settings for sample-based quantum diagonalization."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SQD:
    """Refine sampled configurations and diagonalize the resulting subspaces."""

    sample_source: str = "uniform"
    num_samples: int = 1000
    samples_per_batch: int = 100
    num_batches: int = 1
    max_iterations: int = 20
    energy_tolerance: float = 1e-8
    occupancies_tolerance: float = 1e-5
    max_dimension: int | None = None
    seed: int | None = 0
    spin_squared: float | None = 0.0

    def __post_init__(self) -> None:
        source = self.sample_source.lower().replace("-", "_")
        if source not in ("uniform", "hartree_fock"):
            raise ValueError("sample_source must be 'uniform' or 'hartree_fock'.")
        object.__setattr__(self, "sample_source", source)
        for name in ("num_samples", "samples_per_batch", "num_batches", "max_iterations"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.max_dimension is not None and (
            type(self.max_dimension) is not int or self.max_dimension < 1
        ):
            raise ValueError("max_dimension must be a positive integer or None.")
        for name in ("energy_tolerance", "occupancies_tolerance"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError("seed must be an integer in [0, 2**32), or None.")
        if self.spin_squared is not None and not isfinite(self.spin_squared):
            raise ValueError("spin_squared must be finite or None.")
