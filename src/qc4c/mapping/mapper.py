"""Portable mapper settings and explicit native-object construction."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

if TYPE_CHECKING:
    from qiskit_nature.second_q.mappers import QubitMapper

Particles: TypeAlias = tuple[int, int] | Literal["auto"] | None
Tapering: TypeAlias = Literal["auto"] | None

_ALIASES = {
    "parity": "parity",
    "jw": "jordan-wigner",
    "jordanwigner": "jordan-wigner",
    "bk": "bravyi-kitaev",
    "bravyikitaev": "bravyi-kitaev",
}

_BENCHMARK_PRESETS = {
    "JW": ("jordan-wigner", "auto", None),
    "P": ("parity", None, None),
    "PF": ("parity", "auto", None),
    "PT": ("parity", "auto", "auto"),
}


def validate_particles(value: Particles) -> None:
    """Require explicit alpha/beta counts, automatic selection or no reduction."""
    if value is None or isinstance(value, str) and value == "auto":
        return
    if not (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 0 for n in value)
    ):
        raise ValueError("particles must be 'auto', None, or (n_alpha, n_beta); 0 is not 'auto'.")


@dataclass(frozen=True)
class Mapper:
    """A reusable mapping request, without importing a quantum framework.

    Args:
        name: Mapping name or alias, such as Parity, JW or BK.
        particles: Alpha/beta counts for parity reduction; 'auto' reads the problem.
            None disables particle-based reduction. For other mappings, 'auto'
            makes no particle-based reduction request.
        tapering: 'auto' requests problem-assisted symmetry tapering; None disables it.
    """

    name: str
    particles: Particles = "auto"
    tapering: Tapering = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("Mapper name must be a string.")
        key = self.name.lower().replace("-", "").replace("_", "").replace(" ", "")
        try:
            canonical = _ALIASES[key]
        except KeyError:
            raise ValueError(
                f"Unknown mapper {self.name!r}. Choose Parity, Jordan-Wigner (JW), "
                "or Bravyi-Kitaev (BK)."
            ) from None
        object.__setattr__(self, "name", canonical)
        validate_particles(self.particles)
        if self.tapering is not None and self.tapering != "auto":
            raise ValueError("tapering must be 'auto' or None.")
        if canonical != "parity" and isinstance(self.particles, tuple):
            raise ValueError("Explicit particles currently apply only to parity reduction.")

    def to_qiskit(self, *, problem: Any = None) -> QubitMapper:
        """Construct a native mapper using an optional transformed Nature problem.

        This may compute symmetries when tapering is requested. A problem is
        required for automatic parity particles and for symmetry tapering.
        """
        from qc4c.adapters.qiskit.mapping import build_mapper

        return build_mapper(self, problem=problem)

    @classmethod
    def benchmark(cls, key: str) -> Mapper:
        """Create one of the mapping variants used by the MyBM benchmarks."""
        try:
            name, particles, tapering = _BENCHMARK_PRESETS[key.upper()]
        except (AttributeError, KeyError):
            raise ValueError("Benchmark mapper must be JW, P, PF or PT.") from None
        return cls(name, particles=particles, tapering=tapering)


def mapper(
    name: str,
    *,
    particles: Particles = "auto",
    tapering: Tapering = None,
    problem: Any = None,
    framework: str | None = None,
) -> Mapper | QubitMapper:
    """Create portable settings or a native mapper with framework='qiskit'."""
    specification = Mapper(name, particles=particles, tapering=tapering)
    if framework is None:
        if problem is not None:
            raise ValueError("Set framework='qiskit' to resolve a supplied problem.")
        return specification
    if not isinstance(framework, str) or framework.lower() != "qiskit":
        raise ValueError(f"Unsupported framework {framework!r}; currently supported: qiskit.")
    return specification.to_qiskit(problem=problem)
