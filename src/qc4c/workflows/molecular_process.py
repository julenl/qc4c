"""User-facing coordination of molecular calculation components."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qc4c.mapping.mapper import Mapper, Particles, Tapering

if TYPE_CHECKING:
    from qiskit_nature.second_q.mappers import QubitMapper


class MolecularProcess:
    """Store reusable component choices for a molecular problem.

    Args:
        problem: Optional, already prepared problem, after active-space transforms.
        framework: Target framework. Currently only Qiskit is implemented.

    Construction and mapper selection do not run chemistry or import an SDK.
    """

    def __init__(self, problem: Any = None, *, framework: str = "qiskit") -> None:
        if not isinstance(framework, str) or framework.lower() != "qiskit":
            raise ValueError("Currently supported framework: qiskit.")
        self.problem = problem
        self.framework = framework.lower()
        self._mapper: Mapper | None = None

    def mapper(
        self,
        name: str | Mapper | None = None,
        *,
        particles: Particles = "auto",
        tapering: Tapering = None,
    ) -> Mapper:
        """Select a mapper, or return the selection when called without arguments.

        Passing a name replaces the complete selection. Before selection, a
        no-argument call raises ValueError. Passing a Mapper reuses it unchanged.
        """
        if name is None or isinstance(name, Mapper):
            if particles != "auto" or tapering is not None:
                raise ValueError("Provide a mapper name when setting particles or tapering.")
        if isinstance(name, Mapper):
            self._mapper = name
        elif name is not None:
            selection = Mapper(name, particles=particles, tapering=tapering)
            self._mapper = selection
        if self._mapper is None:
            raise ValueError("No mapper selected. Call mp.mapper('Parity') first.")
        return self._mapper

    def native_mapper(self) -> QubitMapper:
        """Build the selected native mapper for use in a regular Qiskit workflow."""
        return self.mapper().to_qiskit(problem=self.problem)
