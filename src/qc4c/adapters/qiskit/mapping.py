"""Native Qiskit Nature mapper construction; SDK imports remain lazy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qc4c.mapping.mapper import Mapper, validate_particles

if TYPE_CHECKING:
    from qiskit_nature.second_q.mappers import QubitMapper


def build_mapper(specification: Mapper, *, problem: Any = None) -> QubitMapper:
    """Resolve a mapper, validating particle counts against the supplied problem."""
    particles = specification.particles
    if specification.name == "parity":
        problem_particles = getattr(problem, "num_particles", None)
        if particles == "auto":
            if problem_particles is None:
                raise ValueError(
                    "Automatic parity particles require problem.num_particles. "
                    "Supply a transformed problem, explicit (n_alpha, n_beta), "
                    "or particles=None to disable reduction."
                )
            particles = problem_particles
        validate_particles(particles)
        if particles is not None and not isinstance(particles, tuple):
            raise ValueError("The problem must provide (n_alpha, n_beta) particle counts.")
        if problem_particles is not None and particles is not None:
            if particles != problem_particles:
                raise ValueError("Explicit particles disagree with problem.num_particles.")
        orbitals = getattr(problem, "num_spatial_orbitals", None)
        if orbitals is not None and particles is not None and max(particles) > orbitals:
            raise ValueError("Particle counts exceed the number of spatial orbitals.")

    if specification.tapering == "auto" and not callable(
        getattr(problem, "get_tapered_mapper", None)
    ):
        raise ValueError("Automatic tapering requires a problem with get_tapered_mapper().")

    try:
        from qiskit_nature.second_q.mappers import (
            BravyiKitaevMapper,
            JordanWignerMapper,
            ParityMapper,
        )
    except ModuleNotFoundError as error:
        if error.name != "qiskit_nature":
            raise
        raise ImportError(
            "Qiskit Nature is required. Install QC4C with: python -m pip install 'qc4c[qiskit]'"
        ) from error

    factories = {
        "jordan-wigner": JordanWignerMapper,
        "bravyi-kitaev": BravyiKitaevMapper,
    }
    native = (
        ParityMapper(num_particles=particles)
        if specification.name == "parity"
        else factories[specification.name]()
    )
    if specification.tapering == "auto":
        return problem.get_tapered_mapper(native)
    return native
