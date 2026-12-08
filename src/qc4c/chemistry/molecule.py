"""Portable molecular input, with coordinates stored rather than file references."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Molecule:
    """An explicit molecular geometry and electronic model.

    Coordinates use ``unit``; multiplicity is 2S+1, unlike PySCF's 2S spin input.
    Active orbitals count spatial orbitals.
    """

    atoms: tuple[tuple[str, float, float, float], ...]
    charge: int = 0
    multiplicity: int = 1
    basis: str = "sto-3g"
    unit: str = "angstrom"
    active_electrons: int | None = None
    active_orbitals: int | None = None
    active_orbital_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("Provide at least one atom.")
        for atom in self.atoms:
            if len(atom) != 4 or not isinstance(atom[0], str) or not atom[0]:
                raise ValueError("Each atom must contain a symbol and three coordinates.")
            if not all(isfinite(float(x)) for x in atom[1:]):
                raise ValueError("Coordinates must be finite.")
        if type(self.charge) is not int:
            raise ValueError("charge must be an integer.")
        if type(self.multiplicity) is not int or self.multiplicity < 1:
            raise ValueError("multiplicity must be a positive integer.")
        if self.unit not in ("angstrom", "bohr"):
            raise ValueError("unit must be 'angstrom' or 'bohr'.")
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError("Specify a basis name.")
        if (self.active_electrons is None) != (self.active_orbitals is None):
            raise ValueError("Specify both active_electrons and active_orbitals.")
        if self.active_electrons is not None:
            if any(
                type(n) is not int or n <= 0 for n in (self.active_electrons, self.active_orbitals)
            ):
                raise ValueError("Active-space sizes must be positive integers.")
            if self.active_electrons > 2 * self.active_orbitals:
                raise ValueError("Active electrons exceed active-space capacity.")
        if self.active_orbital_indices is not None:
            if self.active_orbitals is None:
                raise ValueError("Active orbital indices require an active-space size.")
            indices = tuple(self.active_orbital_indices)
            if (
                len(indices) != self.active_orbitals
                or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices)
            ):
                raise ValueError(
                    "active_orbital_indices must contain one unique nonnegative index "
                    "per active orbital."
                )
            object.__setattr__(self, "active_orbital_indices", indices)

    @classmethod
    def from_geometry(cls, geometry: str | Path, **settings) -> "Molecule":
        """Read an XYZ file or an inline 'H 0 0 0; H 0 0 0.735' geometry.

        XYZ input is interpreted in angstrom; inline coordinates use the given unit.
        File contents are embedded in the resulting object for portable archives.
        """
        is_file = isinstance(geometry, Path) or str(geometry).lower().endswith(".xyz")
        if is_file:
            if settings.get("unit", "angstrom") != "angstrom":
                raise ValueError("XYZ coordinates must be in angstrom.")
            lines = Path(geometry).read_text(encoding="utf-8").splitlines()
            try:
                count = int(lines[0])
            except (IndexError, ValueError) as error:
                raise ValueError("XYZ must start with an atom count and a comment line.") from error
            rows = [line for line in lines[2:] if line.strip()]
            if count < 1 or len(rows) != count:
                raise ValueError("XYZ atom count does not match its coordinate rows.")
        else:
            rows = [line for line in str(geometry).replace(";", "\n").splitlines() if line.strip()]
        atoms = []
        for row in rows:
            fields = row.split()
            if len(fields) != 4:
                raise ValueError("Each coordinate row must contain a symbol and x y z.")
            atoms.append((fields[0], *(float(x) for x in fields[1:])))
        return cls(tuple(atoms), **settings)
