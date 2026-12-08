"""Classical reference energies for mapped Qiskit Nature Hamiltonians."""

EXACT_REFERENCE_MAX_QUBITS = 16


def full_fci_reference(molecule, *, max_spatial_orbitals: int = 12) -> dict:
    """Compute a spin-checked full-orbital PySCF FCI reference when tractable."""
    if type(max_spatial_orbitals) is not int or max_spatial_orbitals < 1:
        raise ValueError("max_spatial_orbitals must be a positive integer")
    from pyscf import fci, gto, scf

    native = gto.M(
        atom=[(symbol, (x, y, z)) for symbol, x, y, z in molecule.atoms],
        unit=molecule.unit,
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        basis=molecule.basis,
        verbose=0,
    )
    mean_field = scf.RHF(native) if molecule.multiplicity == 1 else scf.ROHF(native)
    mean_field.conv_tol, mean_field.max_cycle = 1e-9, 50
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError("PySCF Hartree-Fock did not converge before FCI")
    orbitals = int(mean_field.mo_coeff.shape[1])
    if orbitals > max_spatial_orbitals:
        return {
            "status": "skipped",
            "method": "PySCF FCI",
            "reason": "spatial_orbital_limit",
            "spatial_orbitals": orbitals,
            "max_spatial_orbitals": max_spatial_orbitals,
        }
    solver = fci.FCI(mean_field)
    energy, state = solver.kernel()
    spin_squared, multiplicity = solver.spin_square(state, orbitals, native.nelec)
    return {
        "status": "computed",
        "method": "PySCF FCI",
        "total_energy": float(energy),
        "spin_squared": float(spin_squared),
        "multiplicity": float(multiplicity),
        "spatial_orbitals": orbitals,
        "num_particles": list(native.nelec),
        "hartree_fock_energy": float(mean_field.e_tot),
    }


def exact_reference(
    operator, offset: float, *, max_qubits: int = EXACT_REFERENCE_MAX_QUBITS
) -> dict:
    """Return an exact mapped-Hamiltonian reference when the matrix is tractable.

    The result is exact for the supplied basis, active space and particle-sector
    mapping. ``offset`` restores nuclear and other Hamiltonian constants omitted
    from the mapped electronic operator.
    """
    qubits = int(operator.num_qubits)
    if qubits > max_qubits:
        return {
            "status": "skipped",
            "method": "NumPyMinimumEigensolver",
            "reason": "qubit_limit",
            "qubits": qubits,
            "max_qubits": max_qubits,
        }
    import numpy as np
    from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver

    result = NumPyMinimumEigensolver().compute_minimum_eigenvalue(operator)
    electronic = float(np.real(result.eigenvalue))
    return {
        "status": "computed",
        "method": "NumPyMinimumEigensolver",
        "qubits": qubits,
        "max_qubits": max_qubits,
        "electronic_energy": electronic,
        "total_energy": electronic + float(offset),
    }
