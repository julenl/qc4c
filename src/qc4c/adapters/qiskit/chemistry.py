"""Prepare real RHF/ROHF molecular integrals with PySCF for Qiskit Nature."""

from qc4c.chemistry.molecule import Molecule


def prepare_problem(molecule: Molecule):
    """Run HF explicitly, then apply an optional active-space transformation."""
    from pyscf import ao2mo, gto, scf
    from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
    from qiskit_nature.second_q.problems import ElectronicBasis, ElectronicStructureProblem
    from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

    native_molecule = gto.M(
        atom=[(symbol, (x, y, z)) for symbol, x, y, z in molecule.atoms],
        unit=molecule.unit,
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        basis=molecule.basis,
        verbose=0,
    )
    hf = scf.RHF(native_molecule) if molecule.multiplicity == 1 else scf.ROHF(native_molecule)
    hf.conv_tol, hf.max_cycle = 1e-9, 50
    energy = hf.kernel()
    if not hf.converged:
        raise RuntimeError("PySCF Hartree-Fock did not converge; VQE preparation stopped.")
    coefficients = hf.mo_coeff
    orbitals = coefficients.shape[1]
    one_body = coefficients.T.conj() @ hf.get_hcore() @ coefficients
    # PySCF returns chemists' ordering. Nature's public constructor converts it.
    two_body = ao2mo.kernel(native_molecule, coefficients, compact=False).reshape((orbitals,) * 4)
    hamiltonian = ElectronicEnergy.from_raw_integrals(one_body, two_body)
    hamiltonian.nuclear_repulsion_energy = native_molecule.energy_nuc()
    problem = ElectronicStructureProblem(hamiltonian)
    problem.basis = ElectronicBasis.MO
    problem.num_particles = native_molecule.nelec
    problem.num_spatial_orbitals = orbitals
    problem.reference_energy = energy
    if molecule.active_electrons is not None:
        problem = ActiveSpaceTransformer(
            molecule.active_electrons,
            molecule.active_orbitals,
            active_orbitals=(
                list(molecule.active_orbital_indices)
                if molecule.active_orbital_indices is not None
                else None
            ),
        ).transform(problem)
    return problem
