"""Check native mapper interoperability on a fixed electronic Hamiltonian."""

import numpy as np
import pytest

pytest.importorskip("qiskit_nature")

from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper,
    JordanWignerMapper,
    ParityMapper,
    QubitMapper,
    TaperedQubitMapper,
)
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.problems import ElectronicStructureProblem

import qc4c
from qc4c import MolecularProcess

pytestmark = pytest.mark.integration


@pytest.fixture
def problem():
    hamiltonian = ElectronicEnergy.from_raw_integrals(np.diag([-1.0, 0.5]), np.zeros((2, 2, 2, 2)))
    result = ElectronicStructureProblem(hamiltonian)
    result.num_particles = (1, 1)
    result.num_spatial_orbitals = 2
    return result


@pytest.mark.parametrize(
    ("name", "native_type"), [("JW", JordanWignerMapper), ("BK", BravyiKitaevMapper)]
)
def test_native_operators_match_reference(name, native_type):
    native = qc4c.mapper(name, framework="qiskit")
    operator = FermionicOp({"+_0 -_1": 0.5, "+_1 -_0": 0.5}, num_spin_orbitals=4)
    assert isinstance(native, native_type)
    np.testing.assert_allclose(
        native.map(operator).to_matrix(), native_type().map(operator).to_matrix()
    )


def test_auto_particles_and_regular_workflow(problem):
    mp = MolecularProcess(problem)
    mp.mapper("Parity")
    native = mp.native_mapper()
    assert isinstance(native, ParityMapper)
    assert native.num_particles == (1, 1)
    operator = problem.hamiltonian.second_q_op()
    assert native.map(operator).num_qubits == 2
    np.testing.assert_allclose(
        native.map(operator).to_matrix(), ParityMapper((1, 1)).map(operator).to_matrix()
    )
    # A real solver accepts the returned mapper without an adapter wrapper.
    from qiskit_algorithms import NumPyMinimumEigensolver

    solver = GroundStateEigensolver(native, NumPyMinimumEigensolver())
    assert solver.solve(problem).total_energies[0] == pytest.approx(-2.0)


def test_explicit_and_disabled_reduction():
    native = qc4c.mapper("Parity", particles=(1, 1), framework="qiskit")
    assert native.num_particles == (1, 1)
    assert qc4c.mapper("Parity", particles=None).to_qiskit().num_particles is None


def test_tapering_matches_native_problem_helper(problem):
    actual = qc4c.mapper("Parity", tapering="auto", framework="qiskit", problem=problem)
    expected = problem.get_tapered_mapper(ParityMapper(problem.num_particles))
    assert isinstance(actual, TaperedQubitMapper)
    assert isinstance(actual, QubitMapper)
    operator = problem.hamiltonian.second_q_op()
    np.testing.assert_allclose(actual.map(operator).to_matrix(), expected.map(operator).to_matrix())
