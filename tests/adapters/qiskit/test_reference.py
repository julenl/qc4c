"""Full-orbital classical references retain energy and spin diagnostics."""

import pytest

from qc4c import full_fci_reference
from qc4c.chemistry.molecule import Molecule


@pytest.mark.integration
def test_h2_full_fci_reference():
    pytest.importorskip("pyscf")
    molecule = Molecule.from_geometry("H 0 0 0; H 0 0 0.735")
    result = full_fci_reference(molecule)
    assert result["status"] == "computed"
    assert result["total_energy"] == pytest.approx(-1.1373060358, abs=1e-8)
    assert result["spin_squared"] == pytest.approx(0.0, abs=1e-10)
