"""Export source without executing or depending on installed quantum SDKs."""

import ast
import subprocess
import sys

import pytest

from qc4c import MolecularExperiment


def test_export_embeds_geometry_and_current_configuration(tmp_path):
    geometry = tmp_path / "molecule.xyz"
    geometry.write_text("2\nH2\nH 0 0 0\nH 0 0 0.8\n")
    experiment = MolecularExperiment(geometry, backend="aer", shots=512, seed=19)
    path = experiment.export_script(tmp_path / "native.py")
    geometry.unlink()
    script = path.read_text()
    tree = ast.parse(script)
    assert "0.8" in script and "512" in script
    assert not experiment.runs  # Export performs no calculation.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("qc4c")
        elif isinstance(node, ast.Import):
            assert not any(name.name.startswith("qc4c") for name in node.names)
    with pytest.raises(FileExistsError):
        experiment.export_script(path)
    experiment.export_script(path, overwrite=True)


def test_export_does_not_import_quantum_sdks(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from qc4c import MolecularExperiment; "
            "MolecularExperiment().export_script(sys.argv[1]); "
            "assert not {'qiskit', 'qiskit_nature', 'pyscf', 'numpy'} & sys.modules.keys()",
            str(tmp_path / "native.py"),
        ],
        check=True,
    )
