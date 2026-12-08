"""The public API must remain usable without optional SDK imports."""

import subprocess
import sys


def test_public_api_does_not_import_frameworks():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from qc4c import MolecularProcess; "
            "mp = MolecularProcess(); mp.mapper('Parity'); "
            "assert mp.mapper().name == 'parity'; "
            "assert not any(name.split('.')[0] in "
            "{'qiskit', 'qiskit_nature', 'pennylane', 'qrisp'} for name in sys.modules)",
        ],
        check=True,
    )
