"""Independent exported programs must reproduce the real solve implementation."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("qiskit_aer")

from pyscf import lib

from qc4c import MolecularExperiment

pytestmark = pytest.mark.integration

# Block all QC4C imports in the child: the export must be independent, even though
# this test interpreter has an editable QC4C installation.
_RUN_INDEPENDENTLY = """
import builtins
import runpy
import sys
original_import = builtins.__import__
def independent_import(name, *args, **kwargs):
    if name == "qc4c" or name.startswith("qc4c."):
        raise ImportError("QC4C is not available to the native export")
    return original_import(name, *args, **kwargs)
builtins.__import__ = independent_import
script, output = sys.argv[1:]
sys.argv = [script, "--output", output]
runpy.run_path(script, run_name="__main__")
"""


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"backend": "aer"},
        {"backend": "aer", "noise": "mild", "noise_type": "amplitude_damping", "maxiter": 4},
        {
            "backend": "aer",
            "shots": 128,
            "noise": "mild",
            "noise_type": "combined",
            "seed": 19,
            "maxiter": 8,
        },
        {"tapering": "auto"},
        {"geometry": "Li 0 0 0; H 0 0 1.6", "active_electrons": 2, "active_orbitals": 2},
    ],
)
def test_native_export_matches_solve(settings, tmp_path):
    experiment = MolecularExperiment(**settings)
    script = experiment.export_script(tmp_path / "experiment.py")
    output = tmp_path / "native.json"
    with lib.with_omp_threads(1):
        reference = experiment.solve()
    child_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    child_env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", _RUN_INDEPENDENTLY, str(script), str(output)],
        cwd=tmp_path,
        env=child_env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    native = json.loads(output.read_text())["runs"][0]
    assert native["status"] == "completed"
    assert native["results"]["total_energy"] == pytest.approx(
        reference["results"]["total_energy"], abs=1e-10
    )
    assert (
        native["resolved"]["hamiltonian"]["paulis"]
        == reference["resolved"]["hamiltonian"]["paulis"]
    )
    np.testing.assert_allclose(
        native["resolved"]["hamiltonian"]["coefficients"],
        reference["resolved"]["hamiltonian"]["coefficients"],
        atol=1e-12,
        rtol=0,
    )
    assert [entry["seed_simulator"] for entry in native["evaluations"]] == [
        entry["seed_simulator"] for entry in reference["evaluations"]
    ]
    assert MolecularExperiment.load(output).results == native["results"]
