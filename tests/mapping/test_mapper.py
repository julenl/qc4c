"""Public mapper interface and validation, independent of quantum SDKs."""

import builtins
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

import qc4c
from qc4c import Mapper, MolecularProcess


@pytest.mark.parametrize(
    ("alias", "name"),
    [
        ("Parity", "parity"),
        ("JW", "jordan-wigner"),
        ("Jordan_Wigner", "jordan-wigner"),
        ("Jordan Wigner", "jordan-wigner"),
        ("BK", "bravyi-kitaev"),
    ],
)
def test_aliases(alias, name):
    assert qc4c.mapper(alias).name == name


@pytest.mark.parametrize("particles", [0, True, -1, (1,), (1, -1), (True, 1), [1, 1], "guess"])
def test_invalid_particles(particles):
    with pytest.raises(ValueError, match="particles"):
        qc4c.mapper("Parity", particles=particles)


def test_explicit_zero_is_a_real_sector():
    assert qc4c.mapper("Parity", particles=(0, 0)).particles == (0, 0)


def test_immutable_selection():
    selection = qc4c.mapper("JW")
    with pytest.raises(FrozenInstanceError):
        selection.name = "parity"


def test_invalid_options():
    with pytest.raises(ValueError, match="Unknown mapper"):
        qc4c.mapper("unknown")
    with pytest.raises(ValueError, match="tapering"):
        qc4c.mapper("Parity", tapering=True)
    with pytest.raises(ValueError, match="only to parity"):
        qc4c.mapper("JW", particles=(1, 1))
    with pytest.raises(ValueError, match="Unsupported framework"):
        qc4c.mapper("JW", framework="unknown")
    with pytest.raises(ValueError, match="resolve a supplied problem"):
        qc4c.mapper("Parity", problem=object())


def test_process_set_get_and_reuse():
    mp = MolecularProcess()
    with pytest.raises(ValueError, match="No mapper selected"):
        mp.mapper()
    selection = mp.mapper("Parity")
    assert mp.mapper() is selection
    assert MolecularProcess().mapper(selection) is selection
    mp.mapper("JW")
    assert mp.mapper().name == "jordan-wigner"
    assert selection.name == "parity"


def test_failed_selection_preserves_previous_choice():
    mp = MolecularProcess()
    original = mp.mapper("Parity")
    with pytest.raises(ValueError):
        mp.mapper("unknown")
    assert mp.mapper() is original
    with pytest.raises(ValueError, match="Provide a mapper name"):
        mp.mapper(particles=None)
    with pytest.raises(ValueError, match="supported framework"):
        MolecularProcess(framework="unknown")


def test_missing_problem_does_not_silently_disable_reduction():
    with pytest.raises(ValueError, match="Automatic parity particles"):
        qc4c.mapper("Parity").to_qiskit()
    with pytest.raises(ValueError, match="Automatic tapering"):
        qc4c.mapper("JW", tapering="auto").to_qiskit()


def test_bad_problem_counts():
    with pytest.raises(ValueError, match="particles"):
        qc4c.mapper("Parity").to_qiskit(problem=SimpleNamespace(num_particles=-1))
    with pytest.raises(ValueError, match="disagree"):
        qc4c.mapper("Parity", particles=(2, 1)).to_qiskit(
            problem=SimpleNamespace(num_particles=(1, 1))
        )
    with pytest.raises(ValueError, match="exceed"):
        qc4c.mapper("Parity").to_qiskit(
            problem=SimpleNamespace(num_particles=(3, 1), num_spatial_orbitals=2)
        )


def test_missing_sdk_has_installation_hint(monkeypatch):
    original_import = builtins.__import__

    def without_nature(name, *args, **kwargs):
        if name.startswith("qiskit_nature"):
            raise ModuleNotFoundError("Not installed", name="qiskit_nature")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_nature)
    mp = MolecularProcess()
    assert isinstance(mp.mapper("JW"), Mapper)
    with pytest.raises(ImportError, match=r"qc4c\[qiskit\]"):
        mp.native_mapper()
