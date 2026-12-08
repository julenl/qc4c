"""Portable experiment configuration and disk records without quantum SDKs."""

import json
import subprocess
import sys

import pytest

from qc4c import (
    SQD,
    AdaptVQE,
    BenchmarkCampaign,
    BenchmarkSafetyError,
    MolecularExperiment,
    estimate_runtime,
)
from qc4c.chemistry.molecule import Molecule
from qc4c.execution.backend import Backend


def test_defaults_and_json_configuration():
    experiment = MolecularExperiment()
    assert experiment.molecule().basis == "sto-3g"
    assert experiment.molecule().atoms[1] == ("H", 0, 0, 0.735)
    assert experiment.mapper().tapering == "auto"
    assert experiment.vqe().ansatz == "UCCD"
    assert experiment.backend().evaluation == "estimator"
    assert experiment.results is None
    restored = MolecularExperiment.from_json(json.dumps(experiment.configuration()))
    assert restored.configuration() == experiment.configuration()
    partial = MolecularExperiment.from_json('{"backend":{"name":"aer","shots":128}}')
    assert partial.backend().shots == 128
    assert partial.molecule() == experiment.molecule()
    assert MolecularExperiment.from_json('{"charge":1,"multiplicity":2}').molecule().charge == 1


def test_xyz_portable_after_original_file_removed(tmp_path):
    source = tmp_path / "h2.xyz"
    source.write_text("2\nH2 molecule\nH 0 0 0\nH 0 0 0.735\n")
    experiment = MolecularExperiment(source)
    path = experiment.save(tmp_path / "experiment.json")
    source.unlink()
    assert path.read_bytes().isascii()
    assert MolecularExperiment.load(path).molecule() == experiment.molecule()
    with pytest.raises(FileExistsError):
        experiment.save(path)
    experiment.save(path, overwrite=True)
    with pytest.raises(ValueError, match="schema"):
        path.write_text('{"schema_version":99}')
        MolecularExperiment.load(path)


def test_offline_load_imports_no_sdk(tmp_path):
    path = MolecularExperiment().save(tmp_path / "experiment.json")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from qc4c import MolecularExperiment; "
            "experiment=MolecularExperiment.load(sys.argv[1]); "
            "assert experiment.results is None; "
            "assert 'pyscf' not in sys.modules and 'qiskit' not in sys.modules",
            str(path),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"multiplicity": 0},
        {"charge": 0.5},
        {"unit": "nm"},
        {"active_electrons": 2},
        {"active_electrons": 3, "active_orbitals": 1},
        {"geometry": "H nan 0 0"},
        {"geometry": "H 0 0"},
    ],
)
def test_invalid_molecule(settings):
    with pytest.raises(ValueError):
        MolecularExperiment(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        {"name": "hardware"},
        {"shots": 100},
        {"noise": "moderate"},
        {"name": "aer", "shots": 0},
        {"name": "aer", "noise_strength": float("nan")},
        {"name": "aer", "two_qubit_noise_strength": 1.1},
        {"name": "aer", "transpilation": "guess"},
        {"name": "aer", "noise": "strong", "noise_type": "readout"},
        {"seed": -1},
        {"seed_policy": "guess"},
    ],
)
def test_invalid_backend(settings):
    with pytest.raises(ValueError):
        Backend(**settings)


def test_component_setters_and_failure_record(monkeypatch):
    experiment = MolecularExperiment()
    experiment.backend("aer", noise="mild")
    assert experiment.backend().strength == 0.001
    experiment.vqe(optimizer="COBYLA", maxiter=10)
    assert experiment.vqe().maxiter == 10
    experiment.molecule(Molecule.from_geometry("He 0 0 0"))
    assert experiment.molecule().atoms[0][0] == "He"
    # The module import may need optional dependencies; failure retention is tested
    # independently of whether they are present.
    import builtins

    original = builtins.__import__

    def fail_adapter(name, *args, **kwargs):
        if name == "qc4c.adapters.qiskit.vqe":
            raise ImportError("test adapter unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_adapter)
    with pytest.raises(ImportError):
        experiment.solve()
    assert experiment.runs[0]["status"] == "failed"
    assert experiment.runs[0]["finished_at"] is not None
    assert experiment.results is None


def test_object_and_inline_settings_cannot_silently_conflict():
    with pytest.raises(ValueError, match="either a Backend"):
        MolecularExperiment(backend=Backend(), shots=100)
    with pytest.raises(ValueError, match="either a Molecule"):
        MolecularExperiment(molecule=Molecule.from_geometry("He 0 0 0"), charge=1)
    with pytest.raises(ValueError, match="Unknown mapper"):
        MolecularExperiment.from_json('{"mapper":{"name":"typo"}}')
    with pytest.raises(TypeError):
        MolecularExperiment.from_json('{"unsupported":true}')


def test_benchmark_profile_and_lazy_campaign_grid():
    expected = {
        "JW": ("jordan-wigner", "auto", None),
        "P": ("parity", None, None),
        "PF": ("parity", "auto", None),
        "PT": ("parity", "auto", "auto"),
    }
    campaign = BenchmarkCampaign(
        mapper_keys=expected,
        shots=(64, 128),
        optimizers=("COBYLA", "SPSA"),
        repeats=2,
        maxiter=3,
    )
    assert len(campaign) == 32
    cases = list(campaign)
    assert len(cases) == 32
    assert not any(case.experiment.runs for case in cases)
    for key, values in expected.items():
        case = next(case for case in cases if case.mapper == key)
        selection = case.experiment.mapper()
        assert (selection.name, selection.particles, selection.tapering) == values
        assert case.experiment.backend().evaluation == "estimator"
        assert case.experiment.vqe().ansatz == "UCCD"
        assert not case.experiment.vqe().final_evaluation


def test_benchmark_matrix_expands_scalar_and_list_dimensions():
    campaign = MolecularExperiment.benchmark_matrix(
        mapper=["JW", "PT"],
        shots=[64, 128],
        optimizer="COBYLA",
        maxiter=[2, 3],
        repeats=2,
    )
    assert len(campaign) == 16
    cases = list(campaign)
    assert {case.mapper for case in cases} == {"JW", "PT"}
    assert {case.shots for case in cases} == {64, 128}
    assert {case.experiment.vqe().maxiter for case in cases} == {2, 3}
    assert all(case.safety()["safe"] for case in cases)
    assert all(not case.experiment.runs for case in cases)


def test_benchmark_safety_skips_long_cases_by_default():
    campaign = BenchmarkCampaign.matrix(maxiter=[100_000], max_estimated_seconds=1)
    case = next(iter(campaign))
    assert case.safety()["reason"] == "estimated_time_exceeds_budget"
    with pytest.raises(BenchmarkSafetyError):
        case.solve()
    records = campaign.run()
    assert records[0]["status"] == "skipped"
    assert records[0]["benchmark_safety"]["reason"] == "estimated_time_exceeds_budget"


def test_benchmark_safety_rejects_unknown_hardware_queue():
    experiment = MolecularExperiment(
        backend=Backend("hardware", shots=128, runtime_backend="ibm_test", transpilation="backend")
    )
    report = estimate_runtime(experiment)
    assert report["safe"] is False
    assert report["reason"] == "hardware_queue_time_unknown"


def test_benchmark_fixed_and_random_seed_plans(monkeypatch):
    fixed = MolecularExperiment.benchmark(
        seed=17,
        noise_p1=0.003,
        noise_p2=0.02,
    ).backend()
    assert (fixed.seed, fixed.seed_transpiler, fixed.seed_optimizer) == (17, 17, 17)
    assert fixed.seed_policy == "fixed"
    assert fixed.strength == 0.003
    assert fixed.two_qubit_strength == 0.02
    assert fixed.one_qubit_noise_gates == ("u1", "u2", "u3", "rz", "sx", "x")
    assert fixed.simulator_method == "automatic"
    assert fixed.transpilation == "backend"

    generated = iter((101, 202, 303))
    monkeypatch.setattr("secrets.randbits", lambda bits: next(generated))
    random = MolecularExperiment.benchmark(seed_mode="random").backend()
    assert (random.seed, random.seed_transpiler, random.seed_optimizer) == (101, 202, 303)


def test_two_qubit_only_noise_is_not_treated_as_noiseless():
    settings = Backend(
        "aer",
        noise="custom",
        noise_strength=0.0,
        two_qubit_noise_strength=0.02,
    )
    assert settings.has_noise
    assert settings.resolved_simulator_method == "density_matrix"
    with pytest.raises(ValueError, match="exact and noiseless"):
        Backend(
            "statevector",
            noise="custom",
            noise_strength=0.0,
            two_qubit_noise_strength=0.02,
        )


def test_explicit_active_orbital_indices_round_trip():
    experiment = MolecularExperiment(
        "Li 0 0 0; H 0 0 1.6",
        active_electrons=2,
        active_orbitals=2,
        active_orbital_indices=(1, 2),
    )
    restored = MolecularExperiment.from_json(json.dumps(experiment.configuration()))
    assert restored.molecule().active_orbital_indices == (1, 2)
    with pytest.raises(ValueError, match="indices"):
        MolecularExperiment(active_orbital_indices=(0, 1))


@pytest.mark.parametrize(
    "method",
    [
        AdaptVQE(maxiter=7, max_adapt_iterations=2),
        SQD(num_samples=20, samples_per_batch=4, seed=3),
    ],
)
def test_non_vqe_method_configuration_round_trip(method):
    experiment = MolecularExperiment(method=method)
    restored = MolecularExperiment.from_json(json.dumps(experiment.configuration()))
    assert restored.configuration() == experiment.configuration()
    assert type(restored.calculation_method()) is type(method)


def test_hardware_configuration_requires_explicit_target_and_precision():
    with pytest.raises(ValueError, match="runtime_backend"):
        Backend("hardware", shots=1024, transpilation="backend")
    with pytest.raises(ValueError, match="nominal shots"):
        Backend("hardware", runtime_backend="ibm_test", transpilation="backend")
    configured = Backend(
        "hardware",
        shots=1024,
        runtime_backend="ibm_test",
        transpilation="backend",
        execution_mode="session",
        session_max_time="30m",
    )
    assert configured.execution_mode == "session"
