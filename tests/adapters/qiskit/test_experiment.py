"""Scientific, sampling, noise and archive checks for the local stack."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("qiskit_aer")

from pyscf import lib
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qc4c import SQD, AdaptVQE, MolecularExperiment
from qc4c.adapters.qiskit.simulation import Evaluator
from qc4c.cli.main import main
from qc4c.execution.backend import Backend

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def scf_threads():
    with lib.with_omp_threads(1):
        yield


def test_default_energy_and_archive(tmp_path):
    experiment = MolecularExperiment()
    record = experiment.solve()
    assert record["status"] == "completed"
    assert record["results"]["total_energy"] == pytest.approx(-1.1373060357, abs=1e-7)
    assert record["results"]["exact_reference"]["status"] == "computed"
    assert record["results"]["exact_reference"]["method"] == "NumPyMinimumEigensolver"
    assert record["results"]["exact_reference"]["total_energy"] == pytest.approx(
        -1.1373060357, abs=1e-9
    )
    assert record["timing"]["scope"] == "full_solve"
    assert record["timing"]["wall_time_seconds"] >= 0
    assert record["timing"]["cpu_time_seconds"] >= 0
    assert record["evaluations"]
    assert all(entry["timing"]["wall_time_seconds"] >= 0 for entry in record["evaluations"])
    assert record["results"]["converged"] is not False
    assert record["resolved"]["ansatz"] == "UCCD"
    assert record["resolved"]["backend"]["evaluation"] == "estimator"
    assert record["resolved"]["num_particles"] == [1, 1]
    assert record["environment"]["packages"]["pyscf"]
    original = record["results"].copy()
    experiment.backend("aer")
    second = experiment.solve()
    assert second["results"]["total_energy"] == pytest.approx(original["total_energy"], abs=1e-7)
    assert record["results"] == original
    assert record["id"] != second["id"]
    path = experiment.save(tmp_path / "h2.json")
    restored = MolecularExperiment.load(path)
    assert restored.results == experiment.results
    assert len(restored.runs) == 2


def test_active_space_and_seeded_sampled_vqe(tmp_path):
    experiment = MolecularExperiment(
        backend="aer",
        shots=256,
        seed=18,
        maxiter=8,
        active_electrons=2,
        active_orbitals=2,
        noise="mild",
        noise_type="combined",
        evaluation="pauli",
    )
    first = experiment.solve()
    second = experiment.solve()
    assert first["resolved"]["optimizer"] == "COBYLA"
    assert first["results"] == second["results"]
    assert first["results"]["standard_error"] > 0
    assert all(sum(c.values()) == 256 for c in first["evaluations"][-1]["native"]["counts"])
    assert len({e["seed_simulator"] for e in first["evaluations"]}) == len(first["evaluations"])
    experiment.save(tmp_path / "sampled.json")


@pytest.mark.parametrize("kind", ["depolarizing", "amplitude_damping", "phase_damping"])
def test_physical_noise_exact_and_serializable(kind, tmp_path):
    experiment = MolecularExperiment(backend="aer", noise="moderate", noise_type=kind, maxiter=3)
    result = experiment.solve()
    assert np.isfinite(result["results"]["total_energy"])
    assert result["resolved"]["backend"]["method"] == "density_matrix"
    path = experiment.save(tmp_path / f"{kind}.json")
    assert json.loads(path.read_text())["runs"][0]["status"] == "completed"


def test_amplitude_damping_has_expected_action():
    circuit = QuantumCircuit(1)
    circuit.x(0)
    evaluator = Evaluator(
        Backend("aer", noise_type="amplitude_damping", noise_strength=0.2),
        circuit,
        SparsePauliOp("Z"),
    )
    assert evaluator.evaluate([])["electronic_energy"] == pytest.approx(-0.6, abs=1e-10)


@pytest.mark.parametrize("policy", ["fixed", "sequence", "random"])
def test_sampling_seed_policies(policy):
    circuit = QuantumCircuit(1)
    circuit.h(0)
    settings = Backend("aer", shots=128, seed=123, seed_policy=policy)
    evaluator = Evaluator(settings, circuit, SparsePauliOp("Z"))
    first, second = evaluator.evaluate([]), evaluator.evaluate([])
    if policy == "fixed":
        assert first["seed_simulator"] == second["seed_simulator"] == 123
        assert first["electronic_energy"] == second["electronic_energy"]
    elif policy == "sequence":
        assert first["seed_simulator"] != second["seed_simulator"]
        replay = Evaluator(settings, circuit, SparsePauliOp("Z"))
        assert replay.evaluate([])["electronic_energy"] == first["electronic_energy"]
    else:
        assert 0 <= first["seed_simulator"] < 2**32
        # Replay a random point with its recorded seed.
        replay = Evaluator(
            Backend("aer", shots=128, seed=first["seed_simulator"], seed_policy="fixed"),
            circuit,
            SparsePauliOp("Z"),
        )
        assert replay.evaluate([])["electronic_energy"] == first["electronic_energy"]


def test_per_evaluation_transpilation_records_each_compilation():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    evaluator = Evaluator(
        Backend(
            "aer",
            shots=64,
            transpilation="backend",
            transpilation_policy="per_evaluation",
            seed_transpiler_policy="sequence",
            seed_transpiler=5,
        ),
        circuit,
        SparsePauliOp("Z"),
    )
    first = evaluator.evaluate([])
    second = evaluator.evaluate([])
    assert evaluator.compile_count == 2
    assert (
        first["native"]["transpilation"]["seed_transpiler"]
        != second["native"]["transpilation"]["seed_transpiler"]
    )


def test_readout_noise_moves_deterministic_measurement():
    evaluator = Evaluator(
        Backend(
            "aer",
            shots=4096,
            noise_type="readout",
            noise_strength=0.2,
            evaluation="pauli",
        ),
        QuantumCircuit(1),
        SparsePauliOp("Z"),
    )
    assert evaluator.evaluate([])["electronic_energy"] == pytest.approx(0.6, abs=0.06)


def test_mybm_benchmark_uses_estimator_precision_without_extra_evaluation():
    experiment = MolecularExperiment.benchmark(shots=64, maxiter=3, seed=7)
    run = experiment.solve()
    assert run["resolved"]["ansatz"] == "UCCD"
    assert run["resolved"]["mapper_class"] == "TaperedQubitMapper"
    assert run["resolved"]["backend"]["evaluation"] == "estimator"
    assert run["resolved"]["backend"]["nominal_shots"] == 64
    assert run["resolved"]["backend"]["estimator_precision"] == pytest.approx(0.125)
    assert run["evaluations"][0]["native"]["primitive"] == "EstimatorV2"
    assert "counts" not in run["evaluations"][0]["native"]
    assert run["parameter_selection"]["reported_source"] == "optimizer_result"
    assert run["results"]["electronic_energy"] == pytest.approx(
        run["results"]["optimizer"]["objective_energy"]
    )


def test_lih_active_space_energy_offsets():
    experiment = MolecularExperiment(
        "Li 0 0 0; H 0 0 1.6",
        active_electrons=2,
        active_orbitals=2,
        active_orbital_indices=(1, 2),
    )
    run = experiment.solve()
    assert run["resolved"]["num_particles"] == [1, 1]
    assert run["results"]["total_energy"] == pytest.approx(-7.862114246, abs=2e-7)
    assert "ActiveSpaceTransformer" in run["resolved"]["energy_constants_hartree"]
    assert "OPENQASM 3" in run["resolved"]["circuit"]["parameterized_qasm"]


def test_adapt_vqe_h2_ground_state():
    experiment = MolecularExperiment(
        method=AdaptVQE(
            excitation_pool="UCCD",
            maxiter=20,
            max_adapt_iterations=3,
        )
    )
    run = experiment.solve()
    assert run["resolved"]["method"] == "ADAPT-VQE"
    assert run["results"]["total_energy"] == pytest.approx(-1.1373060357, abs=1e-7)
    assert run["results"]["selected_operator_count"] == 1


def test_sqd_uniform_reference_recovers_h2_ground_state():
    experiment = MolecularExperiment(
        method=SQD(
            num_samples=100,
            samples_per_batch=4,
            max_iterations=5,
            seed=7,
        )
    )
    run = experiment.solve()
    assert run["resolved"]["method"] == "SQD"
    assert run["resolved"]["sampling"]["source"] == "uniform_reference"
    assert run["results"]["total_energy"] == pytest.approx(-1.1373060357, abs=1e-9)
    assert run["results"]["subspace_dimension"] == 4


def test_sqd_hartree_fock_sampling_runs_on_noisy_aer():
    experiment = MolecularExperiment(
        backend="aer",
        noise="mild",
        method=SQD(
            sample_source="hartree_fock",
            num_samples=100,
            samples_per_batch=2,
            max_iterations=3,
            seed=11,
        ),
    )
    run = experiment.solve()
    assert run["resolved"]["sampling"]["source"] == "hartree_fock_sampler"
    assert np.isfinite(run["results"]["total_energy"])


@pytest.mark.parametrize(
    "filename",
    [
        "h2.json",
        "h2_noisy.json",
        "h2_benchmark.json",
        "h2_adapt_vqe.json",
        "h2_sqd.json",
    ],
)
def test_documented_input_files(filename):
    path = Path(__file__).resolve().parents[3] / "examples" / filename
    experiment = MolecularExperiment.from_json(path.read_text())
    # Keep the noisy example test short; full optimization is not needed to
    # verify that this public configuration composes correctly.
    if experiment.backend().shots is not None:
        experiment.vqe(optimizer="COBYLA", maxiter=8)
    run = experiment.solve()
    assert run["status"] == "completed"
    json.dumps(run, allow_nan=False)


def test_cli_resolves_xyz_relative_to_input(tmp_path, capsys):
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.735\n")
    source = folder / "input.json"
    source.write_text('{"molecule":{"geometry":"h2.xyz"}}')
    output = tmp_path / "record.json"
    assert main(["solve", str(source), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["total_energy"] == pytest.approx(-1.137306036)
    assert MolecularExperiment.load(output).results is not None
