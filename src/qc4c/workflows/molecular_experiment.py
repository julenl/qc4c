"""A molecular experiment from portable inputs to archived local VQE results."""

import time
from dataclasses import asdict
from pathlib import Path

from qc4c.chemistry.molecule import Molecule
from qc4c.execution.backend import Backend
from qc4c.io.archive import read_archive, write_archive
from qc4c.mapping.mapper import Mapper
from qc4c.methods.adapt_vqe import AdaptVQE
from qc4c.methods.sqd import SQD
from qc4c.methods.vqe import VQE
from qc4c.results.record import _timing, new_run, timestamp
from qc4c.workflows.molecular_process import MolecularProcess


class MolecularExperiment(MolecularProcess):
    """Configure and solve a molecule without assembling SDK objects.

    Defaults: H2 at 0.735 angstrom, neutral singlet, STO-3G, tapered parity mapping,
    HF-initialized UCCD, Estimator V2 and exact noiseless CPU statevector simulation.
    No computation or optional SDK import occurs during construction.

    Explicit Molecule, Backend, Mapper and VQE objects can be reused independently.
    Backend and method objects own their settings when supplied as objects.
    """

    def __init__(
        self,
        geometry: str | Path = "H 0 0 0; H 0 0 0.735",
        *,
        molecule: Molecule | None = None,
        charge: int = 0,
        multiplicity: int = 1,
        basis: str = "sto-3g",
        unit: str = "angstrom",
        active_electrons: int | None = None,
        active_orbitals: int | None = None,
        active_orbital_indices: tuple[int, ...] | None = None,
        mapper: str | Mapper = "Parity",
        particles="auto",
        tapering="auto",
        backend: str | Backend = "statevector",
        shots: int | None = None,
        noise: str = "none",
        noise_type: str = "depolarizing",
        noise_strength: float | None = None,
        two_qubit_noise_strength: float | None = None,
        one_qubit_noise_gates: tuple[str, ...] = ("x", "sx", "id"),
        two_qubit_noise_gates: tuple[str, ...] = ("cx",),
        seed: int | None = 0,
        seed_policy: str = "sequence",
        seed_transpiler: int = 0,
        seed_optimizer: int | None = None,
        evaluation: str = "estimator",
        optimization_level: int = 0,
        simulator_method: str | None = None,
        transpilation: str = "basis",
        transpilation_policy: str = "once",
        seed_transpiler_policy: str = "fixed",
        refresh_target_each_evaluation: bool = False,
        runtime_backend: str | None = None,
        runtime_account: str | None = None,
        runtime_instance: str | None = None,
        execution_mode: str = "job",
        session_max_time: int | str | None = None,
        resilience_level: int = 0,
        method: VQE | AdaptVQE | SQD | None = None,
        optimizer: str = "auto",
        maxiter: int = 100,
        tolerance: float = 1e-6,
        initial_point=None,
        ansatz: str = "UCCD",
        final_evaluation: bool = True,
        framework: str = "qiskit",
    ) -> None:
        super().__init__(framework=framework)
        if molecule is not None:
            if not isinstance(molecule, Molecule):
                raise TypeError("molecule must be a Molecule; use from_dict for JSON settings.")
            if (
                str(geometry),
                charge,
                multiplicity,
                basis,
                unit,
                active_electrons,
                active_orbitals,
                active_orbital_indices,
            ) != (
                "H 0 0 0; H 0 0 0.735",
                0,
                1,
                "sto-3g",
                "angstrom",
                None,
                None,
                None,
            ):
                raise ValueError("Supply either a Molecule or individual chemistry settings.")
        if isinstance(backend, Backend) and (
            shots,
            noise,
            noise_type,
            noise_strength,
            two_qubit_noise_strength,
            one_qubit_noise_gates,
            two_qubit_noise_gates,
            seed,
            seed_policy,
            seed_transpiler,
            seed_optimizer,
            evaluation,
            optimization_level,
            simulator_method,
            transpilation,
            transpilation_policy,
            seed_transpiler_policy,
            refresh_target_each_evaluation,
            runtime_backend,
            runtime_account,
            runtime_instance,
            execution_mode,
            session_max_time,
            resilience_level,
        ) != (
            None,
            "none",
            "depolarizing",
            None,
            None,
            ("x", "sx", "id"),
            ("cx",),
            0,
            "sequence",
            0,
            None,
            "estimator",
            0,
            None,
            "basis",
            "once",
            "fixed",
            False,
            None,
            None,
            None,
            "job",
            None,
            0,
        ):
            raise ValueError("Supply either a Backend or individual backend settings.")
        if method is not None:
            if not isinstance(method, (VQE, AdaptVQE, SQD)):
                raise TypeError("method must be VQE, AdaptVQE or SQD settings.")
            if (optimizer, maxiter, tolerance, initial_point, ansatz, final_evaluation) != (
                "auto",
                100,
                1e-6,
                None,
                "UCCD",
                True,
            ):
                raise ValueError("Supply either a VQE object or individual method settings.")
        if not isinstance(backend, (str, Backend)):
            raise TypeError("backend must be a name or Backend settings object.")
        self._molecule = molecule or Molecule.from_geometry(
            geometry,
            charge=charge,
            multiplicity=multiplicity,
            basis=basis,
            unit=unit,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            active_orbital_indices=active_orbital_indices,
        )
        if isinstance(mapper, Mapper):
            if (particles, tapering) != ("auto", "auto"):
                raise ValueError("Supply either a Mapper or individual mapping settings.")
            self.mapper(mapper)
        else:
            self.mapper(mapper, particles=particles, tapering=tapering)
        self._backend = (
            backend
            if isinstance(backend, Backend)
            else Backend(
                name=backend.lower(),
                shots=shots,
                noise=noise,
                noise_type=noise_type,
                noise_strength=noise_strength,
                two_qubit_noise_strength=two_qubit_noise_strength,
                one_qubit_noise_gates=one_qubit_noise_gates,
                two_qubit_noise_gates=two_qubit_noise_gates,
                seed=seed,
                seed_policy=seed_policy,
                seed_transpiler=seed_transpiler,
                seed_optimizer=seed_optimizer,
                evaluation=evaluation,
                optimization_level=optimization_level,
                simulator_method=simulator_method,
                transpilation=transpilation,
                transpilation_policy=transpilation_policy,
                seed_transpiler_policy=seed_transpiler_policy,
                refresh_target_each_evaluation=refresh_target_each_evaluation,
                runtime_backend=runtime_backend,
                runtime_account=runtime_account,
                runtime_instance=runtime_instance,
                execution_mode=execution_mode,
                session_max_time=session_max_time,
                resilience_level=resilience_level,
            )
        )
        self._method = method or VQE(
            optimizer, maxiter, tolerance, initial_point, ansatz, final_evaluation
        )
        self.runs: list[dict] = []

    def molecule(self, geometry: str | Path | Molecule | None = None, **settings) -> Molecule:
        """Return the molecular input or replace it; previous run records remain intact."""
        if geometry is not None:
            if isinstance(geometry, Molecule):
                if settings:
                    raise ValueError("A Molecule object already contains its settings.")
                value = geometry
            else:
                value = Molecule.from_geometry(geometry, **settings)
            self._molecule = value
            self.problem = None
        elif settings:
            raise ValueError("Supply geometry when replacing molecule settings.")
        return self._molecule

    def backend(self, name: str | Backend | None = None, **settings) -> Backend:
        """Select local statevector/Aer settings, or return the current selection."""
        if name is not None:
            if isinstance(name, Backend):
                if settings:
                    raise ValueError("A Backend object already contains its settings.")
                value = name
            else:
                value = Backend(name.lower(), **settings)
            self._backend = value
        elif settings:
            raise ValueError("Supply a backend name when replacing settings.")
        return self._backend

    def vqe(self, **settings) -> VQE:
        """Return the VQE settings or replace them using sensible defaults."""
        if settings:
            self._method = VQE(**settings)
        if not isinstance(self._method, VQE):
            raise TypeError("The selected method is not VQE; use calculation_method().")
        return self._method

    def calculation_method(self, value=None):
        """Return or replace the complete VQE, ADAPT-VQE or SQD specification."""
        if value is not None:
            if not isinstance(value, (VQE, AdaptVQE, SQD)):
                raise TypeError("value must be VQE, AdaptVQE or SQD settings.")
            self._method = value
        return self._method

    @classmethod
    def benchmark(
        cls,
        *,
        mapper: str = "PT",
        shots: int = 1024,
        optimizer: str = "COBYLA",
        maxiter: int = 40,
        seed: int | None = 1,
        seed_mode: str = "fixed",
        seed_transpiler: int | None = None,
        seed_optimizer: int | None = None,
        noise_p1: float = 0.0,
        noise_p2: float | None = None,
        **settings,
    ) -> "MolecularExperiment":
        """Build a local configuration matching the MyBM Estimator-VQE workflow.

        ``shots`` is deliberately a nominal benchmark label: Aer Estimator V2 uses
        ``precision=1/sqrt(shots)``. No Sampler or explicit Pauli sampling is used.
        The optimizer's returned value is reported without an extra evaluation,
        matching the original benchmark loop.
        """
        if "backend" in settings or "method" in settings:
            raise ValueError("benchmark() owns backend and method settings.")
        if seed_mode not in ("fixed", "random"):
            raise ValueError("seed_mode must be fixed or random.")
        if seed_mode == "random":
            if any(value is not None for value in (seed_transpiler, seed_optimizer)):
                raise ValueError("Random seed mode generates all seed values.")
            import secrets

            seed = secrets.randbits(32)
            seed_transpiler = secrets.randbits(32)
            seed_optimizer = secrets.randbits(32)
        else:
            if seed is None:
                raise ValueError("Fixed seed mode requires seed to be an integer.")
            seed_transpiler = seed if seed_transpiler is None else seed_transpiler
            seed_optimizer = seed if seed_optimizer is None else seed_optimizer
        noisy = noise_p1 != 0 or noise_p2 not in (None, 0)
        return cls(
            mapper=Mapper.benchmark(mapper),
            backend=Backend(
                name="aer",
                shots=shots,
                noise="custom" if noisy else "none",
                noise_type="depolarizing",
                noise_strength=noise_p1 if noisy else None,
                two_qubit_noise_strength=noise_p2,
                one_qubit_noise_gates=("u1", "u2", "u3", "rz", "sx", "x"),
                two_qubit_noise_gates=("cx",),
                seed=seed,
                seed_policy="fixed",
                seed_transpiler=seed_transpiler,
                seed_optimizer=seed_optimizer,
                evaluation="estimator",
                optimization_level=0,
                simulator_method="automatic" if noisy else "statevector",
                transpilation="backend",
            ),
            method=VQE(
                optimizer=optimizer,
                maxiter=maxiter,
                tolerance=None,
                ansatz="UCCD",
                final_evaluation=False,
            ),
            **settings,
        )

    @classmethod
    def benchmark_matrix(cls, **parameters):
        """Build a Cartesian benchmark campaign from scalar or list settings."""
        from qc4c.workflows.benchmark import BenchmarkCampaign

        return BenchmarkCampaign.matrix(**parameters)

    @property
    def results(self) -> dict | None:
        """Return the latest run's scientific results, or None before success."""
        return self.runs[-1]["results"] if self.runs else None

    def configuration(self) -> dict:
        """Return JSON-compatible requested settings, independent of native objects."""
        return {
            "framework": self.framework,
            "molecule": asdict(self._molecule),
            "mapper": asdict(self.mapper()),
            "backend": asdict(self._backend),
            "method": {
                "kind": (
                    "adapt_vqe"
                    if isinstance(self._method, AdaptVQE)
                    else "sqd"
                    if isinstance(self._method, SQD)
                    else "vqe"
                ),
                **asdict(self._method),
            },
        }

    @classmethod
    def from_dict(cls, configuration: dict) -> "MolecularExperiment":
        """Construct from nested portable settings, or constructor keyword settings.

        Nested format uses molecule, mapper, backend and method dictionaries.
        Unspecified components and component fields use the normal defaults.
        Unknown fields are rejected by constructors.
        """
        values = dict(configuration)
        if isinstance(values.get("molecule"), dict):
            molecular = dict(values["molecule"])
            if "atoms" in molecular:
                molecular["atoms"] = tuple(tuple(atom) for atom in molecular["atoms"])
                if isinstance(molecular.get("active_orbital_indices"), list):
                    molecular["active_orbital_indices"] = tuple(molecular["active_orbital_indices"])
                values["molecule"] = Molecule(**molecular)
            else:
                geometry = molecular.pop("geometry", "H 0 0 0; H 0 0 0.735")
                values["molecule"] = Molecule.from_geometry(geometry, **molecular)
        if isinstance(values.get("mapper"), dict):
            mapping = dict(values["mapper"])
            mapping.setdefault("name", "Parity")
            if isinstance(mapping.get("particles"), list):
                mapping["particles"] = tuple(mapping["particles"])
            values["mapper"] = Mapper(**mapping)
        if isinstance(values.get("backend"), dict):
            values["backend"] = Backend(**values["backend"])
        if isinstance(values.get("method"), dict):
            method = dict(values["method"])
            kind = method.pop("kind", "vqe")
            if not isinstance(kind, str):
                raise ValueError("Calculation method kind must be a string.")
            kind = kind.lower().replace("-", "_")
            method_types = {"vqe": VQE, "adapt_vqe": AdaptVQE, "sqd": SQD}
            if kind not in method_types:
                raise ValueError(f"Unknown calculation method {kind!r}.")
            values["method"] = method_types[kind](**method)
        return cls(**values)

    @classmethod
    def from_json(cls, text: str) -> "MolecularExperiment":
        """Construct from JSON configuration text; performs no calculation."""
        import json

        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Experiment configuration must be a JSON object.")
        return cls.from_dict(data)

    def solve(self) -> dict:
        """Run local PySCF/UCC VQE and retain a new success or failure record.

        Returns the run record. Optimizer termination and numerical convergence
        are reported separately from successful completion of the run itself.
        """
        run_wall_start = time.perf_counter_ns()
        run_cpu_start = time.process_time_ns()
        record = new_run(self.configuration())
        self.runs.append(record)
        try:
            if isinstance(self._method, AdaptVQE):
                from qc4c.adapters.qiskit.adapt_vqe import solve
            elif isinstance(self._method, SQD):
                from qc4c.adapters.qiskit.sqd import solve
            else:
                from qc4c.adapters.qiskit.vqe import solve

            self.problem = solve(self._molecule, self.mapper(), self._backend, self._method, record)
            record["status"] = "completed"
        except BaseException as error:
            record["status"] = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            record["timing"] = _timing(run_wall_start, run_cpu_start, scope="full_solve")
            record["finished_at"] = timestamp()
        return record

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save portable configuration and all runs as ASCII JSON, without pickle."""
        return write_archive(
            path,
            {
                "schema_version": 1,
                "kind": "qc4c.molecular_experiment",
                "saved_at": timestamp(),
                "configuration": self.configuration(),
                "runs": self.runs,
            },
            overwrite=overwrite,
        )

    def export_script(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Export a fresh native Qiskit/PySCF solve, without requiring QC4C to run it.

        Embeds current configuration and geometry. Existing run records and live
        SDK objects are not included. Export itself performs no calculation.
        """
        from qc4c.io.script import export_qiskit_script

        if not isinstance(self._method, VQE):
            raise NotImplementedError("Native script export currently supports VQE only.")

        return export_qiskit_script(path, self.configuration(), overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> "MolecularExperiment":
        """Restore configuration and results offline; rebuild native objects on solve."""
        record = read_archive(path)
        experiment = cls.from_dict(record["configuration"])
        if not isinstance(record.get("runs"), list):
            raise ValueError("Archive runs must be a list.")
        experiment.runs = record["runs"]
        return experiment
