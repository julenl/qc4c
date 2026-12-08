# QC4C (Quantum Computing for Chemistry)

QC4C reads a molecule and calculation settings from JSON or Python, prepares the
electronic problem with PySCF, and runs a Qiskit solver. It saves the energies,
resolved settings, and execution details together so a run can be inspected later.

The project supports the goals of EQeS: comparing algorithms, software libraries,
hardware platforms and calculation settings for electronic structure research.

See the [documentation](docs/README.md) for design notes and runnable examples.

## Status

Molecular VQE, ADAPT-VQE and SQD, PySCF preparation, Qiskit Nature mapping,
statevector and Aer simulation, and portable JSON archives are available. The
test suite exercises IBM Runtime execution with offline test doubles. Live QPU
execution remains experimental.

## Molecular experiments

Install with `python -m pip install qc4c`, or run `python -m pip install -e .`
from a source checkout. The default install includes Qiskit Nature, Qiskit
Algorithms, PySCF, Aer, and IBM Runtime. To run SQD, install `qc4c[sqd]`.

```python
from qc4c import MolecularExperiment

experiment = MolecularExperiment()
experiment.solve()
print(experiment.results["total_energy"])
experiment.save("h2.json")
restored = MolecularExperiment.load("h2.json")
```

For a full-orbital classical reference, including a spin check, call
`qc4c.full_fci_reference(experiment.molecule())`. The default twelve-spatial-orbital
guard prevents accidental exponential calculations and returns an explicit skipped
record when the full problem is larger.

Defaults mirror the documented H2 starting problem used by MyBM: H2 at 0.735
angstrom, neutral singlet, STO-3G, tapered parity mapping, HF-initialized UCCD,
Qiskit Estimator V2 and exact noiseless statevector execution.
The reference total energy is approximately -1.137306036 Hartree.

For mapped problems up to 16 qubits, every VQE run also computes a classical exact
reference with Qiskit's `NumPyMinimumEigensolver`. It is stored in
`run["results"]["exact_reference"]`, including electronic and total energies. This is
exact for the selected basis, active space and particle-sector mapping; larger
Hamiltonians record that the reference was skipped to avoid an unbounded matrix.

Configure everything at construction, or replace components with `.molecule(...)`,
`.mapper(...)`, `.backend(...)` and `.vqe(...)` before calling `.solve()`:

```python
experiment = MolecularExperiment(
    geometry="molecule.xyz",
    charge=0,
    multiplicity=1,
    basis="sto-3g",
    active_electrons=2,
    active_orbitals=2,
    backend="aer",
    shots=4096,
    noise="mild",
    noise_type="combined",
    seed=42,
    seed_policy="sequence",
    optimizer="COBYLA",
    maxiter=100,
)
run = experiment.solve()
```

Geometry may be an XYZ file (angstrom) or inline atom rows (explicit `unit` defaults
to angstrom). Charge is net molecular charge; multiplicity is 2S+1. Active orbitals
are spatial orbitals. RHF is used for singlets, ROHF for other multiplicities.
HF must converge before VQE starts. Explicit active orbital indices can be supplied
with `active_orbital_indices=(...)`. Only real molecular RHF/ROHF inputs and UCCD/UCCSD
ansatze are currently supported.

### ADAPT-VQE and SQD

Methods are independent specifications selected on the same molecular experiment:

```python
from qc4c import AdaptVQE, MolecularExperiment, SQD

adaptive = MolecularExperiment(method=AdaptVQE(excitation_pool="UCCSD", max_adapt_iterations=20))
adaptive.solve()

sqd = MolecularExperiment(
    method=SQD(
        sample_source="uniform",
        num_samples=10_000,
        samples_per_batch=100,
        num_batches=4,
        seed=7,
    )
)
sqd.solve()
```

ADAPT-VQE grows a UCCD/UCCSD excitation ansatz from measured gradients and performs
an inner VQE after each growth step. It currently runs on statevector or Aer, not
hardware. SQD uses `qiskit-addon-sqd` to repair sampled alpha/beta occupation
configurations and classically diagonalize their fermionic subspaces. The explicit
`uniform` source is useful for small reference tests; `hartree_fock` takes real
Sampler samples from a local statevector or noisy Aer circuit. A chemically useful
large-system SQD run needs a state-preparation circuit with correlated-state signal;
Hartree-Fock samples alone generally cannot recover correlation energy.

Install SQD support with `python -m pip install -e '.[simulation,sqd]'`.

### Reproduce MyBM-style benchmark grids

`MolecularExperiment.benchmark()` selects the original local research semantics:
Aer Estimator V2, nominal shots mapped to precision, explicit control of every seed,
UCC doubles, no extra final evaluation, and mapper variants `JW`, `P`, `PF`, `PT`.
The default fixed mode assigns `seed` to the simulator, transpiler and optimizer;
each can also be set independently. `seed_mode="random"` generates and records
three independent seeds, corresponding to MyBM's random campaign behavior.

```python
from qc4c import MolecularExperiment

for mapper in ("JW", "P", "PF", "PT"):
    for shots in (16, 64, 256, 1024):
        for optimizer in ("COBYLA", "SPSA", "SLSQP"):
            experiment = MolecularExperiment.benchmark(
                mapper=mapper,
                shots=shots,
                optimizer=optimizer,
                maxiter=200,
                seed_mode="random",
            )
            record = experiment.solve()
```

The lazy campaign helper expresses the same Cartesian product and performs no
calculation until each case is explicitly solved:

```python
from qc4c import BenchmarkCampaign

campaign = BenchmarkCampaign(
    mapper_keys=("JW", "P", "PF", "PT"),
    shots=(16, 64, 256, 1024),
    optimizers=("COBYLA", "SPSA", "SLSQP"),
    repeats=300,
    maxiter=200,
)
for case in campaign:
    record = case.solve()
    case.experiment.save(
        f"results/r{case.repeat:03d}-{case.mapper}-{case.shots}-{case.optimizer}.json"
    )
```

For a multidimensional matrix, use `benchmark_matrix`. A scalar is fixed across
the campaign; a list creates a dimension and every combination is generated:

```python
campaign = MolecularExperiment.benchmark_matrix(
    mapper=["JW", "PT"],
    shots=[256, 1024],
    optimizer=["COBYLA", "SLSQP"],
    maxiter=[40, 100],
    noise_p1=[0.0, 0.003],
    repeats=3,
)
```

Before running, inspect `campaign.preflight()`. It reports estimated state size,
logical CPUs, available memory and estimated elapsed time. `campaign.run()` skips
cases that exceed the default five-minute budget or have unknown hardware queue
time. Set `allow_long_runs=True` and choose a larger `max_estimated_seconds` when
you explicitly want to run them. `case.solve()` enforces the same check for an
individual case.

Records distinguish the best observed, last evaluated and optimizer-returned
parameter vectors. This matters for noisy VQE and later fixed-parameter
remeasurements. The compatibility profile intentionally remains local Aer; it does
not exercise IBM Runtime or claim calibrated-device reproduction.

### Transpilation and IBM Runtime execution

MyBM transpiles one parameterized ansatz once and reuses its physical layout for all
objective evaluations. QC4C keeps this controlled default with
`transpilation_policy="once"`. To deliberately search for a new layout before every
objective evaluation, use:

```python
experiment = MolecularExperiment(
    backend="hardware",
    runtime_backend="ibm_fez",
    runtime_account="my-saved-profile",
    shots=4096,
    transpilation="backend",
    transpilation_policy="per_evaluation",
    seed_transpiler_policy="random",
    refresh_target_each_evaluation=True,
    execution_mode="job",
)
```

`per_evaluation` means every objective-function call, which can be more frequent
than optimizer iterations. Changing layouts can mix calibration and physical-qubit
effects into the optimization, so each compilation seed, circuit and layout is
recorded. `refresh_target_each_evaluation=True` re-reads the backend target before
compilation; otherwise every compilation uses the target snapshot obtained when the
solve starts.

Runtime execution modes reproduce MyBM:

- `execution_mode="job"` passes the backend directly to Estimator V2. Each VQE
  objective evaluation is an independent Runtime job.
- `execution_mode="session"` opens one `Session` and submits those Estimator jobs
  inside it. `session_max_time="30m"` is optional.

This is not one cloud job containing the whole optimizer: MyBM also submits one
Estimator job per objective evaluation. IBM Runtime is included in the default install.
Construction and validation never contact IBM; `.solve()` does. QC4C stores a saved
account profile name, never a token.

### Simulators, noise and seeds

- `evaluation="estimator"` (default) uses Qiskit's Estimator, never a Sampler.
  With `shots=N`, N is a nominal benchmark label and precision is `1/sqrt(N)`,
  matching MyBM; it is not an actual shot count.
- `evaluation="pauli"` with Aer performs actual independent Pauli measurements,
  N shots **per nonidentity Pauli term per energy evaluation**. No grouping is used.
- `statevector` is exact and noiseless and therefore requires `shots=None`.
- `aer`, `shots=None` computes exact expectations, using a density matrix for gate noise.

Noise levels are `none`, `mild` (0.001), `moderate` (0.01), and `strong` (0.05).
`noise_strength` overrides the preset. Types are `depolarizing`, `amplitude_damping`,
`phase_damping`, `readout`, and `combined` (depolarizing plus readout).
For depolarizing noise, the two-qubit probability is min(10p, 1); damping applies
independent single-qubit channels to each CX operand. Readout flips each measured
bit with probability p and requires finite shots. Gate noise affects x/sx/id and
cx; rz is treated as ideal. These are illustrative synthetic models, not calibrated
devices or claims of realistic hardware performance. Measurement-basis rotations
also receive gate noise in sampled runs.

Seed policies: `fixed` reuses the root seed at every energy evaluation; `sequence`
draws a reproducible new seed per evaluation; `random` draws fresh entropy per
evaluation. Actual seeds are saved. `seed=None` uses fresh entropy, so repeated
solves need not agree. `seed_transpiler` independently controls circuit compilation.
Exact density-matrix noise averages quantum channels; seeds do not change that
deterministic expectation. Runs use CPU; Aer is restricted to one simulator thread.

Timing is recorded with monotonic nanosecond clocks. Each evaluation has
`evaluation["timing"]["wall_time_seconds"]` for the simulator execution itself and
`cpu_time_seconds` for process CPU time. The complete calculation has the same fields
at `run["timing"]` with scope `full_solve`, which includes chemistry preparation,
reference calculation and optimization. Use wall time for elapsed benchmark results;
use CPU time to identify host scheduling or parallelism effects.

For exact MyBM-style depolarizing settings, pass independent probabilities and a
seed plan directly:

```python
experiment = MolecularExperiment.benchmark(
    noise_p1=0.003,
    noise_p2=0.02,
    seed=7,  # all seedable components use 7
    seed_mode="fixed",
)
```

The executable comparison laboratory in `validation/mybm_aer/` checks matching
options, compiled circuits, operators, noise models, complete VQE histories, final
results and both native result formats against the local MyBM implementation.

Optimizer `auto` selects SLSQP for exact expectations and COBYLA for finite precision.
COBYLA, SLSQP and SPSA are supported through `qiskit-algorithms`. Finite-precision
convergence is not guaranteed.
`results.converged` reflects optimizer termination, not proof of chemical accuracy.
Ordinary experiments evaluate final parameters separately; the benchmark profile
does not, in order to reproduce MyBM. The ordinary reported standard error
excludes optimizer selection, noise-model and chemistry approximation errors.

### JSON input and archives

`MolecularExperiment.from_json(text)` and `.from_dict(settings)` accept partial
configurations with defaults. Nested sections are `molecule`, `mapper`, `backend`
and `method`; constructor-style flat settings also work. Reusable `Molecule`,
`Mapper`, `Backend`, `VQE`, `AdaptVQE` and `SQD` settings objects can be supplied
to the constructor. Method dictionaries use `kind: vqe`, `adapt_vqe` or `sqd`.

```bash
qc4c solve examples/h2.json --output results/h2.json
qc4c solve examples/h2_noisy.json --output results/h2-noisy.json
qc4c solve examples/h2_benchmark.json --output results/h2-benchmark.json
```

Archives are versioned ASCII JSON, with embedded geometry, requested/resolved settings,
environment versions, compiled OpenQASM 3 ansatz, mapped Hamiltonian, energy offsets,
synthetic noise description, evaluation timestamps/seeds, Aer job IDs/counts and
scientific results. Complex native values use `{"complex": [real, imag]}`; arrays
use nested lists. Native SDK objects and credentials are not serialized.
Loading works offline and restores QC4C records; another solve rebuilds SDK objects.
Archives protect existing files unless `overwrite=True` is explicitly supplied.

### Preserve native jobs as portable records

Translate a live Qiskit/Aer/Runtime job without waiting for its result:

```python
from qc4c import WorkflowLineage, save_job_record, translate_job

lineage = WorkflowLineage.driver_generated(
    driver="PySCFDriver", framework="qiskit", molecule={"formula": "H2"}
)
record = translate_job(job, lineage=lineage)
save_job_record(record, "job.json")
```

Pass `result=job.result()` when the result is already available, or explicitly set
`include_result=True` if the translator may wait. Retrieving a remote job requires
the already configured service; QC4C does not discover credentials:

```python
from qc4c import retrieve_job

record = retrieve_job("native-job-id", service=runtime_service)
```

`capture_backend="full"` adds public backend configuration, properties, defaults and
target summaries. Qiskit circuits are retained as QPY/base64 and OpenQASM 3 where
possible. `save_job_record(..., output="mybm-v2")` writes a deliberately lossy MyBM
schema-compatible projection; `output="mybm-legacy"` emits the older
`Properties`/`Results` layout. Retain the universal archive for preservation.
See [the job translation contract](docs/job-translation.md) for the field model,
lineage graph, redaction rules, limitations and plugin interface.

Every solve appends a new run, including failures, without replacing previous runs.
Simulator connectivity is all-to-all; physical layout and hardware calibration are
marked unavailable. Archives do not resume optimizer state or checkpoint a running
job automatically; call `.save()` to persist current records. Raw native snapshots
are selective exports, not complete SDK object dumps.

### Export native framework instructions

```python
experiment = MolecularExperiment(backend="aer", shots=4096, noise="mild", seed=42)
experiment.export_script("h2_native.py")
```

```bash
python h2_native.py --output h2_native_results.json
```

The standalone Python program uses PySCF, Qiskit Nature, Qiskit/Aer and SciPy
directly. It needs those dependencies but does not import or require QC4C. Its
configuration is editable near the top, and the complete preparation, mapping,
noise, measurement and optimization instructions are included as readable source.
The exporter copies the same implementation functions used by `.solve()`, so it
does not maintain a separate approximate recipe.

Export embeds geometry and the current full requested settings, performs no
chemistry calculation and leaves run history unchanged. Automatic particle counts,
tapering and optimizer choices resolve during execution through the same logic.
The script records results in an archive readable by `MolecularExperiment.load()`.
It warns about dependency versions differing from the export environment and
protects existing output files.

This is a fresh execution, not replay of a historical run: fresh randomness stays
fresh, and numerical differences can occur across versions or machines. Fixed seeds
and deterministic seed sequences retain their configured values. Exporting a prior
run's exact evaluated points or saved compiled circuit is a separate future feature.
Existing script files are protected unless `overwrite=True` is supplied.

### Fixed-parameter diagnostic campaigns

QC4C can preserve and execute frozen ISA circuits for controlled intervention
studies. `runtime_treatment_options()` resolves the progression `raw`, `dd`,
`twirl`, `trex` and `zne`. `freeze_diagnostic_case()` writes an immutable QPY
artifact and a portable plan row. Campaign plans retain Estimator options, job
timeouts, a total budget, scientific metadata and one unique destination per case.

```python
from qc4c import runtime_treatment_options
from qc4c.adapters.qiskit.fixed_diagnostics import (
    PLAN_KIND,
    freeze_diagnostic_case,
    partition_observable_qwc,
)

options = runtime_treatment_options("zne", shots=1024)
parts = partition_observable_qwc(mapped_hamiltonian, partitions=4)
row = freeze_diagnostic_case(
    "campaign",
    case_id="beh2-zne-part-0",
    circuit=frozen_isa,
    observable=parts[0],
    options=options,
    max_execution_time=45,
    metadata={"system": "BeH2", "arm": "zne", "partition": 0},
)
```

`clifford_proxies()` produces deterministic, classically exact controls while
preserving the physical circuit width and native two-qubit structure. It compacts
only the offline stabilizer calculation, so sparse layouts on large processors do
not require a full statevector.

Validate, submit and collect a completed campaign with separate CLI actions:

```bash
qc4c diagnostic validate campaign/plan.json
qc4c diagnostic submit campaign/plan.json
qc4c diagnostic collect campaign/plan.json
```

Each case is a standalone Runtime job. Submission is restart-safe through a stable
job tag and receipt. Collection stores the result, metadata, billed usage and both
submission-time and execution-time calibration snapshots. The sum of declared
per-job Runtime limits must fit the plan budget. Independent partition estimates
are recombined with `combine_independent_estimates()`, which adds their variances
and applies the molecular energy offset once.

### Inspect IBM quotas and queues

The read-only resources command discovers saved account profiles and reports their
remaining allocation and accessible backend queues:

```bash
qc4c resources
qc4c resources --account QN6-eu --backend ibm_aachen
qc4c resources --json
```

The exact ErrorBudgetQC QST compatibility audit is also available from the shell:

```bash
qc4c qst verify Results/qst-revision-window1-2026-11-30-eu \
  --options configs/study_plan.yaml
```

It checks frozen circuits, treatment options, billing, multi-PUB results, four-way
QWC recovery and independent partition recombination without contacting IBM or
submitting a job. The exact reproduction boundary is documented in
`docs/fixed-parameter-diagnostics.md`.

## Mapper API

```python
import qc4c
from qc4c import MolecularProcess

mp = MolecularProcess()
mp.mapper("Parity")
mapper = mp.mapper()  # same immutable selection; particles="auto", tapering=None

# Independently usable, with no process or quantum SDK needed:
mapper = qc4c.mapper("JW")
```

Supported names are `Parity`, `Jordan-Wigner`/`JW` and `Bravyi-Kitaev`/`BK`,
ignoring case, spaces, hyphens and underscores. Selection does not import Qiskit.
Reading a process's mapper before selecting one raises an explanatory error.
Selecting again replaces the settings; invalid selections preserve the previous one.

Install the optional integration with `python -m pip install -e '.[qiskit]'`.
To use a prepared Qiskit Nature problem (after any active-space transformation):

```python
mp = MolecularProcess(problem=problem)
mp.mapper("Parity", particles="auto", tapering=None)
native_mapper = mp.native_mapper()
# native_mapper can be passed directly to Qiskit Nature solvers and ansatze.

# Equivalent independent forms:
native_mapper = qc4c.mapper("Parity").to_qiskit(problem=problem)
native_mapper = qc4c.mapper("Parity", framework="qiskit", problem=problem)
```

For parity, `particles="auto"` reads `problem.num_particles`; `(n_alpha, n_beta)`
provides explicit counts, including `(0, 0)`; `None` disables particle-based
reduction. The integer `0` does not mean automatic selection. Automatic particles
require a problem and explicit counts are checked against it when provided.
For JW/BK, the default `"auto"` requests no particle-based reduction; explicit
particle counts are rejected because this option currently controls parity reduction.

`tapering=None` disables general symmetry tapering, independently of parity's
particle-based two-qubit reduction. `tapering="auto"` calls the problem's native
`get_tapered_mapper` helper and can perform symmetry computations. Supply the same
native mapper to the Hamiltonian, initial state, ansatz and auxiliary observables.

`qc4c --help` and `python -m qc4c --version` provide command-line entry points.

## Design principles

- Each component has one clear responsibility and an explicit input/output contract.
- Chemistry specifications and scientific results are independent of framework imports.
- Small components can be used individually or composed into complete calculations.
- Native framework objects remain accessible through documented adapter boundaries.
- Defaults are visible, validated and recorded; unsupported requests produce clear errors.
- Local simulation is the initial target. Remote execution is always explicit.

## Development

Use a separate environment for QC4C:

```bash
unset PYTHONPATH PYTHONUSERBASE
export PIP_CONFIG_FILE=/dev/null
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m build
```

Run `python -m pytest` for the full available suite. Qiskit integration tests skip
when the optional dependency is absent. Use `python -m pytest -m 'not integration'`
for framework-independent tests. See [the test strategy](tests/README.md).

## Project layout

The package lives in `src/qc4c/`; `tests/` mirrors its domains. Documentation lives
in `docs/`, and runnable input examples live in `examples/`.

Read [the architecture](docs/architecture.md),
[the initial milestones](docs/roadmap.md) and
[the contribution guide](CONTRIBUTING.md)
before implementing a component. The
[release procedure](docs/releasing.md) records
the checks for GitHub and PyPI.

## License and acknowledgement

QC4C is developed by Julen Larrucea at Fraunhofer IFAM within EQeS, subproject
"Chemie und Analyse auf Anwendungsebene", funded by BMFTR under contract
13N17338. The software is licensed under [Apache-2.0](LICENSE). See
[NOTICE](NOTICE) for the full acknowledgement and [CITATION.cff](CITATION.cff)
for the software citation. Related studies are listed in the
[research context](docs/research.md).
