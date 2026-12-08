# Architecture draft

Status: draft, 2026-11-15. `MolecularExperiment` now composes PySCF chemistry,
Qiskit Nature mapping, VQE, ADAPT-VQE or SQD, statevector/Aer execution and an
explicit optional IBM Runtime VQE adapter.
JSON input, a solve CLI and ASCII archives are implemented. `MolecularProcess`
remains available for the earlier component-only API. Other providers, plugins,
and general artifact interchange remain proposed.

`MolecularExperiment.export_script()` exports the same local adapter implementation
as a standalone native Python program. Explicit source-definition selections keep
export and runtime aligned and fail clearly when required definitions are renamed.
Exports embed current settings and geometry; they do not resolve chemistry during
export or replay past random draws. Tests block QC4C imports while executing exports
and compare native scientific outputs with the regular solve path.

## User contract

A chemist describes a molecule, electronic model, method and execution target in
a short input file or interactive CLI. QC4C resolves defaults, checks compatibility,
assembles native framework objects and returns scientific results. Routine use
must not require Python programming or knowledge of gates.

The same specifications should also be usable through a Python API. File input,
interactive prompts and Python calls must converge on the same validation path.

## Package responsibilities

```text
QC4C/
  pyproject.toml
  src/qc4c/
    chemistry/        molecular and electronic-model specifications
    mapping/          mapping specifications and provider contracts
      mappers/        future QC4C-owned mapping algorithms
    methods/          solver, ansatz and optimizer specifications
    execution/        target settings, capabilities and run lifecycle
    results/          scientific outputs and provenance
    translation/      universal job schema, registry and output formats
    workflows/        stage composition and resolved execution plans
    adapters/         framework and chemistry-engine implementations
      qiskit/         first optional integration
    interop/          supported artifact conversions
    comparison/       result comparisons and optional object checks
    io/               input parsing, geometry readers and serialization
    cli/              commands, prompts and presentation
  tests/              mirrors package responsibilities as tests are added
  examples/           executable inputs as features become available
  docs/               architecture, decisions and development roadmap
```

Future integration directories such as `adapters/pennylane/`, `adapters/qrisp/`,
`adapters/openfermion/` and `adapters/pyscf/` should be added when implemented.
Quantum framework, chemistry engine and hardware provider are separate roles;
a framework adapter need not implement every role.

## Dependency direction

Common specifications, results and contracts form the inner layer. Workflow logic
and adapters depend on those contracts. The CLI and file readers compose them.
Common data models must not import SDKs. The mapper convenience method lazily
dispatches explicit `to_qiskit()` requests to its adapter. Adapters must not depend on CLI
prompts or import one another to perform hidden conversions.

Keep contracts close to their domain: mapping contracts in `mapping/`, execution
contracts in `execution/`. Avoid a miscellaneous `core/` or `utils/` that gradually
collects unrelated functionality. Extract genuinely shared primitives only when
multiple implemented components need them.

## Mapping: method versus implementation

The user selects an algorithm such as `jordan-wigner`; a provider selects its
implementation. Treat these as separate identifiers so a future native algorithm
can coexist with Qiskit's or PennyLane's implementation of the same method.

Mapping modules (the registry and protocol remain future extension points):

```text
mapping/mapper.py                  immutable request and resolved mapping settings
mapping/protocols.py               typed MappingProvider contract
mapping/registry.py                canonical names, aliases and provider lookup
mapping/mappers/jordan_wigner.py   only if QC4C implements its own algorithm
adapters/qiskit/mapping.py         wrapper around Qiskit Nature mapping APIs
```

Do not create empty classes for every known algorithm. One adapter module may
implement several small wrappers; split it when responsibilities warrant it.
Names such as `Mapper`, `MapperSpec` and `MappingResult` are provisional.

Normalize aliases (`JW`, `jordan_wigner`, `Jordan-Wigner`) to a stable canonical
identifier. Persist canonical identifiers, provider name and resolved settings.
An explicit registry should reject alias collisions and unknown names.

Separate particle sector, parity-specific reduction and general symmetry tapering.
Automatic particle selection must use the transformed active-space problem rather
than the original full molecule. Record which problem determines the sector.
The mapped Hamiltonian, reference state, ansatz and auxiliary observables must share
the same encoding and tapering metadata.

Adding an external method, including a future tree mapping, requires a provider,
documented conventions and contract tests. Algorithm names must identify the actual
method precisely. No framework capability should be assumed from a similar name.

## Component contracts and composition

Use small typed protocols with explicit inputs and outputs. Prefer immutable
specifications; keep mutable job state separate. Avoid a universal base class or
one global session that owns chemistry, mapping and execution together.

A session may hold explicit defaults and available providers. Resolved plans must
contain those settings rather than depending on mutable global state. Native
objects belong to adapter-owned handles with documented lifetime and framework
identity; portable configuration must not serialize arbitrary Python objects.

Start with explicitly registered built-in providers. When external plugins are
needed, discover package entry points such as `qc4c.providers`, then load providers
only when selected. Adding a provider should not require editing workflow logic.
Document the contract version before accepting third-party plugins.

## Calculation lifecycle

Proposed stages:

1. Parse input and validate static chemistry/settings.
2. Resolve providers and check installed versions/capabilities.
3. Prepare the electronic problem through an explicit calculation step.
4. Resolve problem-dependent settings and assemble the execution plan.
5. Execute, collect results and persist provenance.
6. Compare completed results when requested.

The first compatibility profile is the author's MyBM research workflow. It uses
Aer Estimator V2 rather than a Sampler, maps nominal shots to target precision,
uses UCC doubles and supports the `JW`, `P`, `PF` and `PT` mapping variants.
`BenchmarkCampaign` lazily generates calculation grids; it is orchestration, not a
second scientific implementation. Explicit Pauli measurements remain a separate
execution mode so the two statistical meanings cannot be silently interchanged.
The compatibility profile can either fix simulator, transpiler and optimizer seeds
independently or generate and record all three. The executable reference comparison
is kept under `validation/mybm_aer/` and is deliberately restricted to local Aer.
MyBM's single compilation per parameterized ansatz remains the default. An explicit
per-evaluation policy can recompile and optionally refresh the Runtime backend target;
its varying layouts are recorded because this changes the experimental conditions.

IBM job mode and session mode differ only in the Estimator execution context. Both
submit one primitive job per VQE objective call, matching MyBM. Sessions are closed
by the adapter and credentials are resolved only by the optional Runtime client.

ADAPT-VQE is modeled separately because its excitation pool grows during execution.
SQD is not an optimizer: its contract contains sample provenance, alpha/beta
occupation ordering, recovery iterations and classical subspace diagonalization.

Keep configuration validation cheap. Preparing integrals and discovering symmetries
can require computation: do not hide them in constructors or promise that a full
preview is free. A preview should identify unresolved values and required work.

Different interfaces should call the same application operations. Future Unix-style
commands may include `validate`, `prepare`, `run` and `compare`, with versioned
artifacts between stages. Support explicit files first. JSON output can support
pipes later; put diagnostics on stderr and use meaningful exit codes.

## Inputs and results

Choose one initial file format, probably YAML parsed safely into a typed model.
Keep the validated model independent of the parser so JSON can be added later.
Resolve relative geometry paths against the input file, not the process directory.
Specify units explicitly. Reject unknown keys and inconsistent electron/spin counts.
Interactive input should generate an ordinary editable file using the same schema.

Persist both requested and fully resolved settings. Results must distinguish total
and electronic energies and report units, energy offsets, convergence, uncertainty,
timings, framework versions and seeds. Record method- and provider-specific settings
in namespaced fields. Credentials never belong in inputs or result artifacts.

Execution policies such as IBM sessions belong to provider settings and capability
checks. Unsupported policies must fail explicitly. No import, validation command or
constructor may submit jobs or install packages automatically.

## Interchange and comparison

Support three independent uses: rerun a common specification, convert a supported
artifact, and compose stages from different providers. Begin with molecular data,
integrals and fixed Pauli operators. Conversions must record ordering conventions,
symmetry sectors, preserved information and any loss of parameters or gradients.

Result comparisons are the main user feature: energies, properties, convergence,
uncertainty, runtime and cost. Label controlled comparisons separately from runs
using framework defaults. Same method names do not prove identical approximations.
Native-object comparisons are optional diagnostics and must not be a prerequisite
for running chemistry calculations.

Job translation follows the same boundary. The universal schema and format registry
do not import an SDK; `adapters/qiskit/job_translation.py` owns Qiskit inspection and
QPY/OpenQASM encoding. Semantic normalization and native retention are separate so
provider-only fields survive without being mislabeled as portable concepts. See
`docs/job-translation.md` for the versioned field contract and capture limitations.

## Scope control

Begin in one distribution with optional integrations. Split provider packages only
when dependency conflicts or release schedules justify it. Do not build a universal
circuit language, distributed scheduler or plugin marketplace in the first release.
Establish contracts through one working Qiskit calculation, then challenge them
with Qrisp and PennyLane before treating them as stable public APIs.
