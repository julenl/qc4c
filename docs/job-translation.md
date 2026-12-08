# Portable job translation

QC4C stores a quantum job as a framework-neutral semantic record plus a selective
native snapshot. The semantic layer supports comparisons across Qiskit, PennyLane,
Qrisp and future providers. The native layer retains provider details that have no
safe universal interpretation. A translated record is not presented as a recreated
SDK object: arbitrary object graphs, provider connections and credentials are
neither portable nor safe to serialize.

## Canonical record

`JobRecord` schema version 1 has stable top-level sections:

- `identity`: framework, provider, native type, job ID and session ID.
- `lifecycle`: normalized and native status, timestamps, queue position and errors.
- `execution`: simulator/hardware target, primitive, options, session and usage.
- `artifacts`: content-addressed circuits and future large portable artifacts.
- `lineage`: an explicit derivation graph rather than one assumed workflow.
- `scientific`: molecule, observable meaning, units and algorithm context supplied by the caller.
- `program`: circuits, observables, parameters and transpilation information.
- `results`: comparable values such as expectations, errors and counts.
- `native`: selective public job data and the fullest available result representation.
- `environment`: host and dependency versions.
- `capture`: source, policies, preservation guarantees and a path-based issue ledger.
- `annotations`: campaign-specific labels that do not change scientific meaning.

An Estimator expectation is not automatically called an energy. Set
`scientific={"observable_role": "electronic_energy"}` only when that meaning is
known. Missing context stays unknown rather than being guessed.

## Program lineage

The graph accommodates generated, handwritten and hybrid programs:

```python
from qc4c import WorkflowLineage

generated = WorkflowLineage.driver_generated(
    driver="PySCFDriver",
    framework="qiskit",
    molecule={"formula": "H2"},
)

manual = WorkflowLineage.manual_circuit(framework="qiskit", name="bell")
```

Additional nodes can represent active-space transforms, mappings, imported
Hamiltonians, ansatze, transpilation or a cross-framework conversion. Explicit
edges allow branching and multiple inputs; no driver is required.

## Capture policies and limitations

Translation never submits or cancels a job. It calls `job.result()` only when
`include_result=True`; an already obtained result can instead be supplied. Backend
capture is `none`, `summary` or `full`. Full capture may invoke public backend
properties/defaults accessors and job-time properties/log accessors, and can
therefore perform provider reads. Runtime image, instance, primitive, privacy,
usage-estimation and version fields are retained when the installed client exposes
them. Some retrieved Runtime jobs no longer expose their original inputs; that
provider-side absence is recorded in the issue ledger.

Qiskit circuits are stored as QPY encoded in ASCII base64 and, when supported, as
OpenQASM 3. QPY is more conserving but version-dependent; OpenQASM is more portable
but cannot express every native feature. Repeated circuits are stored once under a
SHA-256 artifact ID; program and native-input sections contain references. Result
objects exposing `to_dict()` are
retained completely in that representation. Other containers are traversed
structurally. Unsupported values become typed `$unavailable` markers and appear in
the issue ledger. Credential-like fields are redacted. Unknown objects are never
blindly traversed through `__dict__` or pickled.

## Extending translators and formats

Framework adapters implement `JobTranslator` and live under their framework adapter
directory. Output projections implement `RecordFormat` in one standalone module.
Register either explicitly with `TranslationRegistry`; duplicate names are rejected.
The built-in `universal` format is canonical. `mybm-v2` is a deliberately lossy
compatibility projection with the familiar `system`, `transpilation`,
`backend_snapshot`, `execution` and `result` sections. Keep the universal archive
as the preservation source of truth. `mybm-legacy` emits exactly the historical
`Properties` and `Results` top-level layout for old CODEX-H2BM analysis code.
