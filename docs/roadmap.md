# Initial milestones

## 1. Readable input and first complete calculation

Define a versioned input schema and chemistry/result models. Implement one Qiskit
Nature route from H2 XYZ input to an exact classical reference and local VQE result.
Support a deliberately small set of basis, mapping, ansatz and optimizer options.
Save requested/resolved input and scientific results. Run the example through a
CLI without requiring user-written Python.

Acceptance: validated units and spin, correct energy offsets, reference tolerance,
actionable invalid-input errors and reproducible configuration records.

## 2. Mapper extension contract

Add explicit/automatic particles, parity reduction and optional tapering. Test with
transformed active spaces and native framework calls. Demonstrate registering one
additional mapping provider without modifying workflow orchestration.

Acceptance: compatible Hamiltonian, reference state and ansatz; no silent fallback;
reported provider capabilities; tests independent of framework object internals.

## 3. Cross-framework evidence

Add a second framework, prioritizing Qrisp and then PennyLane according to EQeS
needs. Reuse fixed electronic inputs to distinguish chemistry differences from
quantum implementation differences. Exercise one explicit artifact transfer and
compare scientific outputs with documented tolerances.

Acceptance: one portable calculation specification, clear capability differences
and a useful result comparison without manual framework assembly by the user.

## 4. Sampling and execution services

Add finite sampling and noisy simulation, then explicitly requested hardware runs.
Define shot allocation, precision and convergence semantics per execution provider.
Persist job identifiers, uncertainty, failures and restart information.

## 5. Public release readiness

Confirm authorization for the selected Apache-2.0 license, review supported
dependency versions, add CI,
exercise examples on clean environments and document how to add a provider.
Publish only with explicit owner consent. Broader native-object conversions and
plugin distribution follow demonstrated demand rather than preceding it.
