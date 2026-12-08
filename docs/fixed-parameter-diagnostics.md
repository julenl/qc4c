# Fixed-parameter diagnostic campaigns

The campaign schema preserves frozen ISA circuits separately from chemistry and
optimization. This makes treatment comparisons conditional on the same state,
layout, circuit and observable.

Each version 1 plan has `kind: qc4c.fixed_parameter_campaign`, a saved Runtime
account profile, backend, total budget in seconds and a nonempty `cases` list. A
case contains a unique id and destination, QPY path and SHA-256 digest, the mapped
Pauli observable, resolved Estimator options, a positive maximum execution time and
arbitrary scientific metadata. Paths are relative to the plan.

Use `runtime_treatment_options` for the standard progression:

- `raw` disables DD, twirling and mitigation.
- `dd` adds XX dynamical decoupling.
- `twirl` adds gate twirling with explicit randomizations.
- `trex` adds measurement twirling and measurement mitigation.
- `zne` adds gate-folding factors 1, 3 and 5 with exponential and linear fits.

`partition_observable_qwc` keeps each qubit-wise commuting measurement group intact,
places every Pauli term in exactly one partition and verifies exact reconstruction.
Partitions can be executed as separate jobs when a provider rejects an expanded ZNE
payload. Sum their estimates, add the molecular offset once and combine independent
returned errors in quadrature.

`clifford_proxies` snaps RZ rotations to Clifford angles and selects distinct
controls with strong Hamiltonian support. Physical wire indices and two-qubit gates
are preserved. Their exact expectations are computed on a compact offline circuit.

## Run a campaign again

Use the original plan to resume an interrupted submission or collect its
results. The command looks up existing jobs by receipt or Runtime tag.

For a separate acquisition, prepare a new run directory first:

~~~sh
qc4c diagnostic replay runs/window-01/plan.json --destination runs/window-02
qc4c diagnostic submit runs/window-02/plan.json
qc4c diagnostic collect runs/window-02/plan.json
~~~

The destination must be new. Replay copies the plan and its QPY inputs.
It preserves the circuits, observables, options and order. The new path
gives the submission its own job tags. Replay runs offline and submission
returns job IDs without waiting for results.

Schema version 2 adds ordered multi-PUB jobs and an explicit `estimator` or
`sampler` primitive. This represents the article's four readout controls and paired
Clifford controls without changing their Runtime payload boundaries.
`qc4c diagnostic submit-next PLAN` submits one standalone job and exits.

## ErrorBudgetQC QST compatibility profile

The functions in `qc4c.adapters.qiskit.error_budget_qst` deliberately preserve the
article workflow rather than replacing it with generic equivalents:

- Python's seeded `random.Random(106440)` schedule and proxy candidate sequence;
- the original missing-Pauli-support rule for selecting the second proxy;
- the exact raw/DD/twirl/TREX/ZNE option dictionaries, including execution delay;
- four deterministic readout patterns and the original multi-PUB boundaries; and
- the four-way round-robin assignment of intact QWC groups used after IBM 8055.

Verify an archived acquisition and, optionally, compare every Runtime option with
the original study plan:

```bash
qc4c qst verify Results/qst-revision-window1-2026-11-30-eu \
  --options configs/study_plan.yaml
```

This verifies frozen QPY hashes, circuit/observable widths, result completeness,
billing reconciliation, the budget cap, ZNE traces, exact partition membership,
and offset/error recombination. Re-execution can reproduce the protocol and
payloads, but cannot promise identical stochastic observations or historical
calibration because real hardware changes with time.
