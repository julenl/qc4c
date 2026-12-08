# Testing strategy

Mirror package domains, for example `tests/mapping/test_mapper.py` and
`tests/adapters/qiskit/test_mapping.py`. Add tests when functionality is implemented;
empty package imports do not need placeholder tests.

- Unit tests run without optional quantum frameworks and cover validation and defaults.
- Adapter contract tests check that implementations obey the same documented interface.
- Integration tests compare against direct framework calls on fixed, small inputs.
- Scientific tests compare H2/LiH results with classical references using justified tolerances.
- Interchange tests verify operator coefficients, orbital/qubit ordering, units and offsets.
- Sampling tests record seeds and account for uncertainty; repeated runs need not be identical.
- Comparison tests distinguish controlled settings from each framework's chosen defaults.
- CLI tests exercise input validation, resolved input output and actionable errors.
- Optional dependency tests cover missing packages and unsupported capabilities.

Use `python -m pytest` for the local suite and `python -m pytest -m integration`
for integration tests in environments with the required dependencies. Default tests
must not contact hardware or paid services. Hardware runs require explicit user action.

The suite exercises aliases, validation, native mapping, molecular inputs and offline
archives. Simulation tests cover H2/LiH reference energies, exact Aer/statevector
agreement, ADAPT-VQE, SQD reference and noisy-sampling paths, active-space offsets,
synthetic gate/readout noise, seed replay and per-evaluation transpilation. Runtime
job/session tests use fakes and make no service connection.
Integration tests skip without their SDK dependencies. Use `-m 'not integration'`
to select the framework-independent tests.
Numerical assertions take priority over an arbitrary coverage percentage.
