# Changelog

## 0.2.2

- Add Apache-2.0 licensing, the EQeS funding acknowledgement, and software citation metadata.
- Exclude private artwork from the release archives.
- Report invalid molecule and method settings as command-line input errors.
- Keep routine GitLab CI to lint and framework-independent tests; build on version tags.
- Remove unused package placeholders and make the MyBM comparison checkout configurable.
- Close Runtime sessions when a VQE evaluation fails.
- Add an offline command to prepare a fresh run from a frozen diagnostic plan.

## 0.2.1 (2026-11-30)

- Add an exact ErrorBudgetQC QST compatibility profile for the seeded job order,
  Runtime options, Clifford controls, readout controls, and payload-recovery QWC
  partitions.
- Add independent verification and recombination of completed QST revision runs.
- Add schema-v2 multi-PUB Estimator/Sampler diagnostic plans and `submit-next`.

## 0.2.0 (2026-11-30)

- Add reproducible fixed-parameter IBM Runtime diagnostic campaigns with
  validation, standalone submission, collection, restart reconciliation, and
  execution-time budget guards.
- Add exact QWC observable partitioning, deterministic Clifford controls, and
  independent-estimate recombination.
- Add guarded full-CI references for small active spaces.
- Add `qc4c resources` for read-only IBM quota and backend queue inspection.
- Expand benchmark campaign matrices, persistence, and hardware safety checks.

