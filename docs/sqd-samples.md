# SQD sample archives

`qc4c.io.sqd_samples.save_counts(path, counts, metadata)` writes raw measured
bitstring frequencies to JSON. `load_counts(path)` returns counts and metadata
for unlimited offline replay. The loader checks archive format, bit width and
shot totals. The caller should include geometry, basis, active space, orbital
ordering, circuit, backend, job ID, calibration metadata, software versions and
QC4C commit in metadata. No provider credentials are needed to load an archive.

These functions preserve samples; the caller still controls the Hamiltonian and
diagonalization. `qiskit.primitives.BitArray.from_counts(counts, num_bits=...)`
reconstructs a Qiskit sample array for `qiskit-addon-sqd`.
