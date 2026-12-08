# Examples

`h2.json` runs the exact default H2/STO-3G workflow. `h2_noisy.json` uses Aer with
finite shots, mild synthetic noise and a reproducible seed sequence. Execute using
`qc4c solve examples/h2.json --output results/h2.json` from the project root.

The noisy example inherits the default H2 chemistry; it does not represent calibrated
hardware. Integration tests exercise both input files. Add further scientific examples
with documented energy conventions and reference tolerances.
