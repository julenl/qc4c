# MyBM and QC4C comparison on Aer

This area compares the calculation core used by `BeyondH2/myBM.py` with QC4C under
one controlled H2/STO-3G workflow. It never creates an IBM service and never reads
credentials. MyBM's backend factory is replaced before constructing `MyExp`, and
both sides receive independently constructed local Aer backends.

Two cases are run:

- `noiseless`: Aer statevector backend plus Estimator V2 precision noise.
- `noisy`: Aer automatic method with the same depolarizing model on both sides
  (`p1=0.003`, `p2=0.02`).

Both use PT mapping, UCC doubles, Hartree-Fock initialization, COBYLA, level-zero
backend-target transpilation, nominal shots mapped to `1/sqrt(shots)`, and explicit
simulator/transpiler/optimizer seeds. The comparison checks requested options,
resolved chemistry, mapped Hamiltonian, compiled circuit, noise model, every
objective value, optimizer result, and output structure.

Run from the QC4C root:

```bash
python -m pip install -e '.[simulation,mybm]'
python validation/mybm_aer/compare.py \
  --mybm-root /path/to/BeyondH2 \
  --output validation/mybm_aer/results

export QC4C_MYBM_ROOT=/path/to/BeyondH2
python -m pytest validation/mybm_aer/test_equivalence.py -q
```

The generated `report.json` is the machine-readable verdict. `mybm-*.json` and
`qc4c-*.json` preserve each native output for inspection. These are compatibility
evidence for the installed dependency versions, not a claim that arbitrary versions
or IBM hardware are identical.
