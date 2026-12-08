# IBM Sampler plans

Import `run_sampler_plan` from `qc4c.adapters.qiskit.sampler_jobs`. Call it with a JSON plan path and the action `"submit"` or `"collect"`. Each row has an ISA QPY path (`isa`), archive directory (`destination`), path-to-digest mapping (`sha256`), and a `request` containing the saved account alias, backend, shots, layout in output-bit order, ISA digest (`isa_sha256`) and resolved Sampler options. Use exactly one unique environment job tag per row. Paths are relative to the plan. Use local trusted plans and previously reviewed circuits measuring one register named meas.

Submission returns existing receipts on restart. If interrupted before the receipt was saved, QC4C looks up the unique tag and stops on ambiguity. Collection retrieves the original job, writes packed uint8 shots in acquisition order, counts, result metadata and usage metrics, and records terminal status. Both actions use the saved provider credentials. Reading the resulting archives works offline.

For accounts with several Runtime instances, set `request.instance_name` to the exact IBM instance name. QC4C resolves it uniquely and scopes backend selection and tag lookup to that instance.
