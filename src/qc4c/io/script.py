"""Export the local Qiskit implementation as an independent Python program."""

from __future__ import annotations

import ast
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from pprint import pformat

# Export the functions actually called by solve(), rather than maintaining a second
# scientific implementation in a script template. Selection fails if code is renamed.
_SECTIONS = (
    ("chemistry/molecule.py", ("Molecule",)),
    (
        "mapping/mapper.py",
        ("Particles", "Tapering", "_ALIASES", "_BENCHMARK_PRESETS", "validate_particles", "Mapper"),
    ),
    (
        "execution/backend.py",
        (
            "NOISE_STRENGTHS",
            "NOISE_TYPES",
            "SIMULATOR_METHODS",
            "TRANSPILATION_MODES",
            "TRANSPILATION_POLICIES",
            "EXECUTION_MODES",
            "Backend",
        ),
    ),
    ("methods/vqe.py", ("VQE",)),
    ("io/archive.py", ("_native_value", "plain_data", "write_archive")),
    ("results/record.py", ("timestamp", "environment", "new_run", "_timing")),
    ("adapters/qiskit/chemistry.py", ("prepare_problem",)),
    ("adapters/qiskit/mapping.py", ("build_mapper",)),
    ("adapters/qiskit/simulation.py", ("noise_model", "Evaluator")),
    ("adapters/qiskit/runtime.py", ("_runtime_classes", "RuntimeEvaluator")),
    (
        "adapters/qiskit/reference.py",
        ("EXACT_REFERENCE_MAX_QUBITS", "exact_reference"),
    ),
    ("adapters/qiskit/vqe.py", ("solve", "_qasm", "_selection")),
)


def _section(relative: str, names: tuple[str, ...]) -> str:
    """Copy explicit definitions plus their external/standard-library imports."""
    source = files("qc4c").joinpath(relative).read_text(encoding="utf-8")
    module = ast.parse(source)
    selected = []
    found = set()
    for node in module.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and (
                node.module == "__future__" or (node.module or "").startswith("qc4c")
            ):
                continue
            selected.append(ast.get_source_segment(source, node))
            continue
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
        elif isinstance(node, ast.AnnAssign):
            name = getattr(node.target, "id", None)
        if name not in names:
            continue
        found.add(name)
        if name == "Mapper":
            # This is only a QC4C convenience method; native construction uses
            # build_mapper directly, exactly as the execution implementation does.
            node.body = [
                entry for entry in node.body if getattr(entry, "name", None) != "to_qiskit"
            ]
            selected.append(ast.unparse(node))
        else:
            # get_source_segment excludes class decorators.
            start = (
                node.decorator_list[0].lineno - 1 if getattr(node, "decorator_list", []) else None
            )
            if start is not None:
                selected.append("\n".join(source.splitlines()[start : node.end_lineno]))
            else:
                selected.append(ast.get_source_segment(source, node))
    if found != set(names):
        raise RuntimeError(
            f"Native exporter definitions changed in {relative}: {set(names) - found}"
        )
    return f"# Source implementation: {relative}\n" + "\n\n".join(selected)


def qiskit_script(configuration: dict) -> str:
    """Render a native local program without executing chemistry or importing SDKs.

    The script embeds geometry and explicit requested defaults. Problem-dependent
    choices are resolved by the same functions when it executes. Seed policies
    retain their meaning; fresh randomness is not frozen or replayed by export.
    """
    versions = {}
    for package in (
        "qiskit",
        "qiskit-nature",
        "qiskit-algorithms",
        "qiskit-aer",
        "pyscf",
        "numpy",
        "scipy",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    header = (
        '#!/usr/bin/env python3\n"""Native local molecular VQE exported by QC4C.\n\n'
        "Run: python experiment.py --output results.json\n"
        "Requires PySCF, Qiskit Nature, Qiskit, NumPy and SciPy; Aer for aer runs.\n"
        "No QC4C installation is required. Export does not execute a calculation.\n"
        "This is a fresh solve of the embedded configuration, not a replay of a previous run.\n"
        '"""\nfrom __future__ import annotations\n\nimport json\n\n'
        f"CONFIGURATION = {pformat(configuration, width=88, sort_dicts=False)}\n"
        f"EXPORT_ENVIRONMENT = {versions!r}\n\n"
    )
    main = '''
def main():
    """Execute the embedded settings and save a portable record, including failures."""
    import argparse
    import warnings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new output file.")
    for package, expected in EXPORT_ENVIRONMENT.items():
        if expected is not None:
            try:
                actual = version(package)
            except PackageNotFoundError:
                actual = None
            if actual != expected:
                warnings.warn(f"{package}: exported with {expected}, running with {actual}")

    settings = CONFIGURATION
    molecule_settings = dict(settings["molecule"])
    molecule_settings["atoms"] = tuple(tuple(atom) for atom in molecule_settings["atoms"])
    molecule = Molecule(**molecule_settings)
    mapper_settings = dict(settings["mapper"])
    if isinstance(mapper_settings["particles"], list):
        mapper_settings["particles"] = tuple(mapper_settings["particles"])
    mapping = Mapper(**mapper_settings)
    backend = Backend(**settings["backend"])
    method_settings = dict(settings["method"])
    method_settings.pop("kind", None)
    method = VQE(**method_settings)
    record = new_run(settings)
    try:
        solve(molecule, mapping, backend, method, record)
        record["status"] = "completed"
    except BaseException as error:
        record["status"] = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        record["finished_at"] = timestamp()
        write_archive(args.output, {
            "schema_version": 1, "kind": "qc4c.molecular_experiment",
            "saved_at": timestamp(), "configuration": settings, "runs": [record],
        })
    print(json.dumps(record["results"], ensure_ascii=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
'''
    script = header + "\n\n".join(_section(*section) for section in _SECTIONS) + "\n" + main
    compile(script, "<qc4c-native-export>", "exec")
    return script


def export_qiskit_script(path: str | Path, configuration: dict, *, overwrite: bool = False) -> Path:
    """Write a standalone UTF-8 native script, protecting existing files by default."""
    script = qiskit_script(configuration)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(script)
    return destination
