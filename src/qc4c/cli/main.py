"""Minimal command-line entry point."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Show available functionality without launching calculations."""
    parser = argparse.ArgumentParser(
        prog="qc4c",
        description="Quantum Computing for Chemistry: molecular electronic-structure experiments.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('qc4c')}")
    commands = parser.add_subparsers(dest="command")
    solve = commands.add_parser("solve", help="Run a molecular calculation from JSON")
    solve.add_argument("input", type=Path, help="JSON configuration file")
    solve.add_argument("--output", type=Path, required=True, help="New ASCII JSON archive")
    resources = commands.add_parser(
        "resources", help="Show remaining IBM quotas and current backend queues"
    )
    resources.add_argument(
        "--account", action="append", default=None, help="Saved account profile (repeatable)"
    )
    resources.add_argument(
        "--backend", action="append", default=None, help="Backend name filter (repeatable)"
    )
    resources.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    diagnostic = commands.add_parser(
        "diagnostic", help="Validate, replay, submit or collect a frozen campaign"
    )
    diagnostic.add_argument(
        "action", choices=("validate", "replay", "submit", "submit-next", "collect")
    )
    diagnostic.add_argument("plan", type=Path, help="Campaign JSON plan")
    diagnostic.add_argument("--destination", type=Path, help="New run directory for replay")
    qst = commands.add_parser("qst", help="Verify the ErrorBudgetQC QST acquisition profile")
    qst.add_argument("action", choices=("verify",))
    qst.add_argument("run", type=Path, help="QST acquisition directory")
    qst.add_argument(
        "--options", type=Path, help="Study-plan YAML/JSON for exact Runtime-option comparison"
    )
    qst.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)
    if args.command == "solve":
        from qc4c import MolecularExperiment

        if args.output.exists():
            parser.error("Output already exists; choose a new archive path.")
        try:
            configuration = json.loads(args.input.read_text(encoding="utf-8"))
            if not isinstance(configuration, dict):
                raise ValueError("Configuration must be a JSON object.")
            # Resolve external geometry references relative to the input file.
            molecular = configuration.get("molecule")
            if molecular is None:
                molecular = configuration
            if not isinstance(molecular, dict):
                raise ValueError("The molecule setting must be a JSON object or null.")
            geometry = molecular.get("geometry")
            if isinstance(geometry, str) and geometry.lower().endswith(".xyz"):
                molecular["geometry"] = str(args.input.parent / geometry)
            experiment = MolecularExperiment.from_dict(configuration)
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
        try:
            record = experiment.solve()
        except Exception:
            experiment.save(args.output)
            raise
        experiment.save(args.output)
        print(json.dumps(record["results"], ensure_ascii=True, allow_nan=False, indent=2))
        return 0
    if args.command == "resources":
        from qc4c import inspect_ibm_resources

        try:
            report = inspect_ibm_resources(args.account, args.backend)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))
        else:
            _print_resources(report)
        return 0
    if args.command == "diagnostic":
        from qc4c.adapters.qiskit.fixed_diagnostics import (
            prepare_diagnostic_replay,
            run_diagnostic_plan,
            validate_diagnostic_plan,
        )

        try:
            if (args.action == "replay") != (args.destination is not None):
                raise ValueError("--destination is required for replay and only applies to replay")
            if args.action == "validate":
                plan = validate_diagnostic_plan(args.plan)
                entries = plan["cases"] if plan["schema_version"] == 1 else plan["jobs"]
                print(
                    f"Valid {plan['kind']} plan: {len(entries)} jobs, "
                    f"{plan['budget_seconds']} s maximum budget"
                )
            elif args.action == "replay":
                print(prepare_diagnostic_replay(args.plan, args.destination))
            else:
                for job_id in run_diagnostic_plan(args.plan, args.action):
                    print(job_id)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        return 0
    if args.command == "qst":
        from qc4c.adapters.qiskit.error_budget_qst import verify_qst_revision_run

        try:
            base_options = _load_qst_options(args.options) if args.options else None
            report = verify_qst_revision_run(args.run, base_options=base_options)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))
        else:
            print(
                f"Verified {report['jobs']} jobs, {report['completed_jobs']} completed, "
                f"{report['billed_qpu_seconds']:g}/{report['cap_billed_seconds']:g} billed seconds"
            )
            print(f"Recombined partitioned PUBs: {len(report['recombined_partition_results'])}")
        return 0
    parser.print_help()
    return 0


def _duration(seconds) -> str:
    if seconds is None:
        return "unknown"
    return f"{float(seconds) / 60:.1f} min"


def _load_qst_options(path: Path) -> dict:
    """Read the Runtime option section from a JSON or YAML study plan."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("YAML option files require `pip install qc4c[mybm]`") from error
        value = yaml.safe_load(text)
    options = value.get("options", value) if isinstance(value, dict) else None
    if not isinstance(options, dict):
        raise ValueError("Options file must contain an object or an options object")
    return options


def _print_resources(report: dict) -> None:
    """Render the compact human view used by the resources CLI."""
    print(f"Observed {report['observed_at_utc']}")
    for account in report["accounts"]:
        usage = account["usage"]
        print(
            f"\n{account['profile']}: {_duration(usage.get('usage_remaining_seconds'))} remaining "
            f"of {_duration(usage.get('usage_limit_seconds'))}"
        )
        if not account["backends"]:
            print("  No matching backends")
        for backend in account["backends"]:
            availability = "available" if backend["operational"] else backend["status"]
            print(
                f"  {backend['name']:<24} {availability:<16} "
                f"queue {backend['pending_jobs']:>4}  qubits {backend['num_qubits']}"
            )
