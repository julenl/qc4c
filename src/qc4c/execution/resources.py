"""Read-only IBM account quota and backend queue inspection."""

from __future__ import annotations

from datetime import UTC, datetime


def inspect_ibm_resources(
    accounts: tuple[str, ...] | list[str] | None = None,
    backends: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """Return remaining account usage and current backend queues without submitting jobs."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    saved = QiskitRuntimeService.saved_accounts()
    selected = list(accounts) if accounts else sorted(saved)
    unknown = sorted(set(selected) - set(saved))
    if unknown:
        raise ValueError(f"Unknown saved IBM account profile(s): {', '.join(unknown)}")
    backend_filter = set(backends or ())
    report = {
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "read_only": True,
        "accounts": [],
    }
    for name in selected:
        service = QiskitRuntimeService(name=name)
        usage = service.usage()
        instances = [
            {key: item.get(key) for key in ("name", "plan", "region") if item.get(key) is not None}
            for item in service.instances()
        ]
        rows = []
        for backend in service.backends(use_fractional_gates=False):
            if backend_filter and backend.name not in backend_filter:
                continue
            status = backend.status()
            rows.append(
                {
                    "name": backend.name,
                    "num_qubits": backend.num_qubits,
                    "operational": bool(status.operational),
                    "pending_jobs": int(status.pending_jobs),
                    "status": status.status_msg,
                }
            )
        rows.sort(key=lambda row: (not row["operational"], row["pending_jobs"], row["name"]))
        report["accounts"].append(
            {
                "profile": name,
                "instances": instances,
                "usage": {
                    key: usage.get(key)
                    for key in (
                        "usage_consumed_seconds",
                        "usage_remaining_seconds",
                        "usage_limit_seconds",
                        "usage_consumed_ru",
                        "usage_remaining_ru",
                        "usage_limit_ru",
                    )
                    if usage.get(key) is not None
                },
                "backends": rows,
            }
        )
    return report
