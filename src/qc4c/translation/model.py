"""Framework-neutral schema for retained quantum jobs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from qc4c.results.record import timestamp

SCHEMA_VERSION = 1
RECORD_KIND = "qc4c.quantum_job"


@dataclass(frozen=True)
class TranslationContext:
    """User-supplied meaning that cannot reliably be inferred from a native job.

    The context deliberately separates scientific intent, program artifacts and
    lineage. A queued job commonly knows its circuit but not whether that circuit
    came from a chemistry driver, a mapper, an imported file or handwritten gates.
    """

    lineage: dict[str, Any] = field(default_factory=dict)
    scientific: dict[str, Any] = field(default_factory=dict)
    program: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass
class JobRecord:
    """Canonical portable representation of one native execution job."""

    identity: dict[str, Any]
    lifecycle: dict[str, Any]
    execution: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)
    lineage: dict[str, Any] = field(default_factory=dict)
    scientific: dict[str, Any] = field(default_factory=dict)
    program: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    native: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    capture: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)
    record_id: str = field(default_factory=lambda: str(uuid4()))
    captured_at: str = field(default_factory=timestamp)
    schema_version: int = SCHEMA_VERSION
    kind: str = RECORD_KIND

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION or self.kind != RECORD_KIND:
            raise ValueError("Unsupported quantum-job record schema.")
        sections = (
            "identity",
            "lifecycle",
            "execution",
            "artifacts",
            "lineage",
            "scientific",
            "program",
            "results",
            "native",
            "environment",
            "capture",
            "annotations",
        )
        if any(not isinstance(getattr(self, name), dict) for name in sections):
            raise TypeError("Every job-record section must be a dictionary.")
        required = ("framework", "native_type")
        if any(not self.identity.get(key) for key in required):
            raise ValueError("Job identity requires framework and native_type.")
        status = self.lifecycle.get("status")
        if status not in {
            "initializing",
            "queued",
            "validating",
            "running",
            "completed",
            "cancelled",
            "failed",
            "unknown",
        }:
            raise ValueError(f"Unknown canonical lifecycle status: {status!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-oriented field layout."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> JobRecord:
        """Validate and restore a canonical record without importing an SDK."""
        if not isinstance(value, dict):
            raise TypeError("A job record must be a dictionary.")
        fields = {
            "identity",
            "lifecycle",
            "execution",
            "artifacts",
            "lineage",
            "scientific",
            "program",
            "results",
            "native",
            "environment",
            "capture",
            "annotations",
            "record_id",
            "captured_at",
            "schema_version",
            "kind",
        }
        unknown = set(value) - fields
        if unknown:
            raise ValueError(f"Unknown job-record fields: {sorted(unknown)}")
        return cls(**value)
