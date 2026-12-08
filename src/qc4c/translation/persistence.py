"""ASCII persistence for canonical quantum-job records and format projections."""

from pathlib import Path
from typing import Any

from qc4c.io.archive import write_archive
from qc4c.translation.model import JobRecord
from qc4c.translation.registry import TranslationRegistry, default_registry


def save_job_record(
    record: JobRecord,
    path: str | Path,
    *,
    output: str = "universal",
    overwrite: bool = False,
    registry: TranslationRegistry | None = None,
) -> Path:
    """Save a canonical record or registered compatibility projection."""
    if not isinstance(record, JobRecord):
        raise TypeError("save_job_record requires a JobRecord.")
    formatter = (registry or default_registry()).formatter(output)
    return write_archive(path, formatter.export(record), overwrite=overwrite)


def load_job_record(path: str | Path) -> JobRecord:
    """Load only the loss-minimizing universal format, without an SDK import."""
    import json

    value: Any = json.loads(Path(path).read_text(encoding="ascii"))
    return JobRecord.from_dict(value)
