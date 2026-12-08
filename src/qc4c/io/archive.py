"""Atomic, ASCII JSON persistence for offline experiment records."""

import json
import os
import tempfile
from pathlib import Path


def _native_value(value):
    """Encode numerical SDK payloads without serializing live object graphs."""
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if type(value).__module__.startswith("numpy"):
        return value.tolist() if hasattr(value, "tolist") else value.item()
    raise TypeError(f"Unsupported archive value: {type(value).__name__}")


def plain_data(value):
    """Normalize a selective numerical payload into strict JSON-compatible values."""
    return json.loads(json.dumps(value, default=_native_value, allow_nan=False))


def write_archive(path: str | Path, record: dict, *, overwrite: bool = False) -> Path:
    """Save a complete plain-data record; protect existing archives by default."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation prevents accidental overwrites by concurrent writers.
    if not overwrite:
        with destination.open("x", encoding="ascii"):
            pass
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                record, stream, ensure_ascii=True, allow_nan=False, indent=2, default=_native_value
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if not overwrite:
            destination.unlink(missing_ok=True)
        raise
    return destination


def read_archive(path: str | Path) -> dict:
    """Load the supported schema without recreating native framework objects."""
    record = json.loads(Path(path).read_text(encoding="ascii"))
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("Unsupported QC4C archive schema; expected schema_version=1.")
    if record.get("kind") != "qc4c.molecular_experiment":
        raise ValueError("Not a QC4C molecular experiment archive.")
    return record
