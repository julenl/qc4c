"""Portable raw SQD count archives for repeated offline analysis."""

import json
from pathlib import Path


def save_counts(path: str | Path, counts: dict[str, int], metadata: dict) -> None:
    """Store measured bitstrings and their provenance as readable JSON."""
    if not counts or any(not isinstance(v, int) or v < 1 for v in counts.values()):
        raise ValueError("counts must contain positive integer frequencies")
    if len({len(key) for key in counts}) != 1 or any(set(key) - {"0", "1"} for key in counts):
        raise ValueError("counts keys must be equal-width binary strings")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "qc4c-sqd-counts-v1",
        "num_bits": len(next(iter(counts))),
        "shots": sum(counts.values()),
        "counts": counts,
        "metadata": metadata,
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(target)


def load_counts(path: str | Path) -> tuple[dict[str, int], dict]:
    """Load an archive, validating its raw counts and shot total."""
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != "qc4c-sqd-counts-v1":
        raise ValueError("unsupported SQD sample archive")
    counts = payload["counts"]
    if (
        not counts
        or any(not isinstance(v, int) or v < 1 for v in counts.values())
        or any(len(k) != payload["num_bits"] or set(k) - {"0", "1"} for k in counts)
        or sum(counts.values()) != payload["shots"]
    ):
        raise ValueError("invalid SQD sample counts")
    return counts, payload["metadata"]
