"""Conservative plain-data conversion with redaction and an explicit loss ledger."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

_SENSITIVE = ("password", "passwd", "secret", "token", "api_key", "apikey", "credential")


class PortableEncoder:
    """Encode structural data without traversing arbitrary object attributes."""

    def __init__(self, *, max_depth: int = 16, max_items: int = 100000) -> None:
        self.max_depth = max_depth
        self.max_items = max_items
        self.issues: list[dict[str, str]] = []
        self._items = 0

    def encode(self, value: Any, *, path: str = "$", depth: int = 0) -> Any:
        """Return strict JSON-compatible data and record every lossy fallback."""
        if depth > self.max_depth:
            return self._loss(path, value, "maximum depth exceeded")
        self._items += 1
        if self._items > self.max_items:
            return self._loss(path, value, "maximum item count exceeded")
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return self._loss(path, value, "non-finite float")
            return value
        if isinstance(value, complex):
            return {"$type": "complex", "real": value.real, "imag": value.imag}
        if isinstance(value, Enum):
            return self.encode(value.value, path=path, depth=depth + 1)
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if type(value).__module__.startswith("numpy"):
            converted = value.tolist() if hasattr(value, "tolist") else value.item()
            return self.encode(converted, path=path, depth=depth + 1)
        if is_dataclass(value) and not isinstance(value, type):
            return self.encode(asdict(value), path=path, depth=depth + 1)
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                name = str(key)
                child = f"{path}.{name}"
                if any(marker in name.lower() for marker in _SENSITIVE):
                    result[name] = {"$redacted": True}
                    self.issues.append({"path": child, "reason": "sensitive field redacted"})
                else:
                    result[name] = self.encode(item, path=child, depth=depth + 1)
            return result
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [
                self.encode(item, path=f"{path}[{index}]", depth=depth + 1)
                for index, item in enumerate(value)
            ]
        if isinstance(value, (bytes, bytearray)):
            return self._loss(path, value, "binary value requires a provider encoder")
        return self._loss(path, value, "unsupported native object")

    def _loss(self, path: str, value: Any, reason: str) -> dict[str, Any]:
        native_type = f"{type(value).__module__}.{type(value).__qualname__}"
        self.issues.append({"path": path, "reason": reason, "native_type": native_type})
        return {"$unavailable": reason, "$native_type": native_type}
