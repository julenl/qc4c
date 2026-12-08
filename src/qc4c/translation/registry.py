"""Explicit translator and output-format registration."""

from __future__ import annotations

from typing import Any, Protocol

from qc4c.translation.model import JobRecord, TranslationContext


class JobTranslator(Protocol):
    """Contract implemented by framework-specific native-job adapters."""

    name: str

    def accepts(self, job: Any) -> bool: ...

    def translate(
        self,
        job: Any,
        *,
        context: TranslationContext,
        result: Any = None,
        include_result: bool = False,
        capture_backend: str = "summary",
        source: str = "live",
    ) -> JobRecord: ...


class RecordFormat(Protocol):
    """Contract for projections of the canonical record."""

    name: str

    def export(self, record: JobRecord) -> dict[str, Any]: ...


class TranslationRegistry:
    """Registry with collision checks and deterministic auto-detection order."""

    def __init__(self) -> None:
        self._translators: dict[str, JobTranslator] = {}
        self._formats: dict[str, RecordFormat] = {}

    def register_translator(self, translator: JobTranslator) -> None:
        self._register(self._translators, translator.name, translator)

    def register_format(self, formatter: RecordFormat) -> None:
        self._register(self._formats, formatter.name, formatter)

    @staticmethod
    def _register(collection: dict, name: str, value: Any) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Plugin names must be nonempty strings.")
        if name in collection:
            raise ValueError(f"Plugin already registered: {name}")
        collection[name] = value

    def translator(self, name: str) -> JobTranslator:
        try:
            return self._translators[name]
        except KeyError:
            raise ValueError(
                f"Unknown job translator {name!r}; available: {sorted(self._translators)}"
            ) from None

    def detect(self, job: Any) -> JobTranslator:
        for translator in self._translators.values():
            if translator.accepts(job):
                return translator
        native = f"{type(job).__module__}.{type(job).__qualname__}"
        raise ValueError(f"No registered translator accepts {native}.")

    def formatter(self, name: str) -> RecordFormat:
        try:
            return self._formats[name]
        except KeyError:
            raise ValueError(
                f"Unknown record format {name!r}; available: {sorted(self._formats)}"
            ) from None


_DEFAULT: TranslationRegistry | None = None


def default_registry() -> TranslationRegistry:
    """Return built-ins, importing Qiskit only when its adapter is instantiated."""
    global _DEFAULT
    if _DEFAULT is None:
        from qc4c.adapters.qiskit.job_translation import QiskitJobTranslator
        from qc4c.translation.formats.mybm import MyBMFormat
        from qc4c.translation.formats.mybm_legacy import MyBMLegacyFormat
        from qc4c.translation.formats.universal import UniversalFormat

        registry = TranslationRegistry()
        registry.register_translator(QiskitJobTranslator())
        registry.register_format(UniversalFormat())
        registry.register_format(MyBMFormat())
        registry.register_format(MyBMLegacyFormat())
        _DEFAULT = registry
    return _DEFAULT
