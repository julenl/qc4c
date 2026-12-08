"""Framework-neutral entry points for translating live or retrieved jobs."""

from __future__ import annotations

from typing import Any

from qc4c.translation.lineage import WorkflowLineage
from qc4c.translation.model import JobRecord, TranslationContext
from qc4c.translation.registry import TranslationRegistry, default_registry


def translate_job(
    job: Any,
    *,
    framework: str | None = None,
    context: TranslationContext | None = None,
    lineage: WorkflowLineage | dict | None = None,
    result: Any = None,
    include_result: bool = False,
    capture_backend: str = "summary",
    output: str = "record",
    registry: TranslationRegistry | None = None,
    source: str = "live",
) -> JobRecord | dict:
    """Translate without submitting, cancelling or implicitly waiting for a job.

    ``include_result=True`` is the only mode allowed to call ``job.result()`` and
    may block. Passing an already obtained ``result`` never calls that method.
    """
    if job is None:
        raise TypeError("job must be a native job object.")
    selected = registry or default_registry()
    translator = selected.translator(framework) if framework else selected.detect(job)
    if context is not None and lineage is not None:
        raise ValueError("Supply lineage inside TranslationContext or as lineage, not both.")
    if context is None:
        graph = lineage.to_dict() if isinstance(lineage, WorkflowLineage) else lineage or {}
        context = TranslationContext(lineage=graph)
    record = translator.translate(
        job,
        context=context,
        result=result,
        include_result=include_result,
        capture_backend=capture_backend,
        source=source,
    )
    return record if output == "record" else selected.formatter(output).export(record)


def retrieve_job(
    job_id: str,
    *,
    service: Any,
    framework: str = "qiskit",
    **settings,
) -> JobRecord | dict:
    """Retrieve through an explicitly supplied service, then translate the job.

    QC4C never creates a provider service or discovers account credentials here.
    """
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("job_id must be a nonempty string.")
    if service is None or not callable(getattr(service, "job", None)):
        raise TypeError("service must provide job(job_id).")
    job = service.job(job_id)
    return translate_job(job, framework=framework, source="retrieved", **settings)
