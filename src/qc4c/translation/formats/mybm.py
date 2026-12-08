"""Compatibility projection resembling the BeyondH2 MyBM schema version 2."""

from qc4c.translation.model import JobRecord


class MyBMFormat:
    """Project universal job data into MyBM's five top-level research sections.

    This view is intentionally lossy. The canonical archive remains the source of
    truth; a compact compatibility note identifies omitted native information.
    """

    name = "mybm-v2"

    def export(self, record: JobRecord) -> dict:
        native_result = record.results.get("standardized", {})
        execution = record.execution
        target = execution.get("target", {})
        lifecycle = record.lifecycle
        return {
            "schema_version": 2,
            "system": {
                **record.scientific,
                "lineage": record.lineage,
                "source_framework": record.identity.get("framework"),
                "native_job_id": record.identity.get("native_job_id"),
            },
            "transpilation": record.program.get("transpilation", {}),
            "backend_snapshot": target,
            "execution": {
                "requested": execution.get("options", {}),
                "selected": {
                    "backend": target.get("name"),
                    "provider": record.identity.get("provider"),
                    "primitive": execution.get("primitive"),
                },
                "observed": {
                    "status": lifecycle.get("status"),
                    "submitted_at": lifecycle.get("submitted_at"),
                    "completed_at": lifecycle.get("completed_at"),
                    "queue_position": lifecycle.get("queue_position"),
                    "usage": execution.get("usage"),
                },
            },
            "result": {
                "energy": native_result.get("energy"),
                "status": lifecycle.get("status"),
                "error": lifecycle.get("error"),
                "optimizer_result": native_result.get("optimizer_result", {}),
                "theta_best": native_result.get("theta_best"),
                "theta_final": native_result.get("theta_final"),
                "best_energy": native_result.get("best_energy"),
                "final_energy": native_result.get("final_energy"),
            },
            "_qc4c_translation": {
                "record_id": record.record_id,
                "canonical_schema": record.kind,
                "lossy_projection": True,
                "canonical_native_snapshot_omitted": True,
                "canonical_artifacts_omitted": True,
                "capture_issues": record.capture.get("issues", []),
            },
        }
