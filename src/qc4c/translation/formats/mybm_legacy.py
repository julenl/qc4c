"""Projection matching the original CODEX-H2BM Properties/Results layout."""

from qc4c.translation.model import JobRecord


class MyBMLegacyFormat:
    """Emit the compact historical two-section schema for old analysis scripts."""

    name = "mybm-legacy"

    def export(self, record: JobRecord) -> dict:
        options = record.execution.get("options", {})
        standard = record.results.get("standardized", {})
        algorithm = record.scientific.get("algorithm", {})
        mapping = record.scientific.get("mapping", {})
        target = record.execution.get("target", {})
        properties = {
            "seed": options.get("seed"),
            "shots": options.get("shots"),
            "resilience": options.get("resilience_level"),
            "runtime": record.identity.get("provider") == "ibm-quantum",
            "mapper_key": mapping.get("key"),
            "optimizer_str": algorithm.get("optimizer"),
            "maxiter": algorithm.get("maxiter"),
            "exp_ts_str": record.lifecycle.get("submitted_at") or record.captured_at,
        }
        if properties["runtime"]:
            properties["backend"] = target.get("name")
            configuration = target.get("configuration", {})
            processor = configuration.get("processor_type", {})
            properties["proc_family"] = processor.get("family")
            properties["proc_rev"] = processor.get("revision")
        results = {
            "Energy": standard.get("energy"),
            "CostFunc": standard.get("cost_function_history", {}),
        }
        if session_id := record.identity.get("session_id"):
            results["SessionID"] = session_id
        if job_id := record.identity.get("native_job_id"):
            results["JobIDs"] = [job_id]
        return {"Properties": properties, "Results": results}
