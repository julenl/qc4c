"""Loss-minimizing canonical output format."""

from qc4c.translation.model import JobRecord


class UniversalFormat:
    """Export the canonical record without restructuring or duplication."""

    name = "universal"

    def export(self, record: JobRecord) -> dict:
        return record.to_dict()
