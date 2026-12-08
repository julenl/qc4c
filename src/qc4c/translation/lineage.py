"""Small provenance graph for driver-generated, imported and manual programs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkflowLineage:
    """Build an ordered, serializable derivation graph.

    Nodes describe artifacts or transformations. Edges are explicit so future
    workflows can branch or combine framework outputs rather than assuming a single
    chemistry pipeline.
    """

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, str]] = field(default_factory=list)

    def add(
        self,
        kind: str,
        *,
        name: str | None = None,
        framework: str | None = None,
        origin: str | None = None,
        details: dict[str, Any] | None = None,
        parents: tuple[str, ...] = (),
        node_id: str | None = None,
    ) -> str:
        """Add a stage and return its stable local identifier."""
        if not isinstance(kind, str) or not kind:
            raise ValueError("A lineage node requires a nonempty kind.")
        identifier = node_id or f"stage-{len(self.nodes) + 1}"
        if any(node["id"] == identifier for node in self.nodes):
            raise ValueError(f"Duplicate lineage node id: {identifier}")
        known = {node["id"] for node in self.nodes}
        if missing := set(parents) - known:
            raise ValueError(f"Unknown lineage parents: {sorted(missing)}")
        self.nodes.append(
            {
                "id": identifier,
                "kind": kind,
                "name": name,
                "framework": framework,
                "origin": origin,
                "details": details or {},
            }
        )
        self.edges.extend({"from": parent, "to": identifier} for parent in parents)
        return identifier

    @classmethod
    def manual_circuit(cls, *, framework: str, name: str | None = None) -> WorkflowLineage:
        """Create lineage for a circuit constructed directly by a user."""
        result = cls()
        result.add("circuit", name=name, framework=framework, origin="manual")
        return result

    @classmethod
    def driver_generated(
        cls,
        *,
        driver: str,
        framework: str,
        molecule: dict[str, Any] | None = None,
    ) -> WorkflowLineage:
        """Create the common molecule -> driver -> problem -> circuit skeleton."""
        result = cls()
        molecular = result.add("molecular_input", origin="user", details=molecule)
        driver_node = result.add(
            "chemistry_driver", name=driver, framework=framework, parents=(molecular,)
        )
        problem = result.add("electronic_problem", framework=framework, parents=(driver_node,))
        result.add("circuit", framework=framework, origin="generated", parents=(problem,))
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return a plain graph with no native objects."""
        return {"nodes": list(self.nodes), "edges": list(self.edges)}
