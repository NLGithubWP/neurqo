"""Shared transformations for DB-supplied optimization state."""

from __future__ import annotations

from typing import Any, Optional


def mark_compact_join_children(
    node_type: str, raw_children: list, normalized_children: list
) -> None:
    """Mark known roles; compact kernel JSON writes lefttree before righttree."""
    if (
        node_type in {"Hash Join", "Nested Loop", "Merge Join"}
        and len(raw_children) == 2
        and all(isinstance(child, dict) and "node" in child for child in raw_children)
    ):
        for child, role in zip(normalized_children, ("Outer", "Inner")):
            child["Parent Relationship"] = role


# Variants whose Dec/Sched states see the live sizes of materialized temp tables.
TEMP_RELATION_SIZE_VARIANTS = frozenset({"batched_feedback"})


def temp_relation_plan(state: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Live sizes of the temp tables earlier split rounds materialized.

    Temp tables are not in the catalog snapshot, so without this a residual
    query's materialized inputs look like empty tables. Base tables are left
    out on purpose: their features keep coming from the catalog, so states
    without temp tables (every root decision) are unchanged.
    """
    relations = [
        relation
        for relation in state.get("relations") or []
        if isinstance(relation, dict) and relation.get("is_temporary")
    ]
    return runtime_relation_plan({"relations": relations}) if relations else None


def runtime_relation_plan(state: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Represent live relation estimates as a plan-shaped feature input."""
    children = []
    for relation in state.get("relations") or []:
        if not isinstance(relation, dict):
            continue
        children.append(
            {
                "Node Type": "Seq Scan",
                "Relation Name": relation.get("relname"),
                "Alias": relation.get("alias"),
                "Plan Rows": max(
                    float(relation.get("estimated_rows") or 0.0), 0.0
                ),
                "Plan Width": 0,
                "Startup Cost": 0.0,
                "Total Cost": float(relation.get("pages") or 0.0),
            }
        )
    if not children:
        return None
    return {
        "Plan": {
            "Node Type": "Append",
            "Plan Rows": sum(item["Plan Rows"] for item in children),
            "Plan Width": 0,
            "Startup Cost": 0.0,
            "Total Cost": sum(item["Total Cost"] for item in children),
            "Plans": children,
        }
    }
