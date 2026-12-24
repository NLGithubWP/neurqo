"""Opt-in live temp-table sizes in Dec/Sched states (TKDE exploration, default off)."""

import json

import numpy as np
import pytest
import torch

from model.encoders.query_graph import CatalogInfo
from model.policy.hierarchical_actor_critic import HACNetwork
from optimization.state import temp_relation_plan
from runtime.action_server import HierarchicalPolicyController
from training.state_builder import ExecutionStateBuilder

CATALOG = {
    "tables": [
        {"table_name": "users", "row_count": 40000},
        {"table_name": "comments", "row_count": 170000},
        {"table_name": "posts", "row_count": 90000},
    ],
    "column_statistics": [],
    "primary_keys": [{"table_name": "users", "column_name": "id"}],
    "foreign_keys": [],
    "indexes": [],
}


def _relation(name, rows, alias=None, temporary=False):
    return {
        "alias": alias or name, "relname": name, "estimated_rows": rows,
        "is_temporary": temporary, "pages": 8, "bytes": 0, "relid": 1,
    }


# Root round: base tables only (estimates differ from the catalog on purpose).
ROOT = {
    "sql": "SELECT COUNT(*) FROM users u, comments c, posts p "
    "WHERE c.userid = u.id AND c.postid = p.id AND p.score > 3",
    "round": 0,
    "relations": [
        _relation("users", 1, "u"), _relation("comments", 2, "c"), _relation("posts", 3, "p"),
    ],
}
# Residual round: posts (with its filter) was materialized as temp1 (8786 rows).
RESIDUAL = {
    "sql": "SELECT COUNT(*) FROM users u, comments c, temp1 p "
    "WHERE c.userid = u.id AND c.postid = p.p_id",
    "round": 1,
    "relations": [
        _relation("users", 1, "u"), _relation("comments", 2, "c"),
        _relation("temp1", 8786, temporary=True),
    ],
}


def _rows(graph, alias_count=3):
    features = graph.table_node_features[:alias_count, 0]
    return np.rint(np.expm1(features * 18.0))


def _builder(enabled):
    return ExecutionStateBuilder(
        "job", catalog=CatalogInfo(CATALOG), include_temp_relation_sizes=enabled
    )


def test_plan_keeps_only_temporary_relations():
    plan = temp_relation_plan(RESIDUAL)
    assert [child["Relation Name"] for child in plan["Plan"]["Plans"]] == ["temp1"]
    assert plan["Plan"]["Plans"][0]["Plan Rows"] == 8786
    assert temp_relation_plan(ROOT) is None


@pytest.mark.parametrize("phase", ["dec", "sched"])
def test_residual_temp_table_size_is_visible_only_when_enabled(phase):
    default = _builder(False).build(phase, "r", RESIDUAL).query_graph
    enabled = _builder(True).build(phase, "r", RESIDUAL).query_graph
    # Without the option a materialized input looks like an empty table.
    assert sorted(_rows(default)) == [0.0, 40000.0, 170000.0]
    assert sorted(_rows(enabled)) == [8786.0, 40000.0, 170000.0]


def test_root_states_are_unchanged():
    default = _builder(False).build("dec", "r", ROOT).query_graph
    enabled = _builder(True).build("dec", "r", ROOT).query_graph
    for name in ("table_node_features", "column_node_features", "join_edge_features"):
        np.testing.assert_array_equal(getattr(default, name), getattr(enabled, name))


@pytest.mark.parametrize(
    ("variant", "enabled"), [("batched_encoder", False), ("batched_feedback", True)]
)
def test_runtime_builds_the_trained_states(tmp_path, variant, enabled):
    model = HACNetwork(enhanced_variant=variant)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "metadata": {
        "enhanced_variant": variant, "trained_heads": ["dec", "sched", "enum"],
    }}, checkpoint)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(CATALOG))
    controller = HierarchicalPolicyController(
        model_path=str(checkpoint), catalog_path=str(catalog), device="cpu", workload="job",
    )
    builder = _builder(enabled)
    for phase in ("dec", "sched"):
        for state in (ROOT, RESIDUAL):
            # The runtime builds Sched states at Dec level (DEC_PHASE).
            runtime = controller._query_graph_state(state, "dec").query_graph
            trained = builder.build(phase, f"{phase}{state['round']}", state).query_graph
            np.testing.assert_array_equal(
                runtime.table_node_features, trained.table_node_features
            )
