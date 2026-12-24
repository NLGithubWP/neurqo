import numpy as np
import pytest
import torch

from model.encoders.state import (
    ADAPT_CTX_DIM,
    HeteroQueryGraphEncoder,
    PlanTreeEncoder,
    QueryGraphState,
    empty_structured_state,
    normalize_db_plan_json,
    plan_to_tree,
)
from model.policy.hierarchical_actor_critic import HACNetwork
from runtime.action_server import HierarchicalPolicyController, _normalize_plan_json
from scripts.reproduce.neurqo.enhanced_job import build_variant
from training.experience_trainer import load_model_checkpoint


def test_batched_graph_preserves_directed_aggregation():
    rng = np.random.default_rng(5)

    def edge_index(values):
        return np.asarray(values, dtype=np.int64)

    graph = QueryGraphState(
        table_node_features=rng.random((4, 5), dtype=np.float32),
        column_node_features=rng.random((6, 19), dtype=np.float32),
        membership_edges=edge_index([[0, 0], [0, 1], [1, 2], [2, 3], [2, 4]]),
        join_edges=edge_index([[0, 2], [1, 2], [2, 3]]),
        join_edge_features=np.array([[0, 1], [1, 0], [2, 1]], dtype=np.float32),
        table_join_edges=edge_index([[0, 1], [2, 1]]),
        table_join_edge_features=np.ones((2, 1), dtype=np.float32),
    )
    base = HeteroQueryGraphEncoder()
    batched = HeteroQueryGraphEncoder(batched=True)
    batched.load_state_dict(base.state_dict())
    device = torch.device("cpu")
    weights = torch.linspace(0.5, 1.5, 5)
    torch.testing.assert_close(base(graph, device, weights), batched(graph, device, weights))
    batched(graph, device, weights).sum().backward()
    # The last layer's column outputs are not part of the table-only readout.
    assert all(p.grad is not None and p.grad.isfinite().all()
               for p in batched.table_encoder.parameters())
    assert all(p.grad is None or p.grad.isfinite().all() for p in batched.parameters())


@pytest.mark.parametrize("role_aware", [False, True])
def test_batched_tree_preserves_mixed_arity_and_roles(role_aware):
    device = torch.device("cpu")
    plan = {"node": "Append", "children": [
        join(2, 50),
        {"node": "Sort", "children": [join(11, 8)]},
        {"node": "SeqScan", "rows": 100},
        {"truncated": True},
    ]}
    tree = plan_to_tree(normalize_db_plan_json(plan))
    base = PlanTreeEncoder(role_aware=role_aware)
    if role_aware:
        with torch.no_grad():
            base.role_proj.weight.copy_(torch.eye(base.out_dim))
    batched = PlanTreeEncoder(role_aware=role_aware, batched=True)
    batched.load_state_dict(base.state_dict())
    weights = torch.linspace(0.5, 1.5, 4)
    torch.testing.assert_close(base.encode_tree(tree, device, weights),
                               batched.encode_tree(tree, device, weights))
    batched.encode_tree(tree, device, weights).sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in batched.parameters()
               if p is not batched.empty_embedding)


def join(outer, inner):
    return {
        "node": "HashJoin",
        "children": [{"node": "SeqScan", "rows": rows} for rows in (outer, inner)],
    }


@pytest.mark.parametrize("normalize", [normalize_db_plan_json, _normalize_plan_json])
def test_ordered_join_is_only_distinguished_by_enhanced_encoder(normalize):
    device = torch.device("cpu")
    base = HACNetwork(hidden=128)
    enhanced = build_variant(base, "encoder", device)
    first, second = (plan_to_tree(normalize(value))
                     for value in (join(2, 50), join(50, 2)))
    assert first.join_children == second.join_children == (0, 1)
    old, new = base.encoder.plan_encoder, enhanced.encoder.plan_encoder
    torch.testing.assert_close(old.encode_tree(
        first, device), old.encode_tree(second, device))
    torch.testing.assert_close(old.encode_tree(
        first, device), new.encode_tree(first, device))
    with torch.no_grad():
        new.role_proj.weight.copy_(torch.eye(new.out_dim))
    assert not torch.allclose(new.encode_tree(
        first, device), new.encode_tree(second, device))


def test_unknown_roles_use_symmetric_aggregation():
    plan = {"Node Type": "Hash Join", "Plans": [{"Node Type": "Seq Scan"}] * 2}
    assert plan_to_tree(plan).join_children is None
    truncated = join(2, 50)
    truncated["children"][1] = {"truncated": True}
    assert plan_to_tree(normalize_db_plan_json(
        truncated)).join_children is None


@pytest.mark.parametrize("variant", ["adapt_ajoin_stats", "adapt_enable_ajoin_stats"])
def test_ajoin_residual_cannot_override_filter_choice(variant):
    device = torch.device("cpu")
    model = build_variant(HACNetwork(hidden=128), variant, device)
    with torch.no_grad():
        model.adapt_actor.bias.copy_(torch.tensor([-1.0, 5.0, 0.0, 1.0]))
        model.adapt_actor.weight.zero_()
    state = empty_structured_state("adapt", ADAPT_CTX_DIM)
    hidden = torch.zeros(model.hidden_out)
    _, mask = model.adapt_logits(hidden, state, [1.0] * 4, device)
    assert mask.tolist() == [0.0, 1.0, 0.0, 1.0]
    _, mask = model.adapt_logits(hidden, state, [1.0, 0.0, 1.0, 0.0], device)
    assert mask.tolist() == (
        [0.0, 0.0, 1.0, 0.0] if variant == "adapt_enable_ajoin_stats"
        else [1.0, 0.0, 1.0, 0.0]
    )


@pytest.mark.parametrize(
    "variant", ["feature", "encoder", "both", "batched_encoder", "adapt_stats", "adapt_ajoin_stats",
                "adapt_enable_ajoin_stats"]
)
def test_checkpoint_round_trip_and_runtime_uses_enhancement(tmp_path, variant):
    device = torch.device("cpu")
    base = HACNetwork(hidden=128)
    model = build_variant(base, variant, device)
    if variant in {"feature", "both"}:
        with torch.no_grad():
            model.encoder.feature_gates["adapt"].copy_(torch.arange(4).float())
    if variant.startswith("adapt_"):
        with torch.no_grad():
            model.encoder.adapt_stats_adapter[-1].weight.fill_(0.01)
    checkpoint = tmp_path / f"enhanced_{variant}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "metadata": {"enhanced_variant": variant, "trained_heads": ["adapt"]},
        },
        checkpoint,
    )
    loaded, _, _ = load_model_checkpoint(checkpoint, hidden=128, device=device)
    assert loaded.enhanced_variant == variant
    catalog = tmp_path / "catalog.json"
    catalog.write_text("{}")
    runtime = HierarchicalPolicyController(
        model_path=str(checkpoint), catalog_path=str(catalog), workload="job",
    )
    state = runtime._plan_state(
        {"plan_json": _normalize_plan_json(join(2, 50))})
    assert state.current_plan.join_children == (0, 1)
    if variant.startswith("adapt_"):
        assert state.current_plan.adapt_stats[10] == 0
        assert state.current_plan.adapt_stats[11] > 0
    assert np.count_nonzero(state.query_graph.table_node_features) == 0
    torch.testing.assert_close(runtime._encode(
        state), loaded.encode_state_obj(state, device))
