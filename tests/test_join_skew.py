import math

import numpy as np
import pytest
import torch

from model.encoders.join_fanout import JOIN_FANOUT_DIM, join_fanout_features
from model.encoders.query_graph import CatalogInfo
from model.encoders.state import (
    DEC_CTX_DIM,
    JOIN_SKEW_GAP_INDEX,
    JOIN_SKEW_GATE,
    StructuredState,
    build_transfer_graph_state,
    empty_plan_tree,
    parse_query_graph,
)
from model.policy.hierarchical_actor_critic import HACNetwork


def _column(table, column, ndv, vals=None, freqs=None):
    return {
        "table_name": table,
        "column_name": column,
        "data_type": "integer",
        "null_frac": 0.0,
        "avg_width": 4,
        "n_distinct": ndv,
        "most_common_vals": vals,
        "most_common_freqs": freqs,
        "histogram_bounds": None,
    }


def _catalog(skewed: bool) -> CatalogInfo:
    # Two child tables reference users.id; in the skewed catalog the same two
    # users dominate both children (correlated heavy hitters).
    vals, freqs = ("{1,2}", [0.3, 0.2]) if skewed else (None, None)
    return CatalogInfo(
        {
            "tables": [
                {"table_name": "users", "row_count": 1000},
                {"table_name": "comments", "row_count": 10000},
                {"table_name": "badges", "row_count": 10000},
            ],
            "column_statistics": [
                _column("users", "id", -1.0),
                _column("comments", "userid", 500.0, vals, freqs),
                _column("badges", "userid", 500.0, vals, freqs),
            ],
            "primary_keys": [{"table_name": "users", "column_name": "id"}],
            "foreign_keys": [
                {"table_name": "comments", "column_name": "userid"},
                {"table_name": "badges", "column_name": "userid"},
            ],
            "indexes": [],
        }
    )


SQL = (
    "SELECT COUNT(*) FROM users AS u, comments AS c, badges AS b "
    "WHERE u.id = c.userid AND u.id = b.userid"
)


def test_gap_detects_correlated_heavy_hitters_only():
    graph = parse_query_graph(SQL)
    skewed = join_fanout_features(graph.edges, graph.aliases, _catalog(True))
    uniform = join_fanout_features(graph.edges, graph.aliases, _catalog(False))
    assert skewed.shape == (2, JOIN_FANOUT_DIM)
    assert (skewed[:, JOIN_SKEW_GAP_INDEX] > JOIN_SKEW_GATE).all()
    assert (uniform[:, JOIN_SKEW_GAP_INDEX] <= JOIN_SKEW_GATE).all()


def _state(catalog):
    graph = parse_query_graph(SQL)
    qgraph, _ = build_transfer_graph_state(SQL, graph, catalog)
    assert len(qgraph.join_skew_features) == len(qgraph.join_edges)
    return StructuredState(
        level="dec",
        query_graph=qgraph,
        current_plan=empty_plan_tree(),
        ctx=np.zeros(DEC_CTX_DIM, dtype=np.float32),
    )


@pytest.mark.parametrize("VARIANT", ["join_skew", "join_skew_q", "join_skew_qw"])
def test_join_skew_is_inert_without_skew_and_zero_initialized(VARIANT):
    torch.manual_seed(0)
    base = HACNetwork(128, enhanced_variant="batched_encoder")
    torch.manual_seed(0)
    enhanced = HACNetwork(128, enhanced_variant=VARIANT)
    shared = base.state_dict()
    assert all(torch.equal(shared[k], enhanced.state_dict()[k]) for k in shared)
    device = torch.device("cpu")
    skewed, uniform = _state(_catalog(True)), _state(_catalog(False))
    with torch.no_grad():
        # Zero-initialized residual: identical at initialization.
        assert torch.equal(
            base.encode_state_obj(skewed, device), enhanced.encode_state_obj(skewed, device)
        )
        for layer in enhanced.encoder.graph_encoder.layers:
            layer.join_skew_encoder.net[-1].weight.normal_()
        if enhanced.encoder.graph_encoder.query_skew is not None:
            enhanced.encoder.graph_encoder.query_skew.net[-1].weight.normal_()
        if enhanced.encoder.dec_skew_wide is not None:
            enhanced.encoder.dec_skew_wide.weight.normal_()
        # Gate closed without correlated skew, open with it.
        assert torch.equal(
            base.encode_state_obj(uniform, device), enhanced.encode_state_obj(uniform, device)
        )
        assert not torch.equal(
            base.encode_state_obj(skewed, device), enhanced.encode_state_obj(skewed, device)
        )


@pytest.mark.parametrize("UPDATE", ["ppo", "replay"])
def test_freeze_shared_encoder_keeps_graph_encoder_and_trains_dec_trunk(UPDATE):
    from model.policy.action_space import N_DEC
    from model.policy.hierarchical_actor_critic import Transition, ppo_update
    from training.experience_trainer import ReplayTarget, replay_policy_update

    torch.manual_seed(0)
    model = HACNetwork(128, enhanced_variant="join_skew_q")
    for module in (model.encoder.graph_encoder.query_skew.net[-1],):
        module.weight.data.normal_()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    state = _state(_catalog(True))
    graph_before = {k: v.detach().clone() for k, v in model.encoder.graph_encoder.state_dict().items()}
    trunk_before = model.encoder.dec_trunk[0].weight.detach().clone()
    device = torch.device("cpu")
    if UPDATE == "ppo":
        transition = Transition(state=state, action=1, reward=-1.0, done=True, log_prob=math.log(0.5),
                                value=0.0, mask=np.ones(N_DEC, dtype=np.float32))
        ppo_update(model, optimizer, [transition], "dec", device, n_epochs=2, detach_query_encoder=True)
    else:
        target = ReplayTarget(state=state, target=1, mask=np.ones(N_DEC, dtype=np.float32), weight=1.0,
                              phase="dec", state_hash="s", query_id="q", action_costs_ms={0: 2.0, 1: 1.0})
        replay_policy_update(model, optimizer, [target], "dec", device, epochs=2, detach_query_encoder=True)
    assert all(torch.equal(graph_before[k], v) for k, v in model.encoder.graph_encoder.state_dict().items())
    assert not torch.equal(trunk_before, model.encoder.dec_trunk[0].weight)


@pytest.mark.parametrize("VARIANT", ["join_skew", "join_skew_q"])
def test_training_without_skew_matches_base_bit_for_bit(VARIANT):
    """On workloads without correlated skew (JOB/STACK/TPC-H) the enhanced model
    trains exactly like the released architecture: same shared weights after
    replay and PPO updates with the trainer's optimizer settings."""
    from model.policy.action_space import N_DEC
    from model.policy.hierarchical_actor_critic import Transition, ppo_update
    from training.experience_trainer import ReplayTarget, replay_policy_update

    device = torch.device("cpu")
    state = _state(_catalog(False))
    models = {}
    for name, variant in (("base", "batched_encoder"), ("enhanced", VARIANT)):
        torch.manual_seed(0)
        model = HACNetwork(128, enhanced_variant=variant)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)
        target = ReplayTarget(state=state, target=1, mask=np.ones(N_DEC, dtype=np.float32), weight=1.0,
                              phase="dec", state_hash="s", query_id="q", action_costs_ms={0: 2.0, 1: 1.0})
        np.random.seed(0)
        torch.manual_seed(1)
        replay_policy_update(model, optimizer, [target, target], "dec", device, epochs=3)
        transition = Transition(state=state, action=1, reward=-1.0, done=True, log_prob=math.log(0.5),
                                value=0.0, mask=np.ones(N_DEC, dtype=np.float32))
        np.random.seed(1)
        torch.manual_seed(2)
        ppo_update(model, optimizer, [transition, transition], "dec", device, n_epochs=2)
        models[name] = model
    base, enhanced = models["base"].state_dict(), models["enhanced"].state_dict()
    torch.manual_seed(0)
    initial = HACNetwork(128, enhanced_variant="batched_encoder").state_dict()
    assert any(not torch.equal(initial[k], base[k]) for k in base)  # training moved the weights
    assert all(torch.equal(base[k], enhanced[k]) for k in base)
    with torch.no_grad():
        assert torch.equal(models["base"].encode_state_obj(state, device),
                           models["enhanced"].encode_state_obj(state, device))
