"""Opt-in cost-sensitive replay weighting (TKDE exploration, default off)."""

import numpy as np
import pytest

from training import experience_trainer as trainer
from training.experience_trainer import ReplayTarget, _cost_sensitive_weights


def _target(costs, mask=(1.0, 1.0, 1.0)):
    return ReplayTarget(
        state=None,
        target=min(costs, key=costs.get),
        mask=np.asarray(mask, dtype=np.float32),
        weight=1.0,
        phase="sched",
        state_hash="s",
        query_id="q",
        action_costs_ms=costs,
    )


def test_weights_follow_runtime_at_stake():
    heavy = _target({0: 1000.0, 1: 9000.0, 2: 11000.0})  # stake = 10000 - 1000
    light = _target({0: 100.0, 1: 300.0})  # stake = 200
    flat = _target({0: 5.0})  # one measured action: nothing at stake
    weights = _cost_sensitive_weights([heavy, light, flat])
    # Normalized to mean 1 before the 1e-3 floor lifts the zero-stake state.
    assert weights.mean() == pytest.approx(1.0, abs=1e-3)
    assert weights[0] / weights[1] == pytest.approx(9000.0 / 200.0, rel=1e-4)
    assert weights[2] == pytest.approx(1e-3)


def test_masked_actions_do_not_count():
    masked = _target({0: 10.0, 1: 5000.0}, mask=(1.0, 0.0, 1.0))
    other = _target({0: 10.0, 1: 20.0})
    weights = _cost_sensitive_weights([masked, other])
    # The masked action's runtime is ignored, so the first state has no stake.
    assert weights[0] == pytest.approx(1e-3)


@pytest.mark.parametrize("cost_sensitive", [False, True])
def test_flag_selects_the_weighting(monkeypatch, cost_sensitive):
    import torch

    from model.policy.action_space import N_DEC
    from model.policy.hierarchical_actor_critic import HACNetwork
    from test_join_skew import _catalog, _state

    calls = {"cost": 0, "balanced": 0}
    real_cost, real_balanced = trainer._cost_sensitive_weights, trainer._balanced_replay_weights

    def cost(targets):
        calls["cost"] += 1
        return real_cost(targets)

    def balanced(targets, **kwargs):
        calls["balanced"] += 1
        return real_balanced(targets, **kwargs)

    monkeypatch.setattr(trainer, "_cost_sensitive_weights", cost)
    monkeypatch.setattr(trainer, "_balanced_replay_weights", balanced)
    torch.manual_seed(0)
    model = HACNetwork(128, enhanced_variant="batched_encoder")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    state = _state(_catalog(False))
    targets = [
        ReplayTarget(state=state, target=t, mask=np.ones(N_DEC, dtype=np.float32), weight=1.0,
                     phase="dec", state_hash=f"s{t}", query_id="q", action_costs_ms=c)
        for t, c in ((1, {0: 2000.0, 1: 1000.0}), (0, {0: 1.0, 1: 2.0}))
    ]
    loss = trainer.replay_policy_update(
        model, optimizer, targets, "dec", torch.device("cpu"), epochs=2, cost_sensitive=cost_sensitive
    )
    assert np.isfinite(loss)
    assert calls == ({"cost": 1, "balanced": 0} if cost_sensitive else {"cost": 0, "balanced": 1})


class _FixedDecModel:
    """Stand-in policy: every state gets the same dec logits."""

    def __init__(self, logits):
        import torch

        self.logits = torch.tensor(logits, dtype=torch.float32)

    def eval(self):
        return self

    def encode_batch(self, targets, indices, device):
        return self.logits.expand(len(indices), -1)

    def dec_actor(self, hidden):
        return hidden


def _dec_target(query_id, costs, mask=(1.0, 1.0)):
    target = _target(costs, mask=mask)
    target.phase, target.query_id = "dec", query_id
    return target


def test_diagnose_risk_is_expected_regret_over_measured_actions():
    import math

    import torch

    model = _FixedDecModel([0.0, math.log(3.0)])  # p(none) = 0.25, p(split) = 0.75
    targets = [
        _dec_target("q1", {0: 1000.0, 1: 200.0}),   # split is best: 0.25 * 800
        _dec_target("q1", {0: 300.0, 1: 250.0}),    # later state of q1: smaller
        _dec_target("q2", {0: 100.0, 1: 500.0}),    # none is best: 0.75 * 400
        _dec_target("q3", {0: 100.0}),              # one measured action: no risk
        _dec_target("q4", {0: 100.0, 1: 900.0}, mask=(1.0, 0.0)),  # split masked
    ]
    risk = trainer.diagnose_replay_risk(model, targets, "dec", torch.device("cpu"), batch_size=2)
    assert risk["q1"] == pytest.approx(200.0)
    assert risk["q2"] == pytest.approx(300.0)
    assert risk["q3"] == 0.0 and risk["q4"] == 0.0


def test_diagnose_reports_greedy_action_of_largest_stake_state():
    import torch

    model = _FixedDecModel([0.0, 1.0])  # greedy: split
    targets = [
        _dec_target("q1", {0: 1000.0, 1: 200.0}),
        _dec_target("q1", {0: 300.0, 1: 250.0}),
        _dec_target("q2", {0: 100.0, 1: 900.0}, mask=(1.0, 0.0)),  # split masked: none
    ]
    decisions = {}
    trainer.diagnose_replay_risk(model, targets, "dec", torch.device("cpu"), decisions=decisions)
    assert decisions["q1"] == (800.0, 1)
    assert decisions["q2"][1] == 0


def test_stake_bounded_diagnosis_stops_when_no_query_can_enter_the_top():
    import torch

    model = _FixedDecModel([0.0, 0.0])  # p = 0.5 each: risk = stake / 2
    costs = {f"q{i}": {0: 100.0, 1: 100.0 + stake}
             for i, stake in enumerate([1000, 800, 600, 50, 40, 30, 20, 10])}
    stakes = {q: c[1] - c[0] for q, c in costs.items()}
    calls = []

    def collect(ids):
        calls.append(list(ids))
        return {"dec": [_dec_target(q, costs[q]) for q in ids]}

    full, considered_full = trainer.diagnose_queries(model, collect, list(costs), torch.device("cpu"))
    calls.clear()
    bounded, considered = trainer.diagnose_queries(
        model, collect, list(costs), torch.device("cpu"), stakes=stakes, top=2, chunk=2)
    # top-2 risks are 500 and 400; after q0,q1 the next stake (600) >= 400 -> continue;
    # after q2 (risk 300) the next stake 50 < 400 -> stop
    assert considered == 4 and considered_full == 8
    assert calls == [["q0", "q1"], ["q2", "q3"]]
    top = lambda d: sorted(d, key=lambda q: -d[q]["risk_ms"])[:2]
    assert top(bounded) == top(full) == ["q0", "q1"]
    assert bounded["q0"]["dec_action"] in (0, 1)


def test_cached_collector_builds_each_query_once(tmp_path):
    calls = []

    def collect(ids):
        calls.append(sorted(ids))
        return {"dec": [_dec_target(q, {0: 10.0, 1: 20.0}) for q in ids if q != "q_none"]}

    path = tmp_path / "targets.pkl"
    first = trainer.cached_collector(collect, path)(["q1", "q2", "q_none"])
    second = trainer.cached_collector(collect, path)(["q2", "q3", "q_none", "q1"])
    assert calls == [["q1", "q2", "q_none"], ["q3"]]
    assert [t.query_id for t in first["dec"]] == ["q1", "q2"]
    assert sorted(t.query_id for t in second["dec"]) == ["q1", "q2", "q3"]
    assert trainer.cached_collector(collect, None) is collect
