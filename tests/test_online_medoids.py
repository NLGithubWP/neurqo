import random

import pytest

from experience.online_medoids import (
    Arrival,
    ClusterBuffer,
    FeatureSpace,
    HistoryClusters,
    ODMedoids,
    RetrainTrigger,
    calibrate_lambda,
    feature_shift,
    ks_pvalue,
    ks_statistic,
    plan_relations,
    select_replay,
)


def test_plan_relations_keeps_min_rows_and_counts_self_joins():
    plan = {"Node Type": "Hash Join", "Plans": [
        {"Node Type": "Seq Scan", "Relation Name": "posts", "Plan Rows": 50},
        {"Node Type": "Hash", "Plans": [
            {"Node Type": "Index Scan", "Relation Name": "posts", "Plan Rows": 7},
            {"Node Type": "Seq Scan", "Relation Name": "users", "Plan Rows": 3},
        ]},
    ]}
    rels = plan_relations(plan)
    assert rels["posts"] == {"count": 2, "rows": 7.0}
    assert rels["users"] == {"count": 1, "rows": 3.0}


def test_feature_space_is_standardized_on_warm_queries():
    entries = [
        {"relations": {"a": {"count": 1, "rows": 10}}, "total_cost": 100, "plan_rows": 1},
        {"relations": {"a": {"count": 1, "rows": 1000}, "b": {"count": 1, "rows": 5}},
         "total_cost": 1e5, "plan_rows": 10},
    ]
    space = FeatureSpace(["b", "a"]).fit(entries)
    assert space.relations == ["a", "b"]
    vectors = [space.vector(e) for e in entries]
    assert len(vectors[0]) == 2 * 2 + 2
    for d in range(len(vectors[0])):
        assert abs(vectors[0][d] + vectors[1][d]) < 1e-9  # two points: symmetric around 0


def test_ks_detects_shift_but_not_same_distribution():
    rng = random.Random(0)
    a = [rng.gauss(0, 1) for _ in range(200)]
    b = [rng.gauss(0, 1) for _ in range(200)]
    c = [rng.gauss(2, 1) for _ in range(200)]
    assert ks_pvalue(ks_statistic(a, b), 200, 200) > 0.05
    assert ks_pvalue(ks_statistic(a, c), 200, 200) < 1e-6
    as_vec = lambda xs: [[x, 0.0] for x in xs]  # noqa: E731
    assert not feature_shift(as_vec(b), as_vec(a))
    assert feature_shift(as_vec(c), as_vec(a))


def _arrivals(points, stakes):
    return [Arrival(f"q{i}", i, list(p), s) for i, (p, s) in enumerate(zip(points, stakes))]


def test_weighted_clustering_opens_more_centers_for_high_stake_queries():
    rng = random.Random(1)
    points = [[rng.uniform(0, 1), rng.uniform(0, 1)] for _ in range(400)]
    low = _arrivals(points, [1.0] * 400)
    high = _arrivals(points, [10.0] * 400)
    lam = 0.05
    plain = ODMedoids(lam, seed=3)
    weighted_low = ODMedoids(lam, seed=3, weighted=True, mean_stake=10.0)
    weighted_high = ODMedoids(lam, seed=3, weighted=True, mean_stake=1.0)
    for a, b, c in zip(low, low, high):
        plain.assign(a)
        weighted_low.assign(b)
        weighted_high.assign(c)
    assert len(weighted_low.centers) < len(plain.centers) < len(weighted_high.centers)


def test_calibrated_lambda_is_positive():
    assert calibrate_lambda([[0.0], [1.0], [3.0]]) > 0


def _two_cluster_stream(n, stake_a=1.0, stake_b=1.0, regret_a=None, regret_b=None):
    items = []
    for i in range(n):
        if i % 2 == 0:
            items.append(Arrival(f"a{i}", i, [0.0, 0.0], stake_a, regret_a))
        else:
            items.append(Arrival(f"b{i}", i, [10.0, 10.0], stake_b, regret_b))
    return items


def test_cbp_respects_capacity_and_balances_clusters():
    buffer = ClusterBuffer(10, ODMedoids(1.0, seed=0), population="cbp", seed=0)
    for item in _two_cluster_stream(200):
        buffer.insert(item)
    stored = buffer.stored()
    assert len(stored) == 10
    a = sum(q.startswith("a") for q in stored)
    assert 4 <= a <= 6


def test_cbp_new_center_replaces_noncenter_of_largest_cluster():
    buffer = ClusterBuffer(3, ODMedoids(1e9, seed=0), population="cbp", seed=0)
    for i in range(3):
        buffer.insert(Arrival(f"a{i}", i, [0.0], 1.0))
    assert len(buffer.odm.centers) == 1
    buffer.odm.lam = 1e-9  # force the next far query to open a cluster
    buffer.insert(Arrival("far", 3, [100.0], 1.0))
    assert "far" in buffer.stored()
    assert "a0" in buffer.stored()  # the center survives
    assert len(buffer.stored()) == 3


def test_lwp_keeps_high_loss_cluster():
    buffer = ClusterBuffer(10, ODMedoids(1.0, seed=0), population="lwp", seed=0)
    items = _two_cluster_stream(40)
    for item in items[:20]:
        buffer.insert(item)
    buffer.losses = {q: (5.0 if q.startswith("a") else 0.05) for q in buffer.stored()}
    for item in items[20:]:
        buffer.losses.setdefault(item.query_id, 5.0 if item.query_id.startswith("a") else 0.05)
        buffer.insert(item)
    stored = buffer.stored()
    assert sum(q.startswith("a") for q in stored) > sum(q.startswith("b") for q in stored)


def test_regret_population_shifts_quota_to_clusters_the_model_still_loses():
    buffer = ClusterBuffer(10, ODMedoids(1.0, seed=0), population="regret", seed=0)
    for item in _two_cluster_stream(100, regret_a=1.0, regret_b=0.0):
        buffer.insert(item)
    stored = buffer.stored()
    assert len(stored) == 10
    a = sum(q.startswith("a") for q in stored)
    b = sum(q.startswith("b") for q in stored)
    assert a > b >= 1  # mastered cluster keeps a floor


def test_regret_population_weights_stake_mass():
    buffer = ClusterBuffer(10, ODMedoids(1.0, seed=0), population="regret", seed=0)
    for item in _two_cluster_stream(100, stake_a=100.0, stake_b=1.0, regret_a=0.5, regret_b=0.5):
        buffer.insert(item)
    stored = buffer.stored()
    assert sum(q.startswith("a") for q in stored) > sum(q.startswith("b") for q in stored)


def test_buffer_is_deterministic():
    def run():
        buffer = ClusterBuffer(8, ODMedoids(0.5, seed=7), population="cbp", seed=7)
        rng = random.Random(5)
        for i in range(100):
            buffer.insert(Arrival(f"q{i}", i, [rng.random(), rng.random()], 1.0))
        return buffer.stored()
    assert run() == run()


def test_trigger_reasons():
    trigger = RetrainTrigger(regret_threshold=0.2, max_skip=3)
    same = [[0.0, float(i % 5)] for i in range(50)]
    shifted = [[5.0, float(i % 5)] for i in range(50)]
    assert trigger.decide(current=same, reference=same, window_regret_ms=1, window_stake_ms=100,
                          skipped=0) == (False, [])
    assert trigger.decide(current=shifted, reference=same, window_regret_ms=1,
                          window_stake_ms=100, skipped=0) == (True, ["shift"])
    assert trigger.decide(current=same, reference=same, window_regret_ms=50,
                          window_stake_ms=100, skipped=0) == (True, ["regret"])
    assert trigger.decide(current=same, reference=same, window_regret_ms=0,
                          window_stake_ms=100, skipped=2) == (True, ["periodic"])


def test_calibrate_lambda_ignores_repeated_templates():
    # Two tight groups far apart: the nearest-neighbour median would be ~0.
    vectors = [[0.0], [0.0], [0.01], [10.0], [10.0], [10.01]]
    lam = calibrate_lambda(vectors)
    assert lam > 1.0
    assert calibrate_lambda(vectors, 2.0) == pytest.approx(2.0 * lam)


def test_trigger_signals_restrict_reasons():
    shifted = [[5.0, 5.0] for _ in range(30)]
    reference = [[0.0, 0.0] for _ in range(30)]
    full = RetrainTrigger(regret_threshold=0.1, max_skip=10)
    assert full.decide(current=shifted, reference=reference, window_regret_ms=50.0,
                       window_stake_ms=100.0, skipped=0) == (True, ["shift", "regret"])
    shift_handler = RetrainTrigger(regret_threshold=0.1, max_skip=10, signals=("shift", "periodic"))
    assert shift_handler.decide(current=reference, reference=reference, window_regret_ms=50.0,
                                window_stake_ms=100.0, skipped=0) == (False, [])
    assert shift_handler.decide(current=reference, reference=reference, window_regret_ms=0.0,
                                window_stake_ms=100.0, skipped=9) == (True, ["periodic"])


def test_trigger_follows_up_once_after_a_shift_retrain():
    same = [[0.0, 0.0] for _ in range(30)]
    trigger = RetrainTrigger(max_skip=10, signals=("shift", "periodic", "followup"))
    decide = lambda skipped, last: trigger.decide(current=same, reference=same, window_regret_ms=0.0,
                                                  window_stake_ms=100.0, skipped=skipped,
                                                  last_reasons=last)
    assert decide(0, ["shift"]) == (True, ["followup"])
    assert decide(0, ["followup"]) == (False, [])    # no cascade
    assert decide(0, ["periodic"]) == (False, [])
    assert decide(1, ["shift"]) == (False, [])       # only the window right after
    shift_handler = RetrainTrigger(max_skip=10, signals=("shift", "periodic"))
    assert shift_handler.decide(current=same, reference=same, window_regret_ms=0.0,
                                window_stake_ms=100.0, skipped=0, last_reasons=["shift"]) == (False, [])


def _history(groups):
    """Two far-apart regions; each (vector, stake) pair arrives in order."""
    history = HistoryClusters(ODMedoids(1e-6, seed=0))
    arrival = 0
    for name, (vector, stakes) in groups.items():
        for i, stake in enumerate(stakes):
            history.insert(Arrival(f"{name}{i}", arrival, vector, stake))
            arrival += 1
    return history


def test_history_clusters_keep_every_query():
    history = _history({"a": ([0.0], [1, 2, 3]), "b": ([100.0], [4, 5])})
    assert len(history.items) == 5
    assert len(history.members) == 2
    assert sorted(len(m) for m in history.members.values()) == [2, 3]


def test_select_replay_covers_clusters_then_fills_by_risk():
    history = _history({"a": ([0.0], [10, 20, 30, 40]), "b": ([100.0], [50, 60])})
    risk = {"a0": 9.0, "a1": 8.0, "a2": 0.5, "b0": 0.0, "b1": 0.0}
    picked = select_replay(history, risk, 3)
    # b is mastered (zero risk) but keeps its largest-stake query as an anchor
    assert set(picked) == {"a0", "a1", "b1"}
    assert select_replay(history, risk, 3, coverage=False) == ["a0", "a1", "a2"]


def test_select_replay_respects_exclusion_budget_and_risk_fraction():
    history = _history({"a": ([0.0], [10, 20, 30, 40]), "b": ([100.0], [50, 60])})
    risk = {"a0": 9.0, "a1": 8.0, "a2": 0.5, "a3": 0.5, "b0": 1.0, "b1": 0.0}
    assert "a0" not in select_replay(history, risk, 6, exclude=["a0"])
    assert len(select_replay(history, risk, 2)) == 2
    # 90% of the risk (19) is reached by the two representatives plus a1
    assert set(select_replay(history, risk, 6, risk_fraction=0.9)) == {"a0", "b0", "a1"}
    # zero-risk queries are never added beyond the representatives
    assert "b1" not in select_replay(history, risk, 6)
    assert select_replay(history, risk, 0) == []
