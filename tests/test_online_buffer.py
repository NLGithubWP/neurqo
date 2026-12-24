import pytest

from experience.online_buffer import QueryRecord, select_queries


def records():
    rows = []
    for i in range(12):
        template = f"t{i % 3}"
        # Query 4 has the largest runtime at stake; query 7 the second largest.
        gap = {4: 9000.0, 7: 4000.0}.get(i, 10.0)
        rows.append(QueryRecord(f"q{i:02d}", i, template, 1000.0,
                                {"none": 1000.0, "split": 1000.0 + gap}))
    return rows


def test_keep_all_and_small_buffers_return_everything_in_arrival_order():
    rows = records()
    assert select_queries(rows, None, "keep_all") == [r.query_id for r in rows]
    assert select_queries(rows[:3], 5, "fifo") == ["q00", "q01", "q02"]
    assert select_queries(rows, 4, "frozen") == []


def test_fifo_keeps_newest():
    assert select_queries(records(), 3, "fifo") == ["q09", "q10", "q11"]


def test_reservoir_is_deterministic_and_bounded():
    first = select_queries(records(), 4, "reservoir", seed=7)
    assert first == select_queries(records(), 4, "reservoir", seed=7)
    assert len(first) == 4 and len(set(first)) == 4


def test_gap_prefers_runtime_at_stake():
    assert select_queries(records(), 2, "gap") == ["q04", "q07"]


def test_coverage_keeps_every_template():
    chosen = select_queries(records(), 3, "coverage")
    assert sorted(int(q[1:]) % 3 for q in chosen) == [0, 1, 2]
    assert chosen == ["q09", "q10", "q11"]


def test_stake_coverage_mixes_recency_templates_and_stake():
    chosen = select_queries(records(), 6, "stake_coverage", recent_fraction=0.34)
    assert {"q10", "q11"} <= set(chosen)          # recency reserve
    assert {"q04", "q07"} <= set(chosen)          # largest stake
    assert {int(q[1:]) % 3 for q in chosen} == {0, 1, 2}
    assert len(chosen) == 6


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        select_queries(records(), 3, "lru")
