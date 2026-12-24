from types import SimpleNamespace

import numpy as np
import pytest

from experience.selection import select_experience


def test_coverage_prefers_distinct_queries_at_same_budget():
    rows = [
        SimpleNamespace(query_id="one", target=0, action_costs_ms={0: 10, 1: 110}),
        SimpleNamespace(query_id="one", target=0, action_costs_ms={0: 10, 1: 109}),
        SimpleNamespace(query_id="two", target=1, action_costs_ms={0: 100, 1: 10}),
        SimpleNamespace(query_id="two", target=1, action_costs_ms={0: 99, 1: 10}),
    ]
    embedding = np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]])
    assert select_experience(rows, embedding, 2, "full").tolist() == [0, 1, 2, 3]
    assert select_experience(rows, embedding, 2, "gap").tolist() == [0, 1]
    assert select_experience(rows, embedding, 2, "coverage").tolist() == [0, 2]
    with pytest.raises(ValueError, match="positive"):
        select_experience(rows, embedding, 0, "coverage")
