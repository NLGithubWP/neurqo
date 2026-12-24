"""Query-level replay buffers for online retraining under a budget.

At every retrain the online driver passes the selected query ids to the
trainer as its replay whitelist, so a strategy decides which past queries'
measured executions the model may learn from.  Records carry what the system
has measured for each query: its PostgreSQL runtime and the charged runtime of
every executed action trajectory (fixed profiles and learned runs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

STRATEGIES = ("keep_all", "fifo", "reservoir", "gap", "coverage", "stake_coverage", "frozen")


@dataclass
class QueryRecord:
    query_id: str
    arrival: int
    template: str
    pg_ms: float
    costs_ms: dict[str, float] = field(default_factory=dict)

    def impact(self) -> float:
        """Runtime at stake between the best and the second-best measured action.

        Absolute savings favor expensive mistakes; the relative term keeps
        measurement noise on tiny queries from dominating.
        """
        measured = sorted(self.costs_ms.values())
        if len(measured) < 2:
            return 0.0
        best, gap = measured[0], measured[1] - measured[0]
        return math.log1p(gap) * gap / (gap + 0.05 * best + 1.0)


def _newest(records, count):
    return sorted(records, key=lambda r: -r.arrival)[:count]


def _reservoir(records, budget, seed):
    slots: list[QueryRecord] = []
    rng = random.Random(seed)
    for index, record in enumerate(sorted(records, key=lambda r: r.arrival)):
        if index < budget:
            slots.append(record)
        else:
            j = rng.randrange(index + 1)
            if j < budget:
                slots[j] = record
    return slots


def _template_round_robin(records, budget, key):
    by_template: dict[str, list[QueryRecord]] = {}
    for record in sorted(records, key=key):
        by_template.setdefault(record.template, []).append(record)
    chosen: list[QueryRecord] = []
    depth = 0
    while len(chosen) < budget:
        added = False
        for template in sorted(by_template):
            if depth < len(by_template[template]) and len(chosen) < budget:
                chosen.append(by_template[template][depth])
                added = True
        if not added:
            break
        depth += 1
    return chosen


def select_queries(
    records: list[QueryRecord],
    budget: int | None,
    strategy: str,
    *,
    seed: int = 0,
    recent_fraction: float = 0.25,
) -> list[str]:
    """Return the replay whitelist (query ids, arrival order) for one retrain."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown buffer strategy: {strategy}")
    if strategy == "frozen":
        return []
    if strategy == "keep_all" or budget is None or len(records) <= budget:
        chosen = list(records)
    elif budget < 1:
        raise ValueError("budget must be positive")
    elif strategy == "fifo":
        chosen = _newest(records, budget)
    elif strategy == "reservoir":
        chosen = _reservoir(records, budget, seed)
    elif strategy == "gap":
        chosen = sorted(records, key=lambda r: (-r.impact(), -r.arrival))[:budget]
    elif strategy == "coverage":
        chosen = _template_round_robin(records, budget, key=lambda r: -r.arrival)
    else:  # stake_coverage: recency reserve, one per template, then runtime at stake
        recent = _newest(records, int(round(recent_fraction * budget)))
        taken = {r.query_id for r in recent}
        rest = [r for r in records if r.query_id not in taken]
        by_stake = lambda r: (-r.impact(), -r.arrival)  # noqa: E731
        per_template = _template_round_robin(rest, budget - len(recent), key=by_stake)
        per_template = per_template[: len({r.template for r in rest})]
        taken.update(r.query_id for r in per_template)
        fill = [r for r in sorted(rest, key=by_stake) if r.query_id not in taken]
        chosen = recent + per_template + fill[: budget - len(recent) - len(per_template)]
    return [r.query_id for r in sorted(chosen, key=lambda r: r.arrival)]
