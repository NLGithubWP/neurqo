"""Select informative matched decisions under a replay budget."""

from __future__ import annotations

from collections import Counter

import numpy as np


def select_experience(rows, embedding, budget, strategy):
    """Rank paired observations without treating unmeasured actions as labels."""
    if strategy not in {"full", "gap", "coverage"}:
        raise ValueError(f"unknown replay strategy: {strategy}")
    if embedding.ndim != 2 or len(rows) != len(embedding) or not np.isfinite(embedding).all():
        raise ValueError("expected one finite embedding per replay target")
    if budget < 1:
        raise ValueError("budget must be positive")
    size = len(rows)
    if strategy == "full" or size <= budget:
        return np.arange(size)

    ordered = [sorted(r.action_costs_ms.values()) for r in rows]
    best = np.asarray([v[0] for v in ordered])
    gaps = np.asarray([v[1] - v[0] for v in ordered])
    # Absolute savings favor expensive mistakes; relative savings suppress noise.
    impact = np.log1p(gaps) * gaps / (gaps + 0.05 * best + 1.0)
    if strategy == "gap":
        return np.argsort(-impact, kind="stable")[:budget]
    impact /= max(impact.max(), 1e-9)

    centered = embedding - embedding.mean(axis=0)
    normalized = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-9)
    cover = np.ones(size)
    remaining = np.ones(size, dtype=bool)
    actions, queries = Counter(), Counter()
    chosen = []
    while len(chosen) < budget:
        support = np.asarray([
            (1 + actions[row.target]) ** -0.5 / (1 + queries[row.query_id]) ** 0.5
            for row in rows
        ])
        score = (0.5 * impact + 0.4 * cover + 0.1 * support) / np.sqrt(
            1 + np.asarray([queries[row.query_id] for row in rows])
        )
        index = int(np.argmax(np.where(remaining, score, -np.inf)))
        chosen.append(index)
        remaining[index] = False
        distance = np.clip(1 - normalized @ normalized[index], 0, 2) / 2
        cover = np.minimum(cover, distance)
        actions[rows[index].target] += 1
        queries[rows[index].query_id] += 1
    return np.asarray(chosen)
