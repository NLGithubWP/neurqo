"""Catalog-derived join multiplicity / correlated-skew statistics.

For every equi-join edge of a query graph this module summarizes how many
tuples one join-key value contributes on each side (average and heaviest
value, from ``n_distinct`` and the MCV list) and, for the join-key
equivalence class the edge belongs to, how large the k-way join on that key
is under PostgreSQL's uniform/independence assumption versus the exact
contribution of the heavy hitters shared by all non-unique members.  The
latter is the signal PostgreSQL's estimator ignores when several tables join
through the same skewed key (many-to-many fan-out).

Only ``pg_stats``-level catalog statistics are used; no data access.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

JOIN_FANOUT_DIM = 10


def _coerce_freqs(value: Any) -> List[float]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip().strip("[]{}")
        out = []
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                out.append(float(item))
            except ValueError:
                return []
        return out
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return []


def _parse_values(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    items, current, quoted, escape = [], [], False, False
    for ch in text:
        if escape:
            current.append(ch)
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            items.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current or text:
        items.append("".join(current))
    return items


class _KeyStats:
    __slots__ = ("known", "rows", "nonnull", "ndv", "mult", "top", "unique", "mcv")

    def __init__(self, catalog: Any, table: str, column: str):
        rows = float(catalog.table_row_count(table) or 0.0)
        stats = getattr(catalog, "col_stats", {}).get((table, column.lower()))
        self.known = rows > 0 and stats is not None
        rows = max(rows, 1.0)
        null = float(catalog.col_null_frac(table, column) or 0.0)
        ndv = float(catalog.col_n_distinct(table, column) or 0.0)
        if ndv < 0:
            ndv = -ndv * rows
        nonnull = max(rows * (1.0 - null), 1.0)
        if ndv <= 0:
            ndv = nonnull
        ndv = min(max(ndv, 1.0), nonnull)
        freqs = _coerce_freqs(catalog.col_most_common_freqs(table, column))
        values = _parse_values(catalog.col_most_common_values(table, column))
        self.rows = rows
        self.nonnull = nonnull
        self.ndv = ndv
        self.mult = nonnull / ndv
        self.unique = bool(catalog.is_pk(table, column)) or self.mult < 1.05
        self.top = max([self.mult] + [f * rows for f in freqs])
        self.mcv: Dict[str, float] = (
            {v: f * rows for v, f in zip(values, freqs)}
            if len(values) == len(freqs) else {}
        )


def _log(value: float) -> float:
    return math.log1p(max(value, 0.0))


def join_fanout_features(
    edges: Sequence[Tuple[str, str, str, str]],
    aliases: Dict[str, str],
    catalog: Any,
) -> np.ndarray:
    """Return one ``JOIN_FANOUT_DIM`` row per edge (same order as ``edges``)."""
    if not edges:
        return np.zeros((0, JOIN_FANOUT_DIM), dtype=np.float32)
    cache: Dict[Tuple[str, str], _KeyStats] = {}

    def key(alias: str, column: str) -> _KeyStats:
        item = (alias, column.lower())
        if item not in cache:
            cache[item] = _KeyStats(catalog, aliases.get(alias, alias), column.lower())
        return cache[item]

    parent: Dict[Tuple[str, str], Tuple[str, str]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for la, ra, lc, rc in edges:
        parent[find((la, lc.lower()))] = find((ra, rc.lower()))
    members: Dict[Tuple[str, str], set] = {}
    for item in list(parent):
        members.setdefault(find(item), set()).add(item)

    class_features: Dict[Tuple[str, str], Tuple[float, ...]] = {}
    for root, group in members.items():
        stats = [key(*m) for m in sorted(group)]
        if not all(s.known for s in stats):
            class_features[root] = (0.0, 0.0, 0.0, len(group))
            continue
        shared = [s for s in stats if not s.unique]
        max_ndv = max(s.ndv for s in stats)
        # Uniform/independent k-way size: prod(rows) / max_ndv^(k-1).
        log_uniform = sum(math.log(s.nonnull) for s in stats) - (
            len(stats) - 1
        ) * math.log(max_ndv)
        # Heavy hitters present in the MCV lists of all non-unique members
        # (unique members contribute at most one tuple per value).
        common = None
        for s in shared:
            values = set(s.mcv)
            common = values if common is None else common & values
        heavy = 0.0
        if shared and common:
            for value in common:
                heavy += math.prod(s.mcv[value] for s in shared)
        log_heavy = math.log(heavy) if heavy > 0 else 0.0
        log_top = sum(math.log(s.top) for s in shared)
        class_features[root] = (log_uniform, log_heavy, log_top, len(group))

    rows = []
    for la, ra, lc, rc in edges:
        left, right = key(la, lc), key(ra, rc)
        if not (left.known and right.known):
            rows.append(np.zeros(JOIN_FANOUT_DIM, dtype=np.float32))
            continue
        low, high = sorted((left, right), key=lambda s: s.mult)
        log_uniform, log_heavy, log_top, size = class_features[find((la, lc.lower()))]
        largest = max(math.log(s.nonnull) for s in (left, right))
        rows.append(
            np.asarray(
                [
                    _log(low.mult) / 10.0,
                    _log(high.mult) / 10.0,
                    _log(low.top) / 12.0,
                    _log(high.top) / 12.0,
                    1.0 if not (left.unique or right.unique) else 0.0,
                    # Pairwise uniform output vs. the larger input (expansion).
                    float(np.clip((math.log(left.nonnull) + math.log(right.nonnull)
                                   - math.log(max(left.ndv, right.ndv)) - largest) / 10.0, -2.0, 2.0)),
                    # k-way class: uniform expansion, heavy-hitter mass, and
                    # the correlated-skew gap PostgreSQL does not model.
                    float(np.clip((log_uniform - largest) / 10.0, -2.0, 2.0)),
                    float(np.clip((log_heavy - largest) / 10.0, -2.0, 2.0)),
                    float(np.clip((log_heavy - log_uniform) / 10.0, -2.0, 2.0))
                    if log_heavy > 0 else 0.0,
                    min(size, 8) / 8.0,
                ],
                dtype=np.float32,
            )
        )
    return np.vstack(rows).astype(np.float32)
