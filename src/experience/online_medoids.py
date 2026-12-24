"""Online clustered replay buffers for prequential retraining (TKDE buffer study).

Baselines follow ShiftHandler (Wu & Ives, SIGMOD 2024): queries are clustered
online by ODMedoids (online DP-Medoids through online facility location; a new
query opens a cluster with probability ``d / lambda``), and the buffer is
populated by CBP (center priority, cluster-balanced sizes, reservoir
replacement) or LWP (CBP with eviction inversely weighted by training loss).

The NeurQO buffer manager changes three things, each switchable:

1. ``weighted`` clustering: a query opens a cluster with probability
   ``min(1, w * d / lambda)`` where ``w`` is its runtime at stake.  This is
   online facility location with weighted demands, so dense clusters form where
   a wrong decision is expensive while cheap queries merge into nearby clusters.
2. ``regret`` capacity: cluster quotas maximize ``sum_c M_c * log(1 + n_c)``
   with ``M_c = decayed stake mass * (eps + residual regret rate)``, where the
   regret rate is an online estimate of how often the current model still loses
   the runtime at stake in that cluster (from the prequential executions, no
   extra runs).  Mastered clusters shrink to a floor; clusters the model still
   gets wrong keep more queries.
3. a retraining ``trigger``: retrain only when the query features shifted
   (per-feature two-sample KS tests with Bonferroni correction), when the
   window's regret ratio is high, or after a maximum number of skipped windows.

Everything is deterministic for a given seed: random draws use a generator
keyed by (seed, arrival index), so a stream can be rebuilt from its arrivals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Iterable, Optional


# ---------------------------------------------------------------- features
def plan_relations(plan: dict) -> dict[str, dict[str, float]]:
    """Scan-level estimated rows per base relation of an EXPLAIN JSON plan."""
    found: dict[str, dict[str, float]] = {}

    def walk(node: dict) -> None:
        name = node.get("Relation Name")
        if name:
            entry = found.setdefault(name, {"count": 0, "rows": float("inf")})
            entry["count"] += 1
            entry["rows"] = min(entry["rows"], float(node.get("Plan Rows") or 0.0))
        for child in node.get("Plans") or []:
            walk(child)

    walk(plan)
    return found


class FeatureSpace:
    """Fixed-length, model-agnostic query features (ShiftHandler's feature level).

    Per schema relation: occurrence count and log10 of the estimated rows left
    after its filters; plus log10 total cost and log10 result rows of the plan.
    Standardized with statistics of the warm-start queries (std floor 0.5), so
    the space does not move while the stream is processed.
    """

    def __init__(self, relations: Iterable[str]):
        self.relations = sorted(set(relations))
        self.mean: Optional[list[float]] = None
        self.std: Optional[list[float]] = None

    def raw(self, entry: dict) -> list[float]:
        rels = entry.get("relations") or {}
        vector: list[float] = []
        for name in self.relations:
            info = rels.get(name)
            vector.append(float(info["count"]) if info else 0.0)
            vector.append(math.log10(1.0 + float(info["rows"])) if info else 0.0)
        vector.append(math.log10(1.0 + float(entry.get("total_cost") or 0.0)))
        vector.append(math.log10(1.0 + float(entry.get("plan_rows") or 0.0)))
        return vector

    def fit(self, entries: Iterable[dict]) -> "FeatureSpace":
        rows = [self.raw(entry) for entry in entries]
        if not rows:
            raise ValueError("feature space needs at least one query")
        dims = len(rows[0])
        self.mean = [sum(r[i] for r in rows) / len(rows) for i in range(dims)]
        self.std = [
            max(0.5, math.sqrt(sum((r[i] - self.mean[i]) ** 2 for r in rows) / len(rows)))
            for i in range(dims)
        ]
        return self

    def vector(self, entry: dict) -> list[float]:
        if self.mean is None or self.std is None:
            raise RuntimeError("fit the feature space first")
        return [(v - m) / s for v, m, s in zip(self.raw(entry), self.mean, self.std)]


def sq_distance(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) / max(len(a), 1)


def calibrate_lambda(vectors: list[list[float]], scale: float = 1.0) -> float:
    """DP-means style cluster penalty: the median pairwise squared distance of the warm
    queries, times scale.  (The nearest-neighbour median is ~0 when a template repeats,
    which opens a cluster for almost every arrival.)"""
    pairs = sorted(sq_distance(a, b) for i, a in enumerate(vectors) for b in vectors[i + 1:])
    median = pairs[len(pairs) // 2] if pairs else 1.0
    return max(median, 1e-3) * scale


# ---------------------------------------------------------------- shift test
def ks_statistic(a: list[float], b: list[float]) -> float:
    a, b = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    return d


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic two-sample Kolmogorov-Smirnov p-value."""
    if n == 0 or m == 0:
        return 1.0
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    if lam < 1e-3:
        return 1.0
    total = sum(2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return min(1.0, max(0.0, total))


def feature_shift(current: list[list[float]], previous: list[list[float]],
                  alpha: float = 0.05) -> bool:
    """Per-feature KS tests with Bonferroni correction (ShiftHandler section 4)."""
    if not current or not previous:
        return False
    dims = len(current[0])
    varying = [
        d for d in range(dims)
        if len({round(v[d], 9) for v in current} | {round(v[d], 9) for v in previous}) > 1
    ]
    if not varying:
        return False
    threshold = alpha / len(varying)
    for d in varying:
        stat = ks_statistic([v[d] for v in current], [v[d] for v in previous])
        if ks_pvalue(stat, len(current), len(previous)) < threshold:
            return True
    return False


# ---------------------------------------------------------------- clustering
def _rng(seed: int, arrival: int, salt: str) -> random.Random:
    return random.Random(f"{seed}:{arrival}:{salt}")


@dataclass
class Arrival:
    query_id: str
    arrival: int
    vector: list[float]
    stake_ms: float          # runtime at stake: max - min measured fixed-action cost
    regret_ms: Optional[float] = None  # learned cost - best fixed cost (prequential)

    @property
    def regret_rate(self) -> Optional[float]:
        if self.regret_ms is None:
            return None
        return min(1.0, max(0.0, self.regret_ms) / max(self.stake_ms, 1.0))


class ODMedoids:
    """Online DP-Medoids (Meyerson's online facility location), optionally weighted."""

    def __init__(self, lam: float, *, seed: int, weighted: bool = False,
                 mean_stake: float = 1.0, weight_clip: tuple[float, float] = (0.05, 20.0)):
        self.lam = lam
        self.seed = seed
        self.weighted = weighted
        self.mean_stake = max(mean_stake, 1e-9)
        self.weight_clip = weight_clip
        self.centers: list[tuple[str, list[float]]] = []

    def weight(self, item: Arrival) -> float:
        if not self.weighted:
            return 1.0
        low, high = self.weight_clip
        return min(high, max(low, item.stake_ms / self.mean_stake))

    def assign(self, item: Arrival) -> tuple[bool, int]:
        """Return (opened a new cluster, cluster id)."""
        if not self.centers:
            self.centers.append((item.query_id, item.vector))
            return True, 0
        distances = [sq_distance(item.vector, c[1]) for c in self.centers]
        nearest = min(range(len(distances)), key=distances.__getitem__)
        probability = min(1.0, self.weight(item) * distances[nearest] / self.lam)
        if _rng(self.seed, item.arrival, "open").random() < probability:
            self.centers.append((item.query_id, item.vector))
            return True, len(self.centers) - 1
        return False, nearest


# ---------------------------------------------------------------- buffers
@dataclass
class _Cluster:
    center: Optional[str] = None           # stored center query (None once evicted)
    members: list[str] = field(default_factory=list)  # stored non-center queries
    noncenters_seen: int = 0

    def size(self) -> int:
        return len(self.members) + (1 if self.center else 0)


class ClusterBuffer:
    """CBP / LWP / NeurQO regret buffer over ODMedoids clusters, capacity in queries."""

    POPULATIONS = ("cbp", "lwp", "regret")

    def __init__(self, capacity: int, clustering: ODMedoids, *, population: str = "cbp",
                 seed: int = 0, regret_floor: float = 0.1, stake_half_life: float = 300.0,
                 regret_step: float = 0.5, regret_prior: float = 0.5):
        if population not in self.POPULATIONS:
            raise ValueError(f"unknown population: {population}")
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.odm = clustering
        self.population = population
        self.seed = seed
        self.clusters: dict[int, _Cluster] = {}
        self.cluster_of: dict[str, int] = {}
        self.items: dict[str, Arrival] = {}
        self.centers_created = 0
        self.losses: dict[str, float] = {}
        # regret population state
        self.regret_floor = regret_floor
        self.decay = 0.5 ** (1.0 / max(stake_half_life, 1e-9))  # per arrival
        self.regret_step = regret_step
        self.regret_prior = regret_prior
        self.stake_mass: dict[int, float] = {}
        self.mass_time: dict[int, int] = {}
        self.regret_rate: dict[int, float] = {}
        self.clock = 0

    # ------------------------------------------------------------ bookkeeping
    def stored(self) -> list[str]:
        ids = []
        for cluster in self.clusters.values():
            if cluster.center:
                ids.append(cluster.center)
            ids.extend(cluster.members)
        return ids

    def __len__(self) -> int:
        return sum(c.size() for c in self.clusters.values())

    def _store(self, item: Arrival, cid: int, as_center: bool) -> None:
        cluster = self.clusters.setdefault(cid, _Cluster())
        if as_center:
            cluster.center = item.query_id
        else:
            cluster.members.append(item.query_id)
        self.cluster_of[item.query_id] = cid
        self.items[item.query_id] = item

    def _remove(self, query_id: str) -> None:
        cluster = self.clusters[self.cluster_of[query_id]]
        if cluster.center == query_id:
            cluster.center = None
        else:
            cluster.members.remove(query_id)

    def _largest(self) -> list[int]:
        sizes = {cid: c.size() for cid, c in self.clusters.items() if c.size()}
        top = max(sizes.values())
        return sorted(cid for cid, size in sizes.items() if size == top)

    def _loss(self, query_id: str) -> float:
        if query_id in self.losses:
            return max(self.losses[query_id], 1e-6)
        known = list(self.losses.values())
        return max(sum(known) / len(known), 1e-6) if known else 1.0

    def _cluster_loss(self, cid: int) -> float:
        cluster = self.clusters[cid]
        ids = cluster.members + ([cluster.center] if cluster.center else [])
        return sum(self._loss(q) for q in ids) / max(len(ids), 1)

    @staticmethod
    def _pick(rng: random.Random, options: list, weights: list[float]):
        total = sum(weights)
        if total <= 0:
            return rng.choice(options)
        x = rng.random() * total
        for option, weight in zip(options, weights):
            x -= weight
            if x <= 0:
                return option
        return options[-1]

    # ------------------------------------------------------------ insertion
    def insert(self, item: Arrival) -> None:
        self.clock += 1
        is_center, cid = self.odm.assign(item)
        if is_center:
            self.centers_created += 1
            self.clusters.setdefault(cid, _Cluster())
        else:
            self.clusters.setdefault(cid, _Cluster()).noncenters_seen += 1
        self._observe(item, cid)
        if self.population == "regret":
            self._store(item, cid, as_center=is_center)
            while len(self) > self.capacity:
                self._regret_evict(_rng(self.seed, item.arrival, f"evict{len(self)}"))
            return
        if len(self) < self.capacity:
            self._store(item, cid, as_center=is_center)
            return
        rng = _rng(self.seed, item.arrival, "store")
        if is_center:
            self._assign_center(item, cid, rng)
        else:
            self._assign_noncenter(item, cid, rng)

    def _assign_center(self, item: Arrival, cid: int, rng: random.Random) -> None:
        """RS_ASSIGN_CENTER (Algorithm 3); LWP weights removals by 1 / loss."""
        with_members = [c for c, cl in self.clusters.items() if cl.members]
        if with_members:
            if self.population == "lwp":
                victim_cluster = self._pick(
                    rng, with_members, [1.0 / self._cluster_loss(c) for c in with_members])
            else:
                victim_cluster = self._largest_with_members(rng)
            self._remove(rng.choice(self.clusters[victim_cluster].members))
            self._store(item, cid, as_center=True)
            return
        centers = [c.center for c in self.clusters.values() if c.center]
        if self.population == "lwp":
            # Remove one of the stored centers or the new one, inversely to loss.
            options = centers + [item.query_id]
            weights = [1.0 / self._loss(q) for q in centers] + [1.0 / self._loss(item.query_id)]
            victim = self._pick(rng, options, weights)
            if victim != item.query_id:
                self._remove(victim)
                self._store(item, cid, as_center=True)
            return
        if rng.random() < len(centers) / max(self.centers_created, 1):
            self._remove(rng.choice(centers))
            self._store(item, cid, as_center=True)

    def _largest_with_members(self, rng: random.Random) -> int:
        sizes = {c: cl.size() for c, cl in self.clusters.items() if cl.members}
        top = max(sizes.values())
        return rng.choice(sorted(c for c, s in sizes.items() if s == top))

    def _assign_noncenter(self, item: Arrival, cid: int, rng: random.Random) -> None:
        """RS_ASSIGN_NONCENTER; LWP picks the victim cluster inversely to its mean loss."""
        cluster = self.clusters[cid]
        if self.population == "lwp":
            with_members = [c for c, cl in self.clusters.items() if cl.members]
            if not with_members:
                return
            victim_cluster = self._pick(
                rng, with_members, [1.0 / self._cluster_loss(c) for c in with_members])
            if victim_cluster != cid:
                self._remove(rng.choice(self.clusters[victim_cluster].members))
                self._store(item, cid, as_center=False)
                return
        largest = self._largest()
        if self.population == "cbp" and cid not in largest:
            with_members = [c for c, cl in self.clusters.items() if cl.members]
            if not with_members:
                return
            if self.population == "lwp":
                victim_cluster = self._pick(
                    rng, with_members, [1.0 / self._cluster_loss(c) for c in with_members])
            else:
                victim_cluster = self._largest_with_members(rng)
            self._remove(rng.choice(self.clusters[victim_cluster].members))
            self._store(item, cid, as_center=False)
            return
        if cluster.members and rng.random() < len(cluster.members) / max(cluster.noncenters_seen, 1):
            self._remove(rng.choice(cluster.members))
            self._store(item, cid, as_center=False)

    # ------------------------------------------------------------ regret population
    def _observe(self, item: Arrival, cid: int) -> None:
        if self.population != "regret":
            return
        last = self.mass_time.get(cid, self.clock)
        mass = self.stake_mass.get(cid, 0.0) * self.decay ** (self.clock - last)
        self.stake_mass[cid] = mass + item.stake_ms
        self.mass_time[cid] = self.clock
        rate = item.regret_rate
        if cid not in self.regret_rate:
            self.regret_rate[cid] = self.regret_prior if rate is None else rate
        elif rate is not None:
            self.regret_rate[cid] += self.regret_step * (rate - self.regret_rate[cid])

    def cluster_value(self, cid: int) -> float:
        mass = self.stake_mass.get(cid, 0.0) * self.decay ** (self.clock - self.mass_time.get(cid, self.clock))
        return mass * (self.regret_floor + self.regret_rate.get(cid, self.regret_prior))

    def quotas(self) -> dict[int, int]:
        """One slot per cluster by value (center priority), then greedy maximization of
        sum_c M_c * log(1 + n_c), which is optimal for this separable concave utility."""
        available = {cid: c.size() for cid, c in self.clusters.items() if c.size()}
        quota = {cid: 0 for cid in available}
        values = {cid: max(self.cluster_value(cid), 1e-12) for cid in available}
        slots = min(self.capacity, sum(available.values()))
        for cid in sorted(available, key=lambda c: (-values[c], c))[:slots]:
            quota[cid] = 1
        for _ in range(slots - sum(quota.values())):
            best = max(
                (cid for cid in available if quota[cid] < available[cid]),
                key=lambda c: (values[c] * (math.log(2 + quota[c]) - math.log(1 + quota[c])), -c),
            )
            quota[best] += 1
        return quota

    def _regret_evict(self, rng: random.Random) -> None:
        quota = self.quotas()
        excess = {cid: self.clusters[cid].size() - quota.get(cid, 0)
                  for cid in self.clusters if self.clusters[cid].size()}
        cid = max(excess, key=lambda c: (excess[c], -self.cluster_value(c), c))
        cluster = self.clusters[cid]
        if cluster.members:
            # Keep the queries with the most runtime at stake; ties go to the newest.
            victim = min(cluster.members,
                         key=lambda q: (self.items[q].stake_ms, self.items[q].arrival))
        else:
            victim = cluster.center
        self._remove(victim)


# ---------------------------------------------------------------- unlimited history
class HistoryClusters:
    """ODMedoids over an unlimited history: every query is kept with its cluster id."""

    def __init__(self, clustering: ODMedoids):
        self.odm = clustering
        self.items: dict[str, Arrival] = {}
        self.cluster_of: dict[str, int] = {}
        self.members: dict[int, list[str]] = {}

    def insert(self, item: Arrival) -> None:
        _, cid = self.odm.assign(item)
        self.items[item.query_id] = item
        self.cluster_of[item.query_id] = cid
        self.members.setdefault(cid, []).append(item.query_id)


def select_replay(history: HistoryClusters, risk: dict[str, float], budget: int, *,
                  exclude: Iterable[str] = (), coverage: bool = True,
                  risk_fraction: float = 1.0) -> list[str]:
    """Pick at most ``budget`` history queries to retrain on with the current batch.

    ``risk`` is the current policy's expected runtime above the best measured action
    per query (``diagnose_replay_risk``).  With ``coverage``, each cluster first
    contributes one representative (its riskiest query, ties to the larger stake), so
    regions the model has mastered stay anchored against forgetting; clusters are
    served in order of their risk mass, then stake mass.  The remaining slots go to the
    riskiest queries until the selection holds ``risk_fraction`` of the total risk.
    """
    excluded = set(exclude)
    candidates = [q for q in history.items if q not in excluded]
    if budget <= 0 or not candidates:
        return []

    def key(q: str) -> tuple[float, float, int]:
        item = history.items[q]
        return (risk.get(q, 0.0), item.stake_ms, item.arrival)

    selected: list[str] = []
    if coverage:
        groups: dict[int, list[str]] = {}
        for q in candidates:
            groups.setdefault(history.cluster_of[q], []).append(q)
        ranked = sorted(groups.values(), key=lambda qs: (
            -sum(risk.get(q, 0.0) for q in qs),
            -sum(history.items[q].stake_ms for q in qs), min(history.items[q].arrival for q in qs)))
        selected = [max(qs, key=key) for qs in ranked[:budget]]
    total = sum(risk.get(q, 0.0) for q in candidates)
    covered = sum(risk.get(q, 0.0) for q in selected)
    chosen = set(selected)
    for q in sorted(candidates, key=key, reverse=True):
        if len(selected) >= budget or risk.get(q, 0.0) <= 0.0 \
                or covered >= risk_fraction * total * (1.0 - 1e-9):
            break
        if q in chosen:
            continue
        selected.append(q)
        chosen.add(q)
        covered += risk.get(q, 0.0)
    return sorted(selected, key=lambda q: history.items[q].arrival)


# ---------------------------------------------------------------- trigger
@dataclass
class RetrainTrigger:
    """Retrain on feature shift, high window regret, or after max_skip windows.

    ``signals`` selects the enabled triggers; ``("shift", "periodic")`` is ShiftHandler's
    model policy engine (periodic training plus training on a detected workload shift).
    ``"followup"`` retrains once more on the window right after a shift-triggered retrain:
    that retrain saw only one window of the new workload.
    """

    regret_threshold: float = 0.25
    max_skip: int = 4
    alpha: float = 0.05
    signals: tuple[str, ...] = ("shift", "regret", "periodic")

    def decide(self, *, current: list[list[float]], reference: list[list[float]],
               window_regret_ms: float, window_stake_ms: float,
               skipped: int, last_reasons: tuple[str, ...] | list[str] = ()) -> tuple[bool, list[str]]:
        reasons = []
        if "shift" in self.signals and feature_shift(current, reference, self.alpha):
            reasons.append("shift")
        if ("regret" in self.signals and window_stake_ms > 0
                and window_regret_ms / window_stake_ms > self.regret_threshold):
            reasons.append("regret")
        if "followup" in self.signals and skipped == 0 and "shift" in last_reasons:
            reasons.append("followup")
        if "periodic" in self.signals and skipped + 1 >= self.max_skip:
            reasons.append("periodic")
        return bool(reasons), reasons
