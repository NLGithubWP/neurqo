#!/usr/bin/env python3
"""Generate the STATS online-training candidate pool (TKDE task 2, offline step).

Each candidate keeps the join graph of one STATS-CEB template and redraws its
filters.  Constants come from the PostgreSQL column statistics in the catalog
snapshot (MCVs plus the equi-depth histogram), so a target single-column
selectivity maps to a constant without touching the database.  Optionally one
filter is dropped or one filter on another filterable column is added.

Output: one JSON line per candidate with the SQL, the template, the base query,
the selectivity regime and the per-filter target selectivities.

    python3 scripts/reproduce/neurqo/enhanced_online_workload.py generate --count 2000 \
        --out results/training/enhanced_workload_explore/online/candidates.jsonl \
        --materialize workloads/query_stats_online
    ... gate-sample --candidates <jsonl> --out gate_ids.json
    ... stream --candidates <jsonl> --kept kept_ids.json --out stream.json
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[3]
QUERY_DIR = ROOT / "workloads" / "query_stats"
CATALOG = ROOT / "results/benchmark/tkde/config/enhanced_stats_catalog.json"
SEED = 20261211

ALIASES = {"b": "badges", "c": "comments", "p": "posts", "ph": "posthistory",
           "pl": "postlinks", "t": "tags", "u": "users", "v": "votes"}
EQUALITY_COLUMNS = {("c", "Score"), ("p", "PostTypeId"), ("ph", "PostHistoryTypeId"),
                    ("pl", "LinkTypeId"), ("v", "VoteTypeId")}
# Selectivity regimes for one filter (fraction of non-null rows kept).
REGIMES = {
    "narrow": ("log", 0.002, 0.15),
    "medium": ("log", 0.05, 0.6),
    "wide": ("lin", 0.4, 1.0),
}
FILTER_RE = re.compile(r"^(\w+)\.(\w+)\s*(<=|>=|=)\s*('[^']*'::timestamp|-?\d+)$")
JOIN_RE = re.compile(r"^\w+\.\w+\s*=\s*\w+\.\w+$")


def _parse_array(text):
    if text in (None, "None"):
        return []
    if isinstance(text, list):
        return [float(x) for x in text]
    text = str(text).strip()
    if text.startswith("["):
        return [float(x) for x in json.loads(text)]
    body = text[1:-1]
    return [x.strip().strip('"') for x in re.findall(r'"[^"]*"|[^,]+', body)]


def _to_number(value: str, is_time: bool) -> float:
    if is_time:
        return datetime.strptime(value[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    return float(value)


class ColumnDistribution:
    """Sampled value distribution of the non-null rows of one column."""

    def __init__(self, stat: dict, rng: random.Random, samples: int = 20000):
        self.is_time = stat["data_type"].startswith("timestamp")
        null_frac = float(stat["null_frac"] or 0.0)
        mcv = [_to_number(v, self.is_time) for v in _parse_array(stat["most_common_vals"])]
        freqs = _parse_array(stat["most_common_freqs"]) if mcv else []
        hist = [_to_number(v, self.is_time) for v in _parse_array(stat["histogram_bounds"])]
        nonnull = max(1.0 - null_frac, 1e-9)
        mcv_mass = sum(freqs) / nonnull
        hist_mass = max(0.0, 1.0 - mcv_mass) if len(hist) > 1 else 0.0
        self.mcv = list(zip(mcv, [f / nonnull for f in freqs]))
        values = []
        for _ in range(samples):
            u = rng.random() * (mcv_mass + hist_mass)
            if u < mcv_mass or hist_mass == 0.0:
                values.append(self._pick_mcv(rng))
            else:
                k = rng.randrange(len(hist) - 1)
                lo, hi = hist[k], hist[k + 1]
                x = lo + (hi - lo) * rng.random()
                values.append(x if self.is_time else float(round(x)))
        self.values = sorted(values)

    def _pick_mcv(self, rng):
        u, acc = rng.random() * sum(f for _, f in self.mcv), 0.0
        for v, f in self.mcv:
            acc += f
            if u <= acc:
                return v
        return self.mcv[-1][0]

    def quantile(self, q: float) -> float:
        q = min(max(q, 0.0), 1.0)
        return self.values[min(int(q * len(self.values)), len(self.values) - 1)]

    def fraction_le(self, x: float) -> float:
        return bisect.bisect_right(self.values, x) / len(self.values)

    def fraction_ge(self, x: float) -> float:
        return 1.0 - bisect.bisect_left(self.values, x) / len(self.values)

    def literal(self, x: float) -> str:
        if self.is_time:
            return "'" + datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + "'::timestamp"
        return str(int(x))


def load_templates():
    manifest = json.loads((QUERY_DIR / "manifest.json").read_text())["queries"]
    templates = defaultdict(list)
    for name, meta in sorted(manifest.items()):
        sql = (QUERY_DIR / f"{name}.sql").read_text().strip().rstrip(";")
        head, where = sql.split(" WHERE ", 1)
        conjuncts = [x.strip() for x in re.split(r"\bAND\b", where)]
        joins = [x for x in conjuncts if JOIN_RE.match(x)]
        filters = []
        for x in conjuncts:
            if x in joins:
                continue
            m = FILTER_RE.match(x)
            if not m:
                raise ValueError(f"unparsed filter in {name}: {x}")
            filters.append((m.group(1), m.group(2), m.group(3)))
        templates[meta["template"]].append({"name": name, "head": head, "joins": joins, "filters": filters})
    return templates


def filter_pool(templates):
    """Filterable columns per alias, with the CamelCase spelling STATS-CEB uses."""
    pool = defaultdict(set)
    for queries in templates.values():
        for q in queries:
            for alias, col, _ in q["filters"]:
                pool[alias].add(col)
    return pool


def draw_selectivity(rng, regime):
    kind, lo, hi = REGIMES[regime]
    if kind == "log":
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return rng.uniform(lo, hi)


def make_filter(alias, col, ops, dist, rng, regime):
    """Return (sql_conjuncts, achieved_selectivity) for one column."""
    if (alias, col) in EQUALITY_COLUMNS or ops == {"="}:
        if rng.random() < 0.7:
            value = dist._pick_mcv(rng)
        else:
            value = rng.choice(dist.mcv)[0]
        sel = dict(dist.mcv).get(value, 0.0)
        return [f"{alias}.{col}={dist.literal(value)}"], sel
    s = draw_selectivity(rng, regime)
    if ops == {">=", "<="}:
        start = rng.uniform(0.0, 1.0 - s)
        lo, hi = dist.quantile(start), dist.quantile(start + s)
        sel = max(0.0, dist.fraction_le(hi) - (1.0 - dist.fraction_ge(lo)))
        return [f"{alias}.{col}>={dist.literal(lo)}", f"{alias}.{col}<={dist.literal(hi)}"], sel
    if ops == {">="}:
        c = dist.quantile(1.0 - s)
        return [f"{alias}.{col}>={dist.literal(c)}"], dist.fraction_ge(c)
    c = dist.quantile(s)
    return [f"{alias}.{col}<={dist.literal(c)}"], dist.fraction_le(c)


def generate(count, seed, p_drop, p_add):
    rng = random.Random(seed)
    templates = load_templates()
    pool = filter_pool(templates)
    stats = json.loads(CATALOG.read_text())["column_statistics"]
    stat_by_col = {(s["table_name"], s["column_name"]): s for s in stats}
    dists = {}

    def dist_for(alias, col):
        key = (ALIASES[alias], col.lower())
        if key not in dists:
            dists[key] = ColumnDistribution(stat_by_col[key], random.Random(f"{seed}:{key}"))
        return dists[key]

    names = sorted(templates)
    out, seen = [], set()
    attempts = 0
    while len(out) < count and attempts < count * 20:
        attempts += 1
        template = names[len(out) % len(names)] if rng.random() < 0.5 else rng.choice(names)
        base = rng.choice(templates[template])
        regime = rng.choice(sorted(REGIMES))
        aliases_in_query = [a for a in ALIASES if re.search(rf"\bas {a}\b", base["head"])]
        columns = defaultdict(set)
        for alias, col, op in base["filters"]:
            columns[(alias, col)].add(op)
        edit = None
        if len(columns) > 1 and rng.random() < p_drop:
            del columns[rng.choice(sorted(columns))]
            edit = "drop"
        elif rng.random() < p_add:
            free = [(a, c) for a in aliases_in_query for c in sorted(pool[a]) if (a, c) not in columns]
            if free:
                alias, col = rng.choice(free)
                form = "=" if (alias, col) in EQUALITY_COLUMNS else rng.choice([">=", "<=", "range"])
                columns[(alias, col)] = {">=", "<="} if form == "range" else {form}
                edit = "add"
        conjuncts, selectivities = [], {}
        for (alias, col), ops in sorted(columns.items()):
            if ops == {"=", ">="} or ops == {"=", "<="}:
                ops = {"="}
            sql_parts, sel = make_filter(alias, col, ops, dist_for(alias, col), rng, regime)
            conjuncts += sql_parts
            selectivities[f"{alias}.{col}"] = round(sel, 6)
        sql = f"{base['head']} WHERE " + " AND ".join(base["joins"] + conjuncts) + ";"
        digest = hashlib.sha256(sql.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append({
            "name": f"o{template[1:]}_{len(out):04d}",
            "template": template,
            "base_query": base["name"],
            "regime": regime,
            "edit": edit,
            "num_relations": base["head"].count(" as "),
            "filter_selectivity": selectivities,
            "sha256": digest,
            "sql": sql,
        })
    return out


def materialize(rows, directory: Path):
    """Write one SQL file per candidate plus the manifest the workload registry reads."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"database": "enhanced_stats", "source": "enhanced_online_workload.py generate",
                "queries": {}}
    for row in rows:
        (directory / f"{row['name']}.sql").write_text(row["sql"] + "\n")
        manifest["queries"][row["name"]] = {
            k: row[k] for k in ("template", "base_query", "regime", "edit", "num_relations", "sha256")
        }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def gate_sample(rows, size, seed):
    """Template- and regime-stratified sample for the headroom gate."""
    rng = random.Random(seed)
    cells = defaultdict(list)
    for row in rows:
        cells[(row["template"], row["regime"])].append(row["name"])
    for names in cells.values():
        rng.shuffle(names)
    chosen, depth = [], 0
    while len(chosen) < size:
        layer = [names[depth] for _, names in sorted(cells.items()) if depth < len(names)]
        if not layer:
            break
        rng.shuffle(layer)
        chosen += layer[: size - len(chosen)]
        depth += 1
    return sorted(chosen)


def template_groups(rows, seed):
    """Split templates into three drift groups, stratified by join size."""
    rng = random.Random(seed)
    by_size = defaultdict(set)
    for row in rows:
        by_size[row["num_relations"]].add(row["template"])
    groups, turn = {}, 0
    for size in sorted(by_size):
        templates = sorted(by_size[size])
        rng.shuffle(templates)
        for template in templates:
            groups[template] = "ABC"[turn % 3]
            turn += 1
    return groups


def build_stream(rows, kept, *, seed, warm, window, phase_size):
    """Five drift phases: A, B, C, A again (recurrence), then all groups mixed."""
    rng = random.Random(seed)
    groups = template_groups(rows, seed)
    pools = defaultdict(list)
    for row in rows:
        if row["name"] in kept:
            pools[groups[row["template"]]].append(row["name"])
    for names in pools.values():
        rng.shuffle(names)
    phases = []
    for label, group in (("P1:A", "A"), ("P2:B", "B"), ("P3:C", "C"), ("P4:A", "A")):
        phases.append((label, [pools[group].pop() for _ in range(min(phase_size, len(pools[group])))]))
    mixed = [name for group in "ABC" for name in pools[group]]
    rng.shuffle(mixed)
    phases.append(("P5:mixed", mixed[:phase_size]))
    order = [(label, name) for label, names in phases for name in names]
    warm_ids = [name for _, name in order[:warm]]
    rest = order[warm:]
    windows = [rest[i:i + window] for i in range(0, len(rest), window)]
    windows = [w for w in windows if len(w) == window]
    template = {row["name"]: row["template"] for row in rows}
    return {
        "seed": seed, "warm": warm_ids, "window": window,
        "windows": [[name for _, name in w] for w in windows],
        "phase_of_window": [w[0][0] for w in windows],
        "template_groups": groups,
        "templates": {name: template[name] for name in kept},
        "phase_sizes": {label: len(names) for label, names in phases},
    }


def load_rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--count", type=int, default=2000)
    gen.add_argument("--seed", type=int, default=SEED)
    gen.add_argument("--p-drop", type=float, default=0.2)
    gen.add_argument("--p-add", type=float, default=0.3)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--materialize", type=Path, help="workloads/query_stats_online")
    gate = sub.add_parser("gate-sample")
    gate.add_argument("--candidates", type=Path, required=True)
    gate.add_argument("--size", type=int, default=300)
    gate.add_argument("--seed", type=int, default=SEED)
    gate.add_argument("--out", type=Path, required=True)
    st = sub.add_parser("stream")
    st.add_argument("--candidates", type=Path, required=True)
    st.add_argument("--kept", type=Path, required=True, help="JSON list of query ids that passed the PG filter")
    st.add_argument("--seed", type=int, default=SEED)
    st.add_argument("--warm", type=int, default=100)
    st.add_argument("--window", type=int, default=50)
    st.add_argument("--phase-size", type=int, default=200)
    st.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        rows = generate(args.count, args.seed, args.p_drop, args.p_add)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        if args.materialize:
            materialize(rows, args.materialize)
        by_regime = defaultdict(int)
        for row in rows:
            by_regime[row["regime"]] += 1
        print(f"wrote {len(rows)} candidates to {args.out}; templates={len({r['template'] for r in rows})}; "
              f"regimes={dict(by_regime)}")
    elif args.command == "gate-sample":
        ids = gate_sample(load_rows(args.candidates), args.size, args.seed)
        args.out.write_text(json.dumps(ids) + "\n")
        print(f"gate sample: {len(ids)} queries -> {args.out}")
    else:
        rows = load_rows(args.candidates)
        kept = set(json.loads(args.kept.read_text()))
        plan = build_stream(rows, kept, seed=args.seed, warm=args.warm, window=args.window,
                            phase_size=args.phase_size)
        args.out.write_text(json.dumps(plan, indent=1) + "\n")
        print(f"stream: warm={len(plan['warm'])} windows={len(plan['windows'])} phases={plan['phase_sizes']}")


if __name__ == "__main__":
    main()
