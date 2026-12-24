#!/usr/bin/env python3
"""Generate online-training query pools for JOB and STACK (TKDE buffer study).

Each candidate keeps the join graph, projections and join predicates of one
benchmark query and redraws its filter constants from the PostgreSQL column
statistics in a catalog snapshot (MCVs plus histogram bounds), like the STATS
generator in ``enhanced_online_workload.py``:

* ``col = c`` / ``col <> c``: a value from the column's MCVs or histogram bounds;
* ``col IN (...)``: a list of about the same length from the same pool;
* ``col LIKE/ILIKE/NOT LIKE p``: a pattern used on the same column elsewhere in
  the benchmark;
* ``col < c``, ``>``, ``<=``, ``>=``, ``BETWEEN``: a constant (or range) for a
  target selectivity drawn from the query's regime (narrow / medium / wide).

Joins, NULL tests and predicates with non-constant right-hand sides are kept.
The output rows have the fields the STATS tooling uses (name, template,
base_query, regime, num_relations, sha256, sql), so ``gate-sample`` and
``stream`` work the same way.

    python3 scripts/reproduce/neurqo/enhanced_online_generic.py generate --dataset job \
        --count 2000 --out <dir>/candidates.jsonl --materialize workloads/query_job_online
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

from pglast import ast, parse_sql
from pglast.enums import A_Expr_Kind
from pglast.stream import RawStream

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enhanced_online_workload import (  # noqa: E402
    REGIMES,
    _parse_array,
    build_stream,
    draw_selectivity,
    gate_sample,
)

ROOT = Path(__file__).resolve().parents[3]
EXPLORE = ROOT / "results/benchmark/tkde"
DATASETS = {
    "job": {"dir": "query_job", "database": "imdb_ori",
            "catalog": EXPLORE / "train/enhanced_job_batchedcs_rap200i16/catalog.json",
            "template": lambda name: re.match(r"(\d+)", name).group(1)},
    "stack": {"dir": "query_stack", "database": "so",
              "catalog": EXPLORE / "train/enhanced_stack_batchedcs_rap200i16/catalog.json",
              "template": lambda name: name.split("_")[0]},
}
SEED = 20261212
NUMERIC = ("integer", "bigint", "smallint", "numeric", "real", "double precision")
TIME = ("timestamp", "date")


def _is_numeric(data_type: str) -> bool:
    return data_type.startswith(NUMERIC)


def _is_time(data_type: str) -> bool:
    return data_type.startswith(TIME)


def _to_number(value: str, data_type: str) -> float:
    if _is_time(data_type):
        text = value.strip('"')
        fmt = "%Y-%m-%d %H:%M:%S" if len(text) >= 19 else "%Y-%m-%d"
        return datetime.strptime(text[:19], fmt).replace(tzinfo=timezone.utc).timestamp()
    return float(value)


class Column:
    """Value pool (MCVs + histogram bounds) and an ordered sample for quantiles."""

    def __init__(self, stat: dict, rng: random.Random, samples: int = 20000):
        self.data_type = stat["data_type"]
        self.ordered = _is_numeric(self.data_type) or _is_time(self.data_type)
        null_frac = float(stat.get("null_frac") or 0.0)
        nonnull = max(1.0 - null_frac, 1e-9)
        mcv = [str(v) for v in _parse_array(stat.get("most_common_vals"))]
        freqs = [float(f) for f in _parse_array(stat.get("most_common_freqs"))] if mcv else []
        hist = [str(v) for v in _parse_array(stat.get("histogram_bounds"))]
        mcv_mass = min(1.0, sum(freqs) / nonnull)
        hist_weight = (1.0 - mcv_mass) / len(hist) if hist else 0.0
        self.pool = [(v, f / nonnull) for v, f in zip(mcv, freqs)] + [(v, hist_weight) for v in hist]
        self.pool = [(v, w) for v, w in self.pool if w > 0 and v != ""]
        self.values: list[float] = []
        if self.ordered:
            numbers = [(_to_number(v, self.data_type), w) for v, w in self.pool]
            hist_numbers = [_to_number(v, self.data_type) for v in hist]
            for _ in range(samples):
                if hist_numbers and len(hist_numbers) > 1 and rng.random() >= mcv_mass:
                    k = rng.randrange(len(hist_numbers) - 1)
                    lo, hi = hist_numbers[k], hist_numbers[k + 1]
                    self.values.append(lo + (hi - lo) * rng.random())
                elif numbers:
                    self.values.append(_weighted(rng, numbers))
            self.values.sort()

    def usable(self) -> bool:
        return bool(self.pool) and (not self.ordered or bool(self.values))

    def pick(self, rng: random.Random, k: int = 1) -> list[str]:
        """k distinct pool values, sampled without replacement by sqrt(weight)."""
        options = list(self.pool)
        chosen = []
        while options and len(chosen) < k:
            value = _weighted(rng, [(i, math.sqrt(w)) for i, (_, w) in enumerate(options)])
            chosen.append(options.pop(int(value))[0])
        return chosen

    def quantile(self, q: float) -> float:
        q = min(max(q, 0.0), 1.0)
        return self.values[min(int(q * len(self.values)), len(self.values) - 1)]

    def constant(self, x: float):
        if _is_time(self.data_type):
            return ast.A_Const(val=ast.String(
                sval=datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")))
        if self.data_type.startswith(("numeric", "real", "double")):
            return ast.A_Const(val=ast.Float(fval=f"{x:.4f}"))
        return ast.A_Const(val=ast.Integer(ival=int(round(x))))

    def value_constant(self, text: str):
        if self.ordered and not _is_time(self.data_type):
            return self.constant(float(text))
        return ast.A_Const(val=ast.String(sval=text))


def _weighted(rng: random.Random, items):
    total = sum(w for _, w in items)
    x = rng.random() * total
    for value, weight in items:
        x -= weight
        if x <= 0:
            return value
    return items[-1][0]


# ---------------------------------------------------------------- parsing
def _aliases(stmt) -> dict[str, str]:
    out = {}
    for item in stmt.fromClause or ():
        if isinstance(item, ast.RangeVar):
            out[item.alias.aliasname if item.alias else item.relname] = item.relname
    return out


def _column(node, aliases):
    if not isinstance(node, ast.ColumnRef):
        return None
    parts = [f.sval for f in node.fields if isinstance(f, ast.String)]
    if len(parts) != 2 or parts[0] not in aliases:
        return None
    return aliases[parts[0]], parts[1]


def _is_const(node) -> bool:
    return isinstance(node, ast.A_Const)


def filter_predicates(stmt):
    """Yield (A_Expr node, (table, column), kind) for constant filters in WHERE."""
    aliases = _aliases(stmt)

    def walk(node):
        if isinstance(node, ast.BoolExpr):
            for arg in node.args:
                yield from walk(arg)
        elif isinstance(node, ast.A_Expr):
            column = _column(node.lexpr, aliases)
            if column is None:
                return
            kind = A_Expr_Kind(node.kind)
            op = node.name[0].sval if node.name else ""
            rhs = node.rexpr
            if kind == A_Expr_Kind.AEXPR_OP and _is_const(rhs) and op in ("=", "<>"):
                yield node, column, "eq"
            elif kind == A_Expr_Kind.AEXPR_OP and _is_const(rhs) and op in ("<", "<=", ">", ">="):
                yield node, column, "range"
            elif kind == A_Expr_Kind.AEXPR_IN and isinstance(rhs, (list, tuple)) \
                    and all(_is_const(x) for x in rhs):
                yield node, column, "in"
            elif kind in (A_Expr_Kind.AEXPR_LIKE, A_Expr_Kind.AEXPR_ILIKE) and _is_const(rhs):
                yield node, column, f"like:{kind.name}:{op}"
            elif kind == A_Expr_Kind.AEXPR_BETWEEN and isinstance(rhs, (list, tuple)) \
                    and all(_is_const(x) for x in rhs):
                yield node, column, "between"

    if stmt.whereClause is not None:
        yield from walk(stmt.whereClause)


def _const_text(node) -> str:
    val = node.val
    for attr in ("sval", "ival", "fval"):
        if hasattr(val, attr):
            return str(getattr(val, attr))
    raise ValueError(f"unsupported constant {node}")


# ---------------------------------------------------------------- generation
def load_base(dataset: str):
    spec = DATASETS[dataset]
    queries = []
    for path in sorted((ROOT / "workloads" / spec["dir"]).glob("*.sql")):
        sql = path.read_text()
        stmt = parse_sql(sql)[0].stmt
        queries.append({"name": path.stem, "template": spec["template"](path.stem), "sql": sql})
    return queries


def like_pools(queries):
    pools = defaultdict(set)
    for query in queries:
        stmt = parse_sql(query["sql"])[0].stmt
        for node, column, kind in filter_predicates(stmt):
            if kind.startswith("like"):
                pools[(column, kind)].add(_const_text(node.rexpr))
    return {key: sorted(values) for key, values in pools.items()}


def _paired_ranges(predicates):
    """Columns with both a lower and an upper bound: redrawn together as one interval
    (independent redraws produce empty ranges such as ``x >= 2 AND x <= 1``)."""
    bounds = defaultdict(lambda: {"lower": [], "upper": []})
    for node, column, kind in predicates:
        if kind == "range":
            side = "upper" if node.name[0].sval in ("<", "<=") else "lower"
            bounds[column][side].append(node)
    return {column: b for column, b in bounds.items() if b["lower"] and b["upper"]}


def deterministic_limit(stmt) -> bool:
    """ORDER BY ... LIMIT over a GROUP BY: append the group keys as tie-breakers so the
    LIMIT result does not depend on the plan (STACK q13/q15 order by count(*))."""
    if stmt.limitCount is None or not stmt.sortClause or not stmt.groupClause:
        return False
    keys = [node for node in stmt.groupClause if isinstance(node, ast.ColumnRef)]
    present = {RawStream()(item.node) for item in stmt.sortClause}
    extra = [ast.SortBy(node=key, sortby_dir=0, sortby_nulls=0, useOp=None, location=-1)
             for key in keys if RawStream()(key) not in present]
    if not extra:
        return False
    stmt.sortClause = tuple(stmt.sortClause) + tuple(extra)
    return True


def mutate(stmt, columns, likes, rng, regime, p_mutate):
    """Redraw the filter constants of one parsed statement in place."""
    changed = 0
    predicates = list(filter_predicates(stmt))
    paired = _paired_ranges(predicates)
    for column, b in paired.items():
        col = columns.get(column)
        if rng.random() >= p_mutate or col is None or not col.usable() or not col.ordered:
            continue
        s = draw_selectivity(rng, regime)
        start = rng.uniform(0.0, 1.0 - s)
        low, high = col.quantile(start), col.quantile(start + s)
        for node in b["lower"]:
            node.rexpr = col.constant(low)
        for node in b["upper"]:
            node.rexpr = col.constant(high)
        changed += 1
    for node, column, kind in predicates:
        if kind == "range" and column in paired:
            continue
        if rng.random() >= p_mutate:
            continue
        if kind.startswith("like"):
            pool = likes.get((column, kind), [])
            if len(pool) > 1:
                node.rexpr = ast.A_Const(val=ast.String(sval=rng.choice(pool)))
                changed += 1
            continue
        col = columns.get(column)
        if col is None or not col.usable():
            continue
        if kind == "eq":
            node.rexpr = col.value_constant(col.pick(rng)[0])
        elif kind == "in":
            size = max(1, len(node.rexpr) + rng.choice((-1, 0, 0, 1)))
            values = col.pick(rng, size)
            if not values:
                continue
            node.rexpr = [col.value_constant(v) for v in values]
        elif kind == "range" and col.ordered:
            s = draw_selectivity(rng, regime)
            op = node.name[0].sval
            node.rexpr = col.constant(col.quantile(s if op in ("<", "<=") else 1.0 - s))
        elif kind == "between" and col.ordered:
            s = draw_selectivity(rng, regime)
            start = rng.uniform(0.0, 1.0 - s)
            node.rexpr = [col.constant(col.quantile(start)), col.constant(col.quantile(start + s))]
        else:
            continue
        changed += 1
    return changed


def bench_pools(queries):
    """The constants the benchmark itself uses, per column and predicate kind.

    Redrawing from these keeps the benchmark's parameter distribution (for STACK: the
    share of queries on the large stackoverflow site and its popular tag lists), which
    the catalog-statistics draw flattens.
    """
    pools = {"eq": defaultdict(list), "in_sizes": defaultdict(list), "in_values": defaultdict(list),
             "range": defaultdict(list), "between": defaultdict(list), "paired": defaultdict(list)}
    for query in queries:
        stmt = parse_sql(query["sql"])[0].stmt
        predicates = list(filter_predicates(stmt))
        paired = _paired_ranges(predicates)
        for column, b in paired.items():
            pools["paired"][column].append((b["lower"][0].rexpr, b["upper"][0].rexpr))
        for node, column, kind in predicates:
            if kind == "eq":
                pools["eq"][column].append(node.rexpr)
            elif kind == "in":
                pools["in_sizes"][column].append(len(node.rexpr))
                pools["in_values"][column].extend(node.rexpr)
            elif kind == "range" and column not in paired:
                side = "upper" if node.name[0].sval in ("<", "<=") else "lower"
                pools["range"][(column, side)].append(node.rexpr)
            elif kind == "between":
                pools["between"][column].append(tuple(node.rexpr))
    return pools


def _distinct_by_count(rng, values, k):
    """k distinct constants, drawn without replacement in proportion to their use."""
    counts = defaultdict(int)
    first = {}
    for value in values:
        text = _const_text(value)
        counts[text] += 1
        first.setdefault(text, value)
    options = list(counts.items())
    chosen = []
    while options and len(chosen) < k:
        index = _weighted(rng, [(i, c) for i, (_, c) in enumerate(options)])
        chosen.append(copy.deepcopy(first[options.pop(int(index))[0]]))
    return chosen


def mutate_bench(stmt, pools, likes, rng, p_mutate):
    """Redraw filter constants from the benchmark's own constants (see ``bench_pools``)."""
    changed = 0
    predicates = list(filter_predicates(stmt))
    paired = _paired_ranges(predicates)
    for column, b in paired.items():
        if rng.random() >= p_mutate or not pools["paired"].get(column):
            continue
        low, high = rng.choice(pools["paired"][column])
        for node in b["lower"]:
            node.rexpr = copy.deepcopy(low)
        for node in b["upper"]:
            node.rexpr = copy.deepcopy(high)
        changed += 1
    for node, column, kind in predicates:
        if (kind == "range" and column in paired) or rng.random() >= p_mutate:
            continue
        if kind.startswith("like"):
            pool = likes.get((column, kind), [])
            if len(pool) > 1:
                node.rexpr = ast.A_Const(val=ast.String(sval=rng.choice(pool)))
                changed += 1
            continue
        if kind == "eq" and pools["eq"].get(column):
            node.rexpr = copy.deepcopy(rng.choice(pools["eq"][column]))
        elif kind == "in" and pools["in_values"].get(column):
            size = rng.choice(pools["in_sizes"][column])
            node.rexpr = _distinct_by_count(rng, pools["in_values"][column], size)
        elif kind == "range":
            side = "upper" if node.name[0].sval in ("<", "<=") else "lower"
            if not pools["range"].get((column, side)):
                continue
            node.rexpr = copy.deepcopy(rng.choice(pools["range"][(column, side)]))
        elif kind == "between" and pools["between"].get(column):
            node.rexpr = list(copy.deepcopy(rng.choice(pools["between"][column])))
        else:
            continue
        changed += 1
    return changed


def generate(dataset, count, seed, p_mutate=0.8, values="stats"):
    """``values="stats"`` redraws constants from the catalog statistics (the first online
    streams); ``values="bench"`` redraws them from the benchmark's own constants."""
    rng = random.Random(seed)
    spec = DATASETS[dataset]
    base = load_base(dataset)
    likes = like_pools(base)
    bench = bench_pools(base) if values == "bench" else None
    stats = json.loads(Path(spec["catalog"]).read_text())["column_statistics"]
    columns = {
        (s["table_name"], s["column_name"]): Column(s, random.Random(f"{seed}:{s['table_name']}.{s['column_name']}"))
        for s in stats
    }
    by_template = defaultdict(list)
    for query in base:
        by_template[query["template"]].append(query)
    templates = sorted(by_template, key=lambda t: (len(t), t))
    out, seen = [], set()
    attempts = 0
    while len(out) < count and attempts < count * 20:
        attempts += 1
        template = templates[len(out) % len(templates)] if rng.random() < 0.5 else rng.choice(templates)
        query = rng.choice(by_template[template])
        stmt = parse_sql(query["sql"])[0].stmt
        if bench is not None:
            regime = "bench"
            if not mutate_bench(stmt, bench, likes, rng, p_mutate):
                continue
        else:
            regime = rng.choice(sorted(REGIMES))
            if not mutate(stmt, columns, likes, rng, regime, p_mutate):
                continue
        deterministic_limit(stmt)
        sql = RawStream()(stmt) + ";"
        digest = hashlib.sha256(sql.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append({
            "name": f"o{template}_{len(out):04d}",
            "template": template,
            "base_query": query["name"],
            "regime": regime,
            "edit": None,
            "num_relations": len(_aliases(stmt)),
            "sha256": digest,
            "sql": sql,
        })
    return out


def materialize(rows, directory: Path, database: str):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"database": database, "source": "enhanced_online_generic.py generate", "queries": {}}
    for row in rows:
        (directory / f"{row['name']}.sql").write_text(row["sql"] + "\n")
        manifest["queries"][row["name"]] = {
            k: row[k] for k in ("template", "base_query", "regime", "edit", "num_relations", "sha256")
        }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def phase_order(rows, *, seed, phase_size):
    """The stream's phase order over all candidates (before the PG filter)."""
    full = build_stream(rows, {row["name"] for row in rows}, seed=seed, warm=0, window=1,
                        phase_size=phase_size)
    return [(label, w[0]) for label, w in zip(full["phase_of_window"], full["windows"])], full


def pool_ids(rows, *, seed, phase_size, pad):
    """Padded stream pool: PG runs only on these, so the filter can drop timeouts."""
    order, _ = phase_order(rows, seed=seed, phase_size=int(math.ceil(phase_size * pad)))
    return [name for _, name in order]


def trimmed_stream(rows, kept, *, seed, warm, window, phase_size, pad):
    """Keep the first ``phase_size`` PG-finished queries of each padded phase."""
    order, full = phase_order(rows, seed=seed, phase_size=int(math.ceil(phase_size * pad)))
    phases, labels = defaultdict(list), []
    for label, name in order:
        if label not in phases:
            labels.append(label)
        if name in kept and len(phases[label]) < phase_size:
            phases[label].append(name)
    sequence = [(label, name) for label in labels for name in phases[label]]
    rest = sequence[warm:]
    windows = [rest[i:i + window] for i in range(0, len(rest), window)]
    windows = [w for w in windows if len(w) == window]
    template = {row["name"]: row["template"] for row in rows}
    return {
        "seed": seed, "warm": [name for _, name in sequence[:warm]], "window": window,
        "windows": [[name for _, name in w] for w in windows],
        "phase_of_window": [w[0][0] for w in windows],
        "template_groups": full["template_groups"],
        "templates": {name: template[name] for _, name in sequence},
        "phase_sizes": {label: len(phases[label]) for label in labels},
        "pad": pad,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    gen.add_argument("--count", type=int, default=2000)
    gen.add_argument("--seed", type=int, default=SEED)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--materialize", type=Path)
    gen.add_argument("--values", choices=("stats", "bench"), default="stats",
                     help="constant source: catalog statistics or the benchmark's own constants")
    gate = sub.add_parser("gate-sample")
    gate.add_argument("--candidates", type=Path, required=True)
    gate.add_argument("--size", type=int, default=300)
    gate.add_argument("--seed", type=int, default=SEED)
    gate.add_argument("--out", type=Path, required=True)
    stream = sub.add_parser("stream")
    stream.add_argument("--candidates", type=Path, required=True)
    stream.add_argument("--kept", type=Path, required=True)
    stream.add_argument("--seed", type=int, default=SEED)
    stream.add_argument("--warm", type=int, default=100)
    stream.add_argument("--window", type=int, default=50)
    stream.add_argument("--phase-size", type=int, default=200)
    stream.add_argument("--pad", type=float, help="trim a padded pool (see 'pool')")
    stream.add_argument("--out", type=Path, required=True)
    pool = sub.add_parser("pool")
    pool.add_argument("--candidates", type=Path, required=True)
    pool.add_argument("--seed", type=int, default=SEED)
    pool.add_argument("--phase-size", type=int, default=200)
    pool.add_argument("--pad", type=float, default=1.2)
    pool.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        rows = generate(args.dataset, args.count, args.seed, values=args.values)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        if args.materialize:
            materialize(rows, args.materialize, DATASETS[args.dataset]["database"])
        per_template = defaultdict(int)
        for row in rows:
            per_template[row["template"]] += 1
        print(f"{len(rows)} candidates over {len(per_template)} templates "
              f"(min {min(per_template.values())}, max {max(per_template.values())} per template)")
        return
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    if args.command == "gate-sample":
        args.out.write_text(json.dumps(gate_sample(rows, args.size, args.seed), indent=1) + "\n")
        return
    if args.command == "pool":
        ids = pool_ids(rows, seed=args.seed, phase_size=args.phase_size, pad=args.pad)
        args.out.write_text(json.dumps(ids, indent=1) + "\n")
        print(f"pool {len(ids)} queries")
        return
    kept = set(json.loads(args.kept.read_text()))
    if args.pad:
        plan = trimmed_stream(rows, kept, seed=args.seed, warm=args.warm, window=args.window,
                              phase_size=args.phase_size, pad=args.pad)
    else:
        plan = build_stream(rows, kept, seed=args.seed, warm=args.warm, window=args.window,
                            phase_size=args.phase_size)
    args.out.write_text(json.dumps(plan, indent=1) + "\n")
    print({k: v for k, v in plan["phase_sizes"].items()}, "windows", len(plan["windows"]))


if __name__ == "__main__":
    main()
