#!/usr/bin/env python3
"""Prepare the STATS-CEB workload (Han et al., VLDB 2022) for NeurQO.

``prepare`` writes one SQL file per query and a manifest with template groups
and Base Query / Leave-One-Out / Random three-fold splits.  A template is the
set of relations plus the set of join predicates; filters do not count.
``load`` creates the database from the official CSV files, the official
primary keys and indexes, and NOT VALID foreign keys.  PostgreSQL ignores
NOT VALID constraints for selectivity estimation, so the PG reference plans
are unchanged; QuerySplit reads them to recognize relationship tables.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re


SEED = 733
FOLDS = "abc"
TABLES = ("badges", "comments", "posthistory", "postlinks", "posts", "tags", "users", "votes")
FOREIGN_KEYS = (
    ("posts", "owneruserid", "users"), ("posts", "lasteditoruserid", "users"),
    ("postlinks", "postid", "posts"), ("postlinks", "relatedpostid", "posts"),
    ("posthistory", "postid", "posts"), ("posthistory", "userid", "users"),
    ("comments", "postid", "posts"), ("comments", "userid", "users"),
    ("votes", "postid", "posts"), ("votes", "userid", "users"),
    ("badges", "userid", "users"), ("tags", "excerptpostid", "posts"),
)


def template_key(sql: str) -> str:
    from pglast import ast, parse_sql

    stmt = parse_sql(sql)[0].stmt
    aliases = {r.alias.aliasname.lower(): r.relname.lower() for r in stmt.fromClause}
    joins = set()

    def visit(node):
        if isinstance(node, ast.BoolExpr):
            for arg in node.args:
                visit(arg)
        elif isinstance(node, ast.A_Expr) and isinstance(node.lexpr, ast.ColumnRef) \
                and isinstance(node.rexpr, ast.ColumnRef):
            sides = sorted(
                f"{aliases[r.fields[0].sval.lower()]}.{r.fields[1].sval.lower()}"
                for r in (node.lexpr, node.rexpr)
            )
            joins.add("=".join(sides))

    visit(stmt.whereClause)
    return "|".join(sorted(aliases.values())) + "#" + ",".join(sorted(joins))


def split_instances(by_template: dict[str, list[str]]) -> dict:
    """Same protocol construction as the DSB manifest."""
    ids = sorted(q for queries in by_template.values() for q in queries)
    tests = {name: [[] for _ in FOLDS] for name in ("base_query", "leave_one_out", "random")}
    groups = sorted(by_template)
    rng = random.Random(SEED)
    rng.shuffle(groups)
    for template in sorted(groups, key=lambda t: -len(by_template[t])):
        min(tests["base_query"], key=len).extend(by_template[template])
    for template in groups:
        variants = sorted(by_template[template])
        rng.shuffle(variants)
        # Templates with one or two instances keep the rest in training.
        parts = sorted(tests["leave_one_out"], key=len)
        for i, query in enumerate(variants[: len(FOLDS)] if len(variants) >= len(FOLDS) else variants[:1]):
            parts[i % len(parts)].append(query)
    shuffled = ids.copy()
    rng.shuffle(shuffled)
    tests["random"] = [shuffled[i::len(FOLDS)] for i in range(len(FOLDS))]
    return {
        f"{protocol}_{suffix}": {"train": sorted(set(ids) - set(test)), "test": sorted(test)}
        for protocol, partitions in tests.items() for suffix, test in zip(FOLDS, partitions)
    }


def prepare(source: Path, output: Path) -> None:
    lines = [line for line in source.read_text().splitlines() if line.strip()]
    templates: dict[str, str] = {}
    by_template = defaultdict(list)
    records = {}
    output.mkdir(parents=True, exist_ok=False)
    for index, line in enumerate(lines, 1):
        cardinality, sql = line.split("||", 1)
        sql = sql.strip()
        key = template_key(sql)
        tid = templates.setdefault(key, f"t{len(templates) + 1:02d}")
        query_id = f"{tid}_q{index:03d}"
        (output / f"{query_id}.sql").write_text(sql + "\n")
        by_template[tid].append(query_id)
        records[query_id] = {
            "template": tid, "source_line": index, "true_count": int(cardinality),
            "sha256": hashlib.sha256((sql + "\n").encode()).hexdigest(),
        }
    manifest = {
        "database": "enhanced_stats", "source": "End-to-End-CardEst-Benchmark/workloads/stats_CEB/stats_CEB.sql",
        "queries": records, "templates": {t: k for k, t in templates.items()},
        "splits": split_instances(by_template),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sizes = sorted(len(v) for v in by_template.values())
    print(f"{len(records)} queries, {len(templates)} templates; instances/template min {sizes[0]} "
          f"median {sizes[len(sizes) // 2]} max {sizes[-1]}")


def load(data: Path, ddl: Path, index_sql: Path, database: str) -> None:
    import psycopg2
    from psycopg2 import sql

    connection = dict(host="127.0.0.1", port=5432, user="neurdb")
    admin = psycopg2.connect(dbname="neurdb", **connection)
    admin.autocommit = True
    with admin.cursor() as cursor:
        cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    admin.close()
    with psycopg2.connect(dbname=database, **connection) as db, db.cursor() as cursor:
        cursor.execute("SET neurqo=off")
        cursor.execute(ddl.read_text())
        for table in TABLES:
            name = {"posthistory": "postHistory", "postlinks": "postLinks"}.get(table, table)
            with (data / f"{name}.csv").open("rb") as handle:
                cursor.copy_expert(f"COPY {table} FROM STDIN WITH (FORMAT csv, HEADER true)", handle)
            print(table, cursor.rowcount, flush=True)
        cursor.execute(re.sub(r"(?im)^analyze .*$", "", index_sql.read_text()))
        for table, column, target in FOREIGN_KEYS:
            cursor.execute(
                f"ALTER TABLE {table} ADD CONSTRAINT fk_{table}_{column} FOREIGN KEY ({column}) "
                f"REFERENCES {target}(id) NOT VALID"
            )
        cursor.execute("CREATE EXTENSION IF NOT EXISTS pg_hint_plan")
        cursor.execute("CREATE EXTENSION IF NOT EXISTS pg_lip_bloom")
        cursor.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
    with psycopg2.connect(dbname=database, **connection) as db:
        db.autocommit = True
        with db.cursor() as cursor:
            cursor.execute("ANALYZE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("source", type=Path, help="stats_CEB.sql (true count || SQL per line)")
    p.add_argument("output", type=Path)
    l = commands.add_parser("load")
    l.add_argument("data", type=Path, help="directory with the stats_simplified CSV files")
    l.add_argument("ddl", type=Path, help="datasets/stats_simplified/stats.sql")
    l.add_argument("index_sql", type=Path, help="scripts/sql/stats_index.sql")
    l.add_argument("--database", default="enhanced_stats")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
    else:
        load(args.data, args.ddl, args.index_sql, args.database)


if __name__ == "__main__":
    main()
