#!/usr/bin/env python3
"""EXPLAIN ANALYZE (no per-node timing) every SQL file of a directory, once each."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import psycopg2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path, required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-ms", type=int, default=60_000)
    parser.add_argument("--port", type=int, default=5432)
    args = parser.parse_args()
    if not args.output.name.startswith("enhanced_"):
        parser.error("--output must be an enhanced_* directory")
    args.output.mkdir(parents=True, exist_ok=True)
    from pglast import parse_sql
    from pglast.stream import RawStream

    for path in sorted(args.sql_dir.glob("*.sql")):
        target = args.output / f"{path.stem}.json"
        if target.exists():
            continue
        plans = []
        for stmt in parse_sql(path.read_text()):
            sql = RawStream()(stmt.stmt)
            db = psycopg2.connect(host="127.0.0.1", port=args.port, user="neurdb", dbname=args.database)
            db.autocommit = True
            started = time.perf_counter()
            try:
                with db.cursor() as cursor:
                    cursor.execute("SET neurqo=off")
                    cursor.execute(f"SET statement_timeout={args.timeout_ms}")
                    cursor.execute("EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) " + sql)
                    plans.append({"status": "ok", "plan": cursor.fetchone()[0][0]})
            except psycopg2.errors.QueryCanceled:
                with db.cursor() as cursor:
                    cursor.execute("SET neurqo=off")
                    cursor.execute("EXPLAIN (FORMAT JSON) " + sql)
                    plans.append({"status": "timeout", "plan": cursor.fetchone()[0][0]})
            except Exception as exc:  # noqa: BLE001
                plans.append({"status": "error", "error": repr(exc)[:500]})
            finally:
                plans[-1]["wall_ms"] = (time.perf_counter() - started) * 1000
                db.close()
        target.write_text(json.dumps(plans) + "\n")
        print(path.stem, [p["status"] for p in plans], round(sum(p["wall_ms"] for p in plans)), flush=True)


if __name__ == "__main__":
    main()
