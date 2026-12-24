from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest


WORKLOAD = Path(__file__).resolve().parents[1] / "workloads/query_dsb"


@pytest.fixture(scope="module")
def manifest():
    return json.loads((WORKLOAD / "manifest.json").read_text())


def test_official_dsb_instances(manifest):
    pytest.importorskip("pglast")
    from pglast import ast, parse_sql
    from pglast.stream import RawStream

    queries = manifest["queries"]
    assert {p.stem for p in WORKLOAD.glob("*.sql")} == queries.keys()
    assert len(queries) + len(manifest["duplicates"]) == manifest["raw_query_files"] == 296
    assert set(manifest["duplicates"]) - queries.keys() == set(manifest["duplicates"])
    assert set(manifest["duplicates"].values()) <= queries.keys()
    assert len(queries) == manifest["unique_query_files"] == 255
    templates = {row["template"]: row["family"] for row in queries.values()}
    assert Counter(templates.values()) == {"agg_queries": 15, "multi_block_queries": 22}

    normalized = set()
    statement_count = 0
    for query_id, row in queries.items():
        data = (WORKLOAD / f"{query_id}.sql").read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        statements = parse_sql(data.decode())
        assert all(isinstance(node.stmt, ast.SelectStmt) for node in statements)
        assert len(statements) == row["statements"] == (2 if row["template"] == "query039" else 1)
        normalized.add(tuple(RawStream()(node.stmt) for node in statements))
        statement_count += len(statements)
    assert len(normalized) == len(queries)
    assert statement_count == manifest["unique_statements"] == 263


@pytest.mark.parametrize("protocol", ["base_query", "leave_one_out", "random"])
def test_dsb_folds_cover_all_queries_without_leakage(manifest, protocol):
    queries = manifest["queries"]
    templates = {row["template"] for row in queries.values()}
    seen = Counter()
    for suffix in "abc":
        fold = manifest["splits"][f"{protocol}_{suffix}"]
        seen.update(fold["test"])
        train, test = set(fold["train"]), set(fold["test"])
        assert len(train) == len(fold["train"])
        assert train == queries.keys() - test
        train_templates = {queries[q]["template"] for q in train}
        test_templates = {queries[q]["template"] for q in test}
        if protocol == "base_query":
            assert not train_templates & test_templates
        elif protocol == "leave_one_out":
            assert train_templates == test_templates == templates
    assert seen == Counter(queries.keys())


def test_parameter_shift_is_separate_and_disjoint(manifest):
    queries = manifest["queries"]
    shift = manifest["distribution_shift"]
    assert set(shift["train"]) == {q for q, row in queries.items() if row["group"] == "A"}
    assert set(shift["test"]) == {q for q, row in queries.items() if row["group"] == "B"}
    assert (len(shift["train"]), len(shift["test"])) == (148, 107)
