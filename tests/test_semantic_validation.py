import json

from benchmarking import dataset_training
from optimization.actions import hash_result_rows


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql):
        self.executed.append(sql)

    def __iter__(self):
        return iter(self.rows)


class FakeConnection:
    def __init__(self, rows):
        self.cursor_obj = FakeCursor(rows)
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True


def test_stack_tie_query_gets_full_result_check(tmp_path, monkeypatch):
    rows = [("Berlin", 3), ("Paris", 3), ("Rome", 1)]
    connection = FakeConnection(rows)
    monkeypatch.setattr(dataset_training, "connect", lambda *a, **k: connection)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"q13_935e2051": {"result_rows": 100}, "q1": {}}))

    dataset_training.add_semantic_validation("STACK", baseline)

    entries = json.loads(baseline.read_text())
    check = entries["q13_935e2051"]["semantic_validation"]
    assert check["mode"] == "full_result"
    assert (check["result_hash"], check["result_rows"]) == hash_result_rows(rows)
    assert "LIMIT" not in check["sql"]
    assert "SET neurqo = off" in connection.cursor_obj.executed
    assert "semantic_validation" not in entries["q1"]
    assert connection.closed


def test_workload_without_spec_is_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_training, "connect", lambda *a, **k: 1 / 0)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"1a": {}}))
    dataset_training.add_semantic_validation("JOB", baseline)
    assert json.loads(baseline.read_text()) == {"1a": {}}
