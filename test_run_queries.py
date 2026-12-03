import json

from run_queries import run_batch
from slm_sql_demo import demo_db


class FakeGenerator:
    def __init__(self, response: str):
        self.response = response
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return self.response


def test_run_batch_uses_current_generator_and_persists_results(tmp_path):
    conn = demo_db()
    gen = FakeGenerator("```sql\nSELECT COUNT(*) FROM employee;\n```")
    out_path = tmp_path / "results.json"

    results = run_batch(conn, gen, ["How many employees?"], "", out_path, max_rows=1)

    assert results[0]["sql"] == "SELECT COUNT(*) FROM employee;"
    assert results[0]["rows"] == [(5,)]
    assert results[0]["error"] is None
    assert "CREATE TABLE employee" in gen.prompt
    assert json.loads(out_path.read_text(encoding="utf-8"))[0]["rows"] == [[5]]


def test_run_batch_records_missing_sql_as_an_error(tmp_path):
    conn = demo_db()
    out_path = tmp_path / "results.json"

    results = run_batch(conn, FakeGenerator("No query generated"), ["Count employees"], "", out_path)

    assert results[0]["sql"] is None
    assert results[0]["error"] == "No SQL found in model output"
    assert results[0]["rows"] == []
