"""
Fast tests run with a fake generator (no model download).
The real-model test is opt-in:  RUN_MODEL=1 pytest -k real -s
"""
import os

import pytest

from slm_sql_demo import (
    HFGenerator,
    ask,
    build_prompt,
    demo_db,
    extract_sql,
    get_schema,
    run_sql,
    same_result,
)


class FakeGenerator:
    def __init__(self, reply: str):
        self.reply = reply
        self.last_prompt = None

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.reply


@pytest.fixture
def conn():
    return demo_db()


# ---- schema / prompt ------------------------------------------------------
def test_schema_lists_all_tables(conn):
    schema = get_schema(conn)
    assert "CREATE TABLE department" in schema
    assert "CREATE TABLE employee" in schema
    assert "sqlite_" not in schema


def test_prompt_contains_schema_question_and_evidence(conn):
    p = build_prompt(get_schema(conn), "Who earns most?", evidence="salary is yearly")
    assert "CREATE TABLE employee" in p
    assert "Who earns most?" in p
    assert "salary is yearly" in p
    assert p.rstrip().endswith("find the correct SQL query.")


# ---- extraction -----------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1;"),
        ("<think>try ```sql\nSELECT 99;\n```</think><answer>```sql\nSELECT 2;\n```</answer>", "SELECT 2;"),
        ("draft ```sql\nSELECT 1;\n``` final ```sql\nSELECT 3;\n```", "SELECT 3;"),
        ("<answer>SELECT 4;</answer>", "SELECT 4;"),
        ("no sql here", None),
    ],
)
def test_extract_sql(raw, expected):
    assert extract_sql(raw) == expected


# ---- execution ------------------------------------------------------------
def test_run_sql_ok(conn):
    rows, err = run_sql(conn, "SELECT COUNT(*) FROM employee")
    assert err is None and rows == [(5,)]


def test_run_sql_blocks_writes(conn):
    rows, err = run_sql(conn, "DELETE FROM employee")
    assert rows is None and "allowed" in err
    assert conn.execute("SELECT COUNT(*) FROM employee").fetchone()[0] == 5


def test_run_sql_reports_errors(conn):
    rows, err = run_sql(conn, "SELECT nope FROM employee")
    assert rows is None and "nope" in err


def test_same_result_ignores_row_order(conn):
    a = "SELECT name FROM employee ORDER BY name ASC"
    b = "SELECT name FROM employee ORDER BY name DESC"
    assert same_result(conn, a, b)
    assert not same_result(conn, a, "SELECT name FROM department")


# ---- end to end with a fake model ----------------------------------------
def test_ask_happy_path(conn):
    gen = FakeGenerator("<think>count</think>```sql\nSELECT COUNT(*) FROM employee;\n```")
    res = ask(conn, gen, "How many employees?")
    assert res["sql"] == "SELECT COUNT(*) FROM employee;"
    assert res["rows"] == [(5,)] and res["error"] is None
    assert "CREATE TABLE employee" in gen.last_prompt


def test_ask_handles_garbage_output(conn):
    res = ask(conn, FakeGenerator("I don't know"), "anything")
    assert res["sql"] is None and res["error"]


# ---- real model (opt-in) --------------------------------------------------
@pytest.mark.skipif(not os.getenv("RUN_MODEL"), reason="set RUN_MODEL=1 to download/run the real model")
def test_real_model_count_employees():
    conn = demo_db()
    res = ask(conn, HFGenerator(), "How many employees are there?")
    print("\nRAW:\n", res["raw"])
    assert res["error"] is None, res["error"]
    assert same_result(conn, res["sql"], "SELECT COUNT(*) FROM employee")


@pytest.mark.skipif(not os.getenv("RUN_MODEL"), reason="set RUN_MODEL=1 to download/run the real model")
def test_real_model_join():
    conn = demo_db()
    gold = (
        "SELECT d.name, COUNT(*) FROM employee e "
        "JOIN department d ON e.dept_id = d.id GROUP BY d.name"
    )
    res = ask(conn, HFGenerator(), "How many employees are in each department? Return department name and count.")
    print("\nRAW:\n", res["raw"])
    assert same_result(conn, res["sql"], gold)
