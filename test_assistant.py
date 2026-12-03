import os
import sqlite3
import sys

import pytest

import assistant
from assistant import Assistant, HFChat, format_rows, parse_route, table_summary
from slm_sql_demo import HFGenerator, demo_db


class ScriptedChat:
    """Returns queued replies and records every message list it was given."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


class ScriptedSQL:
    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


@pytest.fixture
def conn():
    return demo_db()


# ---- pure helpers ---------------------------------------------------------
def test_table_summary(conn):
    s = table_summary(conn)
    assert "- employee(id, name, salary, dept_id)" in s
    assert "- department(id, name)" in s


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("SQL: how many employees are there?", ("SQL", "how many employees are there?")),
        ("sql: first line\nextra junk", ("SQL", "first line")),
        ("CHAT: Hi! Ask me about employees.", ("CHAT", "Hi! Ask me about employees.")),
        ("CHAT: Sure.\nSQL: ignored", ("CHAT", "Sure.")),
        ("no prefix at all", ("UNROUTED", "no prefix at all")),
    ],
)
def test_parse_route(raw, expected):
    assert parse_route(raw) == expected


def test_format_rows_truncates():
    out = format_rows([(i,) for i in range(25)])
    assert "(0,)" in out and "(19,)" in out and "(20,)" not in out
    assert "5 more rows" in out


# ---- routing --------------------------------------------------------------
def test_chitchat_never_touches_sql_model(conn):
    chat, sql = ScriptedChat("CHAT: Hello! I can help with employee questions."), ScriptedSQL()
    r = Assistant(conn, chat, sql).respond("hi")
    assert r["route"] == "CHAT" and sql.prompts == []
    assert r["reply"].startswith("Hello")


def test_data_question_runs_sql_and_verbalizes(conn):
    chat = ScriptedChat("SQL: How many employees are there?", "There are 5 employees.")
    sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employee;\n```")
    r = Assistant(conn, chat, sql).respond("how many people work here?")
    assert r["sql"] == "SELECT COUNT(*) FROM employee;" and r["rows"] == [(5,)]
    assert r["reply"] == "There are 5 employees."
    # SQL model got the *rewritten* question and the real schema
    assert "How many employees are there?" in sql.prompts[0]
    assert "CREATE TABLE employee" in sql.prompts[0]
    # answer step saw the actual rows
    assert "(5,)" in chat.calls[1][-1]["content"]


def test_router_returning_sql_uses_the_original_question(conn, caplog):
    chat = ScriptedChat(
        "SQL:\n```sql\nSELECT COUNT(*) FROM employee;\n```\nCHAT: There are 102.",
        "There are 5 employees.",
    )
    sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employee;\n```")

    result = Assistant(conn, chat, sql).respond("How many employees are there?")

    assert result["question"] == "How many employees are there?"
    assert "How many employees are there?" in sql.prompts[0]
    assert result["rows"] == [(5,)]
    assert "Router returned SQL instead of a question" in caplog.text


def test_router_returns_sql_as_chat_on_later_turn(conn, caplog):
    chat = ScriptedChat(
        "SQL: How many employees?", "There are 5 employees.",
        "CHAT: Query the database:\n```sql\nSELECT name FROM department;\n```",
        "There are three departments.",
    )
    sql = ScriptedSQL(
        "```sql\nSELECT COUNT(*) FROM employee;\n```",
        "```sql\nSELECT name FROM department ORDER BY name;\n```",
    )
    bot = Assistant(conn, chat, sql)
    bot.respond("How many employees?")
    result = bot.respond("List all departments.")

    assert result["route"] == "SQL"
    assert result["question"] == "List all departments."
    assert result["rows"] == [("Engineering",), ("HR",), ("Sales",)]
    assert result["reply"] == "There are three departments."
    assert "Router returned SQL as chat" in caplog.text


def test_unformatted_router_response_does_not_skip_database(conn, caplog):
    chat = ScriptedChat(
        "SQL: How many employees?", "There are 5 employees.",
        "Here are the office locations: somewhere made up.",
        "There are 3 departments.",
    )
    sql = ScriptedSQL(
        "```sql\nSELECT COUNT(*) FROM employee;\n```",
        "```sql\nSELECT COUNT(*) FROM department;\n```",
    )
    bot = Assistant(conn, chat, sql)
    bot.respond("How many employees?")
    result = bot.respond("How many departments?")

    assert result["route"] == "SQL"
    assert result["question"] == "How many departments?"
    assert result["rows"] == [(3,)]
    assert "Router returned an unformatted response" in caplog.text


def test_followup_is_rewritten_using_history(conn):
    chat = ScriptedChat(
        "SQL: List employees in Engineering.", "Asha and Ben.",
        "SQL: List employees in Sales.", "Chen and Dara.",
    )
    sql = ScriptedSQL(
        "```sql\nSELECT e.name FROM employee e JOIN department d ON e.dept_id=d.id WHERE d.name='Engineering';\n```",
        "```sql\nSELECT e.name FROM employee e JOIN department d ON e.dept_id=d.id WHERE d.name='Sales';\n```",
    )
    bot = Assistant(conn, chat, sql)
    bot.respond("who is in Engineering?")
    r = bot.respond("and in Sales?")
    # the router saw the earlier turn, so it could resolve "and in Sales?"
    router_msgs = chat.calls[2]
    assert any("Engineering" in m["content"] for m in router_msgs)
    assert sorted(r["rows"]) == [("Chen",), ("Dara",)]


# ---- failure handling -----------------------------------------------------
def test_bad_sql_gives_safe_reply_without_hallucinated_answer(conn):
    chat = ScriptedChat("SQL: What is the bonus of each employee?")  # no second call expected
    sql = ScriptedSQL("```sql\nSELECT bonus FROM employee;\n```")
    r = Assistant(conn, chat, sql).respond("bonuses?")
    assert r["error"] and "rephrase" in r["reply"]
    assert len(chat.calls) == 1  # verbalizer was never called


def test_model_output_without_sql_is_handled(conn):
    chat = ScriptedChat("SQL: anything")
    r = Assistant(conn, chat, ScriptedSQL("sorry, can't")).respond("x")
    assert r["error"] == "No SQL found in model output"


def test_failed_query_is_retried_with_the_error_fed_back(conn):
    chat = ScriptedChat("SQL: How many employees?", "There are 5 employees.")
    sql = ScriptedSQL(
        "```sql\nSELECT COUNT(*) FROM employee WHERE join_date IS NOT NULL;\n```",
        "```sql\nSELECT COUNT(*) FROM employee;\n```",
    )
    r = Assistant(conn, chat, sql).respond("how many?")
    assert r["error"] is None and r["rows"] == [(5,)]
    assert len(sql.prompts) == 2
    assert "no such column: join_date" in sql.prompts[1]
    assert "join_date" not in sql.prompts[0]


def test_retries_are_capped(conn):
    chat = ScriptedChat("SQL: q")
    sql = ScriptedSQL(*["```sql\nSELECT nope FROM employee;\n```"] * (assistant.MAX_SQL_RETRIES + 1))
    r = Assistant(conn, chat, sql).respond("q")
    assert r["error"] and len(sql.prompts) == assistant.MAX_SQL_RETRIES + 1


def test_near_miss_table_name_is_corrected_without_retry(conn):
    chat = ScriptedChat("SQL: How many employees?", "There are 5.")
    sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employees;\n```")
    r = Assistant(conn, chat, sql).respond("how many?")
    assert r["error"] is None and r["rows"] == [(5,)]
    assert r["sql"] == "SELECT COUNT(*) FROM employee;" and len(sql.prompts) == 1


def test_trace_reports_every_stage_in_order(conn):
    chat = ScriptedChat("SQL: How many employees are there?", "There are 5 employees.")
    sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employee;\n```")
    seen = []
    Assistant(conn, chat, sql, trace=lambda stage, text: seen.append((stage, text))).respond("how many?")
    assert [s.split(".")[0] for s, _ in seen] == [str(n) for n in range(1, 10)]
    texts = dict(seen)
    assert any("[user]\nhow many?" in t for t in texts.values())
    assert any(t == "SELECT COUNT(*) FROM employee;" for t in texts.values())
    assert any(t == "(5,)" for t in texts.values())


def test_cli_debug_prints_intermediate_steps_only_when_enabled(monkeypatch, capsys):
    outputs = []
    for argv in (["assistant.py"], ["assistant.py", "--debug"]):
        chat = ScriptedChat("SQL: How many employee records?", "Employee count:")
        sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employee_data;\n```")
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(assistant, "HFChat", lambda model, chat=chat: chat)
        monkeypatch.setattr(assistant, "HFGenerator", lambda model, sql=sql: sql)
        monkeypatch.setattr("builtins.input", lambda prompt, chat=chat: (_ for _ in ()).throw(EOFError) if chat.calls else "How many employee records?")
        assistant.main()
        outputs.append(capsys.readouterr().out)
    assert "=== 1. Router input" not in outputs[0]
    for stage in ("1. Router input", "4. SQL model input", "6. Extracted SQL", "7. Query result", "9. Final reply"):
        assert f"=== {stage}" in outputs[1]


def test_cli_queries_default_database_and_prints_results(monkeypatch, capsys):
    with sqlite3.connect(assistant.DEFAULT_DB) as conn:
        expected = conn.execute("SELECT COUNT(*) FROM employee_data").fetchone()[0]
    chat = ScriptedChat("SQL: How many employee records?", "Employee count:")
    sql = ScriptedSQL("```sql\nSELECT COUNT(*) FROM employee_data;\n```")
    def read_question(prompt):
        if chat.calls:
            raise EOFError
        return "How many employee records?"

    monkeypatch.setattr(sys, "argv", ["assistant.py"])
    monkeypatch.setattr(assistant, "HFChat", lambda model: chat)
    monkeypatch.setattr(assistant, "HFGenerator", lambda model: sql)
    monkeypatch.setattr("builtins.input", read_question)

    assistant.main()

    output = capsys.readouterr().out
    assert f"({expected},)" in output
    assert "CREATE TABLE employee_data" in sql.prompts[0]
    assert f"({expected},)" in chat.calls[1][-1]["content"]
    assert "employee_data.reporting_manager_id" in chat.calls[0][0]["content"]
    assert "employee_data.reporting_manager_id" in sql.prompts[0]
    assert "CAST(c.requisition_id AS INTEGER)" in sql.prompts[0]


def test_tag_schema_context_includes_candidate_date_rules():
    with sqlite3.connect(assistant.DEFAULT_DB) as conn:
        context = assistant.tag_schema_context(conn)
    assert "actual_date_of_joining < date('now')" in context
    assert "expected_date_of_joining >= date('now')" in context


def test_tag_schema_context_uses_live_statuses_without_snapshot_counts():
    conn = assistant.connect_read_only(assistant.DEFAULT_DB)
    try:
        statuses = [
            row[0] for row in conn.execute(
                "SELECT DISTINCT employee_status FROM employee_data "
                "WHERE employee_status IS NOT NULL ORDER BY employee_status"
            )
        ]
        context = assistant.tag_schema_context(conn)
    finally:
        conn.close()

    assert f"Current employee_status values: {statuses}" in context
    assert "mst_tag_department.id" in context
    assert "employee_data.reporting_manager_id" in context
    assert "345 of 351" not in context
    assert "All 351 employees" not in context


def test_custom_database_does_not_use_tag_schema(monkeypatch, tmp_path, capsys):
    db = tmp_path / "custom.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE example (value INTEGER)")
    conn.execute("INSERT INTO example VALUES (7)")
    conn.commit()
    conn.close()
    chat = ScriptedChat("SQL: List the values.", "The value is 7.")
    sql = ScriptedSQL("```sql\nSELECT value FROM example;\n```")

    def read_question(prompt):
        if chat.calls:
            raise EOFError
        return "List the values."

    monkeypatch.setattr(sys, "argv", ["assistant.py", "--db", str(db)])
    monkeypatch.setattr(assistant, "HFChat", lambda model: chat)
    monkeypatch.setattr(assistant, "HFGenerator", lambda model: sql)
    monkeypatch.setattr("builtins.input", read_question)
    assistant.main()

    assert "(7,)" in capsys.readouterr().out
    assert "TAG schema relationships" not in chat.calls[0][0]["content"]
    assert "employee_data" not in sql.prompts[0]


def test_cli_missing_database_does_not_create_file(monkeypatch, tmp_path):
    db = tmp_path / "missing.db"
    monkeypatch.setattr(sys, "argv", ["assistant.py", "--db", str(db)])

    with pytest.raises(sqlite3.OperationalError):
        assistant.main()
    assert not db.exists()


def test_database_connection_is_read_only(tmp_path):
    db = tmp_path / "test #1.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE example (value INTEGER)")
    conn = assistant.connect_read_only(db)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO example VALUES (1)")
        assert conn.execute("SELECT COUNT(*) FROM example").fetchone() == (0,)
    finally:
        conn.close()


def test_chat_model_load_disables_optional_kernels(monkeypatch):
    from unittest.mock import Mock

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = Mock()
    load_model = Mock(return_value=model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)

    HFChat("test-model")._load()

    load_model.assert_called_once_with(
        "test-model", torch_dtype=torch.bfloat16, device_map="auto", use_kernels=False
    )
    model.eval.assert_called_once()


# ---- real models (opt-in) -------------------------------------------------
@pytest.mark.skipif(not os.getenv("RUN_MODEL"), reason="set RUN_MODEL=1 to run real models")
def test_real_models_end_to_end():
    bot = Assistant(demo_db(), HFChat(), HFGenerator())
    assert bot.respond("hello!")["route"] == "CHAT"
    r = bot.respond("How many employees are in each department?")
    print("\n", r)
    assert r["route"] == "SQL" and r["error"] is None
