"""
Small, testable text-to-SQL script around the SLM-SQL models
(https://github.com/CycloneBoy/slm_sql, weights on HuggingFace).

The repo has no inference code yet, so this follows the OmniSQL-style prompt
that SLM-SQL was trained with (SynSQL-derived data). If answers look off,
the prompt template below is the first thing to tweak.

Usage:
    python slm_sql_demo.py "How many employees are in each department?"
    python slm_sql_demo.py --model cycloneboy/SLM-SQL-1.5B "Who earns the most?"
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "cycloneboy/SLM-SQL-0.5B"

PROMPT_TEMPLATE = """Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
SQLite

Database Schema:
{schema}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{evidence}{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query."""


# --------------------------------------------------------------------------
# Pure helpers (no model needed -> easy to unit test)
# --------------------------------------------------------------------------
def connect_read_only(db_path: str | Path) -> sqlite3.Connection:
    """Open an existing SQLite database without permitting writes."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def get_schema(conn: sqlite3.Connection) -> str:
    """Return the CREATE TABLE statements of a SQLite DB as one string."""
    rows = conn.execute(
        "SELECT sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
        "ORDER BY name"
    ).fetchall()
    return "\n\n".join(r[0].strip().rstrip(";") + ";" for r in rows)


def build_prompt(schema: str, question: str, evidence: str = "") -> str:
    evidence = f"{evidence.strip()}\n" if evidence.strip() else ""
    return PROMPT_TEMPLATE.format(schema=schema, question=question.strip(), evidence=evidence)


_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Pull the final SQL out of a model response.

    Handles <think>...</think> reasoning, <answer> wrappers and ```sql fences.
    Takes the LAST fenced block (the final answer, not a draft in the reasoning).
    """
    # Drop reasoning so draft SQL inside <think> is never picked up.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    blocks = _FENCE.findall(text)
    if blocks:
        sql = blocks[-1].strip()
    else:
        m = re.search(r"\b(SELECT|WITH)\b.*", text, flags=re.DOTALL | re.IGNORECASE)
        if not m:
            return None
        sql = re.sub(r"</?answer>", "", m.group(0)).strip()
    return sql or None


def run_sql(conn: sqlite3.Connection, sql: str):
    """Execute read-only SQL. Returns (rows, error)."""
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.IGNORECASE):
        return None, "Only SELECT/WITH queries are allowed"
    try:
        return conn.execute(sql).fetchall(), None
    except sqlite3.Error as e:
        return None, str(e)


def same_result(conn: sqlite3.Connection, pred_sql: str, gold_sql: str) -> bool:
    """BIRD-style execution accuracy: compare result sets, ignoring row order."""
    pred, err = run_sql(conn, pred_sql)
    gold, _ = run_sql(conn, gold_sql)
    if err or pred is None or gold is None:
        return False
    return sorted(map(repr, pred)) == sorted(map(repr, gold))


# --------------------------------------------------------------------------
# Generator interface + real model implementation
# --------------------------------------------------------------------------
class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


class HFGenerator:
    """Loads the HF model lazily on first use."""

    def __init__(self, model_id: str = DEFAULT_MODEL, max_new_tokens: int = 1024):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._tok = None
        self._model = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            use_kernels=False,
        )
        self._model.eval()

    def generate(self, prompt: str) -> str:
        if self._model is None:
            self._load()
        import torch

        messages = [{"role": "user", "content": prompt}]
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def ask(conn: sqlite3.Connection, gen: Generator, question: str, evidence: str = "") -> dict:
    prompt = build_prompt(get_schema(conn), question, evidence)
    raw = gen.generate(prompt)
    sql = extract_sql(raw)
    rows, err = run_sql(conn, sql) if sql else (None, "No SQL found in model output")
    return {"question": question, "raw": raw, "sql": sql, "rows": rows, "error": err}


def demo_db() -> sqlite3.Connection:
    """Tiny in-memory DB for trying things out."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE department (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE employee (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, salary REAL,
            dept_id INTEGER REFERENCES department(id)
        );
        INSERT INTO department VALUES (1,'Engineering'),(2,'Sales'),(3,'HR');
        INSERT INTO employee VALUES
            (1,'Asha',120000,1),(2,'Ben',95000,1),(3,'Chen',70000,2),
            (4,'Dara',65000,2),(5,'Eli',80000,3);
        """
    )
    return conn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--db", help="Path to a SQLite file (default: built-in demo DB)")
    ap.add_argument("--evidence", default="")
    ap.add_argument("--show-raw", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db) if args.db else demo_db()
    res = ask(conn, HFGenerator(args.model), args.question, args.evidence)
    if args.show_raw:
        print("--- raw output ---\n", res["raw"], "\n------------------")
    print("SQL:   ", res["sql"])
    print("Error: ", res["error"]) if res["error"] else print("Rows:  ", res["rows"])


if __name__ == "__main__":
    main()
