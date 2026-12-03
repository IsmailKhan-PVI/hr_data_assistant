"""Run the current SLM-SQL generator against each question in a text file.

Examples:
    python run_queries.py
    python run_queries.py --model cycloneboy/SLM-SQL-1.5B --limit 10
    python run_queries.py --queries test_queries.txt --db data/tag_portal.db
    python run_queries.py --schema-doc none
    python run_queries.py --show-schema

Results are written incrementally to run_results_<model>.json by default.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

from slm_sql_demo import (
    DEFAULT_MODEL,
    Generator,
    HFGenerator,
    build_prompt,
    connect_read_only,
    extract_sql,
    run_sql,
)

ROOT = Path(__file__).parent

TABLE_NOTES = {
    "mst_tag_locations": "Master list of office locations. Referenced by the `location` column of other tables.",
    "mst_tag_department": "Master list of departments. Referenced by the `department` column of other tables.",
    "mst_tag_designation": "Master list of job titles (designations); `department` points to mst_tag_department.id.",
    "employee_data": "One row per employee. Main table for people questions.",
    "tag_requisitions_data": "Hiring requisitions (open positions). Currently has no rows.",
    "tag_candidate_data": "Candidates with job offers. Currently has no rows.",
}

# (table, column) -> note
COLUMN_NOTES = {
    ("employee_data", "location"): "id of mst_tag_locations (NOT a name); join to get location_name",
    ("employee_data", "department"): "id of mst_tag_department (NOT a name); join to get department_name",
    ("employee_data", "designation"): "id of mst_tag_designation; join to get the title (column `designations`)",
    ("employee_data", "reporting_manager_id"): "id of the manager's row in employee_data (self-join); NULL if none",
    ("employee_data", "employee_name"): "full name, e.g. 'Hardik Bhesaniya'; match partial names with LIKE '%...%'",
    ("employee_data", "employee_number"): "company employee code such as 'PV435'",
    ("employee_data", "date_of_joining"): "joining date as ISO text 'YYYY-MM-DD'; use strftime('%Y', ...) for year/month",
    ("employee_data", "exit_date"): "date the employee left; NULL while still employed",
    ("employee_data", "work_experience"): "prior total experience text; currently empty for all employees",
    ("employee_data", "employee_status"): "employment status, e.g. 'Working'",
    ("mst_tag_designation", "designations"): "job title text, e.g. 'Python Developer'",
    ("mst_tag_designation", "department"): "id of mst_tag_department",
    ("tag_requisitions_data", "location"): "id of mst_tag_locations",
    ("tag_requisitions_data", "department"): "id of mst_tag_department",
    ("tag_requisitions_data", "designation_id"): "id of mst_tag_designation",
    ("tag_requisitions_data", "approval_status"): "e.g. 'Pending'",
    ("tag_candidate_data", "location"): "id of mst_tag_locations",
    ("tag_candidate_data", "department"): "id of mst_tag_department",
    ("tag_candidate_data", "designation_id"): "id of mst_tag_designation",
    ("tag_candidate_data", "actual_date_of_joining"): "date the candidate actually joined; NULL if not joined",
    ("tag_candidate_data", "offer_status"): "e.g. 'Offered'",
}

# Low-cardinality columns whose real values are listed for the model.
VALUE_COLUMNS = [
    ("mst_tag_locations", "location_name"),
    ("mst_tag_department", "department_name"),
    ("employee_data", "employee_status"),
    ("employee_data", "gender"),
]
AUDIT_COLUMNS = {"created_by", "created_date", "modified_by", "modified_date", "is_active"}


def rich_schema(conn: sqlite3.Connection) -> str:
    """CREATE TABLE statements plus table/column notes, join hints and real sample values."""
    parts = []
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    table_columns = {}
    for (table,) in tables:
        quoted_table = '"' + table.replace('"', '""') + '"'
        n = conn.execute(f"SELECT COUNT(*) FROM {quoted_table}").fetchone()[0]
        cols = conn.execute(f"PRAGMA table_info({quoted_table})").fetchall()
        table_columns[table] = {col[1] for col in cols}
        fks = [
            f'    FOREIGN KEY ("{fk[3]}") REFERENCES "{fk[2]}"("{fk[4]}")'
            for fk in conn.execute(f"PRAGMA foreign_key_list({quoted_table})")
        ]
        has_fks = bool(fks)
        lines = []
        for _, name, ctype, notnull, _, pk in cols:
            if name in AUDIT_COLUMNS:
                continue  # audit noise; omitted to keep the prompt short for a small model
            line = f"    {name} {ctype}{' PRIMARY KEY' if pk else ''}{' NOT NULL' if notnull else ''}"
            note = COLUMN_NOTES.get((table, name))
            lines.append((line, note))
        cols_out = [(l, note) for l, note in lines]
        body_lines = []
        for idx, (l, note) in enumerate(cols_out):
            last_col = idx == len(cols_out) - 1
            comma = "," if not last_col or has_fks else ""
            body_lines.append(f"{l}{comma}" + (f"  -- {note}" if note else ""))
        body = "\n".join(body_lines)
        if fks:
            body += "\n" + ",\n".join(fks)
        parts.append(f"-- {TABLE_NOTES.get(table, '')} ({n} rows)\nCREATE TABLE {table} (\n{body}\n);")

    values = []
    for table, col in VALUE_COLUMNS:
        if table in table_columns and col in table_columns[table]:
            quoted_table = '"' + table.replace('"', '""') + '"'
            quoted_col = '"' + col.replace('"', '""') + '"'
            vals = [
                r[0]
                for r in conn.execute(
                    f"SELECT DISTINCT {quoted_col} FROM {quoted_table} "
                    f"WHERE {quoted_col} IS NOT NULL ORDER BY 1"
                )
            ]
            values.append(f"- {table}.{col}: {vals}")
    if "mst_tag_designation" in table_columns and "designations" in table_columns["mst_tag_designation"]:
        designations = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT designations FROM mst_tag_designation ORDER BY 1 LIMIT 15"
            )
        ]
        values.append(f"- mst_tag_designation.designations (sample): {designations}")

    hints = [
        "Join hints:",
        "- employee_data.location = mst_tag_locations.id; employee_data.department = mst_tag_department.id; "
        "employee_data.designation = mst_tag_designation.id",
        "- Manager of an employee: JOIN employee_data m ON m.id = e.reporting_manager_id",
        "- Never invent tables/columns. There are no salary, age, or name columns other than those listed.",
    ]
    return "\n\n".join(parts) + "\n\nKnown values:\n" + "\n".join(values) + "\n\n" + "\n".join(hints)


def default_schema_doc(db_path: str | Path) -> Path:
    """Convention: data/foo.db is documented by data/foo_schema.md."""
    p = Path(db_path)
    return p.with_name(f"{p.stem}_schema.md")


def load_schema_doc(path: str | Path | None) -> str:
    """Markdown schema documentation, trimmed for the prompt.

    Mermaid diagrams are dropped (they restate the DDL and cost ~1k tokens) and
    [text](link) becomes text. Returns "" when the path is None/'none' or missing.
    """
    if not path or str(path).lower() == "none" or not Path(path).is_file():
        return ""
    text = Path(path).read_text(encoding="utf-8-sig")
    text = re.sub(r"```mermaid.*?```\s*", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def prompt_schema(conn: sqlite3.Connection, schema_doc: str = "") -> str:
    """The text that fills the prompt's schema section: rich DDL plus optional documentation."""
    schema = rich_schema(conn)
    if schema_doc:
        schema += ("\n\nSchema documentation (relationships, join patterns and data notes; "
                   "follow it when writing the query):\n" + schema_doc)
    return schema


def ask(
    conn: sqlite3.Connection,
    gen: Generator,
    question: str,
    context: str,
    schema_doc: str = "",
) -> dict:
    """Generate and execute SQL using the current SLM-SQL generator interface."""
    prompt = build_prompt(prompt_schema(conn, schema_doc), question, context)
    raw = gen.generate(prompt)
    sql = extract_sql(raw)
    rows, err = run_sql(conn, sql) if sql else (None, "No SQL found in model output")
    return {"question": question, "raw": raw, "sql": sql, "rows": rows, "error": err, "prompt": prompt}


def build_context() -> str:
    now = datetime.now().astimezone()
    return (
        f"Current date and time: {now:%Y-%m-%d %H:%M:%S} ({now:%A}, {now.tzname()}). "
        f"Current year: {now.year}."
    )


def run_batch(
    conn: sqlite3.Connection,
    gen: Generator,
    questions: list[str],
    schema_doc: str,
    out_path: Path,
    max_rows: int = 5,
) -> list[dict]:
    """Run questions sequentially and persist progress after each question."""
    results = []
    for i, question in enumerate(questions, 1):
        context = build_context()
        started = time.time()
        res = ask(conn, gen, question, context, schema_doc)
        rows = res["rows"]
        record = {
            "n": i,
            "question": question,
            "context": context,
            "sql": res["sql"],
            "error": res["error"],
            "row_count": None if rows is None else len(rows),
            "rows": (rows or [])[:max_rows],
            "seconds": round(time.time() - started, 1),
            "raw": res["raw"],
        }
        results.append(record)

        print(f"\n[{i}/{len(questions)}] {question}")
        print("  SQL:   ", " ".join((record["sql"] or "None").split()))
        if record["error"]:
            print("  ERROR: ", record["error"])
        else:
            print(f"  ROWS:   {record['row_count']} -> {record['rows']}")
        out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--queries", default=str(ROOT / "test_queries.txt"))
    ap.add_argument("--db", default=str(ROOT / "data" / "tag_portal.db"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-rows", type=int, default=5, help="rows to print/save per query")
    ap.add_argument("--show-schema", action="store_true", help="print the enriched schema and exit")
    ap.add_argument("--schema-doc",
                    help="markdown schema documentation to include in the prompt "
                         "(default: <db name>_schema.md next to the DB if it exists; 'none' to disable)")
    ap.add_argument("--out", help="path for the JSON results file")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 0:
        ap.error("--limit must be zero or greater")
    if args.max_rows < 0:
        ap.error("--max-rows must be zero or greater")

    schema_doc = load_schema_doc(args.schema_doc or default_schema_doc(args.db))
    model_name = args.model.rstrip("/").split("/")[-1]
    out_path = Path(args.out) if args.out else ROOT / f"run_results_{model_name}.json"
    conn = connect_read_only(args.db)
    try:
        schema = prompt_schema(conn, schema_doc)
        if args.show_schema:
            print(schema)
            return

        questions = [
            q.strip()
            for q in Path(args.queries).read_text(encoding="utf-8-sig").splitlines()
            if q.strip()
        ]
        if args.limit is not None:
            questions = questions[:args.limit]

        results = run_batch(
            conn,
            HFGenerator(args.model),
            questions,
            schema_doc,
            out_path,
            args.max_rows,
        )
    finally:
        conn.close()

    ok = sum(record["error"] is None for record in results)
    print(f"\nDone: {ok}/{len(results)} queries executed without error. Saved {out_path}")


if __name__ == "__main__":
    main()
