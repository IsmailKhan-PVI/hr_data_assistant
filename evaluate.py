"""
Batch execution-accuracy check for the SQL model (BIRD-style: compare result sets).

Input JSON: a list of {"question": ..., "gold_sql": ..., "evidence": "(optional)"}

    python evaluate.py examples/demo_eval.json
    python evaluate.py my_set.json --db my.sqlite --model cycloneboy/SLM-SQL-1.5B --out results.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3

from slm_sql_demo import DEFAULT_MODEL, Generator, HFGenerator, build_prompt, demo_db, extract_sql, get_schema, same_result


def evaluate(conn: sqlite3.Connection, gen: Generator, items: list[dict]) -> dict:
    schema = get_schema(conn)
    details = []
    for it in items:
        raw = gen.generate(build_prompt(schema, it["question"], it.get("evidence", "")))
        sql = extract_sql(raw)
        ok = bool(sql) and same_result(conn, sql, it["gold_sql"])
        details.append({"question": it["question"], "pred_sql": sql, "gold_sql": it["gold_sql"], "correct": ok})
    correct = sum(d["correct"] for d in details)
    return {
        "total": len(details),
        "correct": correct,
        "execution_accuracy": correct / len(details) if details else 0.0,
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file")
    ap.add_argument("--db", help="SQLite file (default: built-in demo DB)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", help="Write full results JSON here")
    args = ap.parse_args()

    with open(args.eval_file, encoding="utf-8") as f:
        items = json.load(f)
    conn = sqlite3.connect(args.db) if args.db else demo_db()
    res = evaluate(conn, HFGenerator(args.model), items)

    for d in res["details"]:
        print(("PASS " if d["correct"] else "FAIL ") + d["question"])
        if not d["correct"]:
            print("     pred:", d["pred_sql"])
    print(f"\nExecution accuracy: {res['correct']}/{res['total']} = {res['execution_accuracy']:.1%}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
