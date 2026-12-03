import json
from pathlib import Path

from evaluate import evaluate
from slm_sql_demo import demo_db, run_sql

EVAL_FILE = Path(__file__).parent / "examples" / "demo_eval.json"


class MapGenerator:
    """Answers each question from a dict; anything unknown gets junk."""

    def __init__(self, answers):
        self.answers = answers

    def generate(self, prompt):
        for q, sql in self.answers.items():
            if q in prompt:
                return f"```sql\n{sql}\n```"
        return "no idea"


def test_example_gold_sql_all_valid():
    conn = demo_db()
    for it in json.loads(EVAL_FILE.read_text(encoding="utf-8")):
        rows, err = run_sql(conn, it["gold_sql"])
        assert err is None and rows, it["question"]


def test_perfect_model_scores_100():
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    gen = MapGenerator({it["question"]: it["gold_sql"] for it in items})
    res = evaluate(demo_db(), gen, items)
    assert res["correct"] == res["total"] == len(items)
    assert res["execution_accuracy"] == 1.0


def test_wrong_and_missing_answers_are_counted():
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    gen = MapGenerator({items[0]["question"]: "SELECT 123"})  # wrong result; rest return junk
    res = evaluate(demo_db(), gen, items)
    assert res["correct"] == 0
    assert res["details"][1]["pred_sql"] is None
