"""
Two-model assistant.

  user message
      |
  [chat model]  -> CHAT: reply directly            (greetings, thanks, "what can you do?")
      |          -> SQL: standalone question        (follow-ups rewritten, e.g. "and in Sales?")
      |
  [SLM-SQL]     -> SQL -> run on SQLite
      |
  [chat model]  -> short natural-language answer from the rows

Why split: SLM-SQL is tuned for one thing (schema + self-contained question -> SQL)
and does poorly with chit-chat or pronouns like "them" / "that department".
The chat model handles those, so SLM-SQL only ever sees clean questions.

Usage:
    python assistant.py                       # interactive, demo DB
    python assistant.py --db my.sqlite
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from typing import Protocol

from slm_sql_demo import DEFAULT_MODEL, Generator, HFGenerator, demo_db, extract_sql, get_schema, build_prompt, run_sql

DEFAULT_CHAT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_ROWS_IN_ANSWER = 20

ROUTER_SYSTEM = """You are the front end of a database assistant.
The database has these tables:
{tables}

Reply in EXACTLY one of these two forms, nothing else:
SQL: <one complete, self-contained question about the data; replace pronouns and references using the conversation so far>
CHAT: <your reply to the user>

Use SQL when the user wants information that lives in the database.
Use CHAT for greetings, thanks, questions about what you can do, or when you need to ask for clarification."""

ANSWER_SYSTEM = (
    "You answer questions about database results. Use ONLY the rows provided. "
    "Be brief (one or two sentences). Do not invent data."
)


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------
def table_summary(conn: sqlite3.Connection) -> str:
    """Compact 'table(col, col, ...)' lines for the router prompt (cheaper than full DDL)."""
    lines = []
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for (t,) in tables:
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
        lines.append(f"- {t}({', '.join(cols)})")
    return "\n".join(lines)


def parse_route(text: str) -> tuple[str, str]:
    """Return ('SQL'|'CHAT', payload). Falls back to CHAT if the small model ignores the format."""
    m = re.search(r"^\s*(SQL|CHAT)\s*:\s*(.+)", text.strip(), flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return "CHAT", text.strip()
    kind, payload = m.group(1).upper(), m.group(2).strip()
    if kind == "CHAT":
        # a model sometimes appends a second "SQL:" line; keep only the first reply
        payload = re.split(r"\n\s*SQL\s*:", payload, flags=re.IGNORECASE)[0].strip()
    else:
        payload = payload.splitlines()[0].strip()
    return kind, payload


def format_rows(rows: list[tuple]) -> str:
    shown = rows[:MAX_ROWS_IN_ANSWER]
    text = "\n".join(str(r) for r in shown) or "(no rows)"
    if len(rows) > len(shown):
        text += f"\n... and {len(rows) - len(shown)} more rows"
    return text


# --------------------------------------------------------------------------
# Chat model interface + HF implementation
# --------------------------------------------------------------------------
class ChatModel(Protocol):
    def chat(self, messages: list[dict]) -> str: ...


class HFChat:
    def __init__(self, model_id: str = DEFAULT_CHAT_MODEL, max_new_tokens: int = 256):
        self.model_id, self.max_new_tokens = model_id, max_new_tokens
        self._tok = self._model = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._model.eval()

    def chat(self, messages: list[dict]) -> str:
        if self._model is None:
            self._load()
        import torch

        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
class Assistant:
    def __init__(self, conn: sqlite3.Connection, chat: ChatModel, sql_gen: Generator, max_history: int = 6):
        self.conn, self.chat, self.sql_gen = conn, chat, sql_gen
        self.max_history = max_history  # number of recent messages shown to the router
        self.history: list[dict] = []
        self._router_system = ROUTER_SYSTEM.format(tables=table_summary(conn))
        self._schema = get_schema(conn)

    def respond(self, user_msg: str) -> dict:
        routed = self.chat.chat(
            [{"role": "system", "content": self._router_system}]
            + self.history[-self.max_history:]
            + [{"role": "user", "content": user_msg}]
        )
        route, payload = parse_route(routed)
        result = {"route": route, "question": None, "sql": None, "rows": None, "error": None}

        if route == "CHAT":
            reply = payload
        else:
            result["question"] = payload
            raw = self.sql_gen.generate(build_prompt(self._schema, payload))
            sql = extract_sql(raw)
            rows, err = run_sql(self.conn, sql) if sql else (None, "No SQL found in model output")
            result.update(sql=sql, rows=rows, error=err)
            if err:
                reply = "I couldn't build a working query for that. Could you rephrase or be more specific?"
            else:
                reply = self.chat.chat(
                    [
                        {"role": "system", "content": ANSWER_SYSTEM},
                        {"role": "user", "content": f"Question: {payload}\nRows:\n{format_rows(rows)}"},
                    ]
                )

        self.history += [{"role": "user", "content": user_msg}, {"role": "assistant", "content": reply}]
        result["reply"] = reply
        return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--sql-model", default=DEFAULT_MODEL)
    ap.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    ap.add_argument("--debug", action="store_true", help="show routing, SQL and rows")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db) if args.db else demo_db()
    bot = Assistant(conn, HFChat(args.chat_model), HFGenerator(args.sql_model))
    print("Ask about your data (Ctrl+C to quit).")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not msg:
            continue
        r = bot.respond(msg)
        if args.debug:
            print(f"[{r['route']}] q={r['question']!r}\n[sql] {r['sql']}\n[rows] {r['rows']} err={r['error']}")
        print("bot>", r["reply"])


if __name__ == "__main__":
    main()
