# SLM-SQL Assistant

A small two-model assistant that answers questions about a SQLite database.

- **SQL model:** [`cycloneboy/SLM-SQL-0.5B`](https://github.com/CycloneBoy/slm_sql) (or 1.5B) turns a question plus schema into SQL.
- **Chat model:** `Qwen/Qwen2.5-1.5B-Instruct` handles conversation: it routes each message, rewrites follow-ups into standalone questions, and turns result rows into a short answer.

```
user message
   |
[chat model] --CHAT--> reply directly (greetings, "what can you do?")
   |
   SQL: standalone question
   |
[SLM-SQL] -> SQL -> run read-only on SQLite
   |
[chat model] -> short answer from the rows
```

If the SQL fails or is missing, the assistant asks you to rephrase. It never lets the chat model guess an answer.

## Setup

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Linux / macOS / WSL:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads the models from HuggingFace (about 1.3 GB for SLM-SQL-0.5B, about 3 GB for the chat model) into the HF cache.

## Run

```bash
python assistant.py --debug                  # interactive chat on data/tag_portal.db
python assistant.py --db my.sqlite           # your own existing SQLite file
python slm_sql_demo.py "Who earns the most?" --show-raw     # SQL model only
python evaluate.py examples/demo_eval.json --out results.json   # execution accuracy
```
Useful flags: `--sql-model cycloneboy/SLM-SQL-1.5B` for higher accuracy, `--chat-model Qwen/Qwen2.5-0.5B-Instruct` for lower memory.
The assistant opens the database read-only and prints the SQL results after its
response. Use `--debug` to print every intermediate step (see [docs/request_flow.md](docs/request_flow.md)).
For the default TAG database, the router and SQL model receive relationship and
join guidance from `data/tag_portal_schema.md` and current employee status values.
Other databases use their own extracted SQLite schema without TAG-specific notes.

## Test

```bash
pytest                       # fast tests with fake models, no download
RUN_MODEL=1 pytest -s        # also runs the real-model tests (Windows: set RUN_MODEL=1)
```

## Files

| File | Purpose |
|---|---|
| `slm_sql_demo.py` | Schema extraction, prompt, SQL extraction, safe execution, SLM-SQL wrapper, demo DB |
| `assistant.py` | Two-model orchestration and interactive CLI |
| `evaluate.py` | Batch execution-accuracy runner over a JSON question/gold-SQL file |
| `examples/demo_eval.json` | Sample eval set for the demo DB |
| `test_*.py` | Unit tests (fakes) plus opt-in real-model tests |

## Notes and limits

- The SLM-SQL repo has no inference code yet, so the prompt follows the OmniSQL-style template the models were trained on. If output looks off, edit `PROMPT_TEMPLATE` in `slm_sql_demo.py` and check the raw output with `--show-raw`.
- The router relies on a small model following a `SQL:` / `CHAT:` format. If it ignores the format, the original message is sent to the SQL model instead of accepting an unverified answer; non-database chat may need rephrasing. Use `--debug` to see the router input and output.
- Only `SELECT` / `WITH` queries are executed.
- Licence: the HuggingFace pages for SLM-SQL show CC-BY-NC-4.0, while the GitHub repo is Apache-2.0. Check before any commercial use. Qwen2.5-1.5B-Instruct is Apache-2.0.
- Not tested with the real models in the environment where this was written (no HuggingFace access). Run `RUN_MODEL=1 pytest -s` first.
