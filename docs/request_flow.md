# How a question becomes an answer

This describes what [assistant.py](../assistant.py) does for each message typed at the `you>` prompt.
Two local models cooperate:

| Role | Default model | Job |
|---|---|---|
| **Chat LLM** (`HFChat`) | `Qwen/Qwen2.5-1.5B-Instruct` | Routes the message, then phrases the final answer in natural language |
| **SQL SLM** (`HFGenerator`, from [slm_sql_demo.py](../slm_sql_demo.py)) | `cycloneboy/SLM-SQL-0.5B` | Turns a plain-language question into one SQLite query |

The database (`data/tag_portal.db`) is opened **read-only**, and only `SELECT`/`WITH` statements are executed.

## Flow

```mermaid
flowchart TD
    U[User message] --> R["1. Chat LLM: router<br/>(system prompt = tables + TAG join guidance)"]
    R -->|"CHAT: ..."| C[Reply is the router's own text]
    R -->|"SQL: question"| Q[Self-contained question]
    R -->|unformatted / SQL text| F["Fallback: use the original user message as the question"]
    F --> Q
    Q --> S["2. SQL SLM<br/>(prompt = DDL + join guidance + question)"]
    S --> X["3. extract_sql<br/>(strip think/answer tags and code fences)"]
    X -->|no SQL| E["Error reply: ask user to rephrase"]
    X --> D["4. run_sql on read-only SQLite"]
    D -->|SQLite error / non-SELECT| E
    D -->|rows| A["5. Chat LLM: answerer<br/>(question + up to 20 rows)"]
    A --> O[Natural-language reply]
    C --> O
    E --> O
    O --> P["Printed: bot reply + Results block (raw rows)"]
```

## Steps in detail

### 0. Startup
- `main()` opens the DB with `connect_read_only`.
- If `--db` is the default TAG database, `tag_schema_context(conn)` reads the *Foreign keys*, *Logical relationships* and *Common join patterns* sections of [tag_portal_schema.md](../data/tag_portal_schema.md) and adds the live distinct `employee_status` values. Row counts from the doc are deliberately not copied, because the doc can go stale. Custom databases get no TAG-specific notes.
- `Assistant.__init__` builds two prompts once:
  - **Router system prompt** (`ROUTER_SYSTEM`): a compact `table(col, ...)` list from `table_summary` plus the schema context.
  - **SQL schema prompt**: the full `CREATE TABLE` DDL from `get_schema` plus the same schema context.

### 1. Routing (Chat LLM)
`Assistant.respond` sends the router system prompt, the last 6 history messages (`max_history`) and the new message. The router must answer in exactly one form:

- `SQL: <self-contained question>` for anything that needs data. Pronouns are resolved from history, so "and in Pune?" becomes a full question.
- `CHAT: <reply>` for greetings, thanks, capability questions or clarification.

`parse_route` reads this. Small models often break the format, so `respond` has guards:

| Router output | Handling |
|---|---|
| No `SQL:`/`CHAT:` prefix (`UNROUTED`) | Treated as SQL, using the original user message |
| `CHAT:` whose text contains `SELECT … FROM` or a SQL fence | Treated as SQL, using the original user message |
| `SQL:` whose payload is itself SQL (starts with a fence, `SELECT` or `WITH`) | Payload replaced by the original user message |

### 2. SQL generation (SQL SLM)
`build_prompt(schema, question)` fills `PROMPT_TEMPLATE`. The SLM returns text that may include reasoning, `<answer>` tags or a fenced block.

### 3. Extracting the query
`extract_sql` drops `<think>…</think>` reasoning, takes the **last** fenced SQL block (or the first `SELECT`/`WITH` found), and strips `<answer>` tags. If nothing is found, the error is `No SQL found in model output`.

### 4. Execution
`run_sql` rejects anything not starting with `SELECT`/`WITH`, then runs it on the read-only connection and returns `(rows, error)`. SQLite errors (wrong table or column, bad syntax) come back as the error text instead of raising.

### 5. Natural-language answer (Chat LLM)
- **Success:** the chat LLM gets `ANSWER_SYSTEM` ("use ONLY the rows provided, be brief") with the question and `format_rows(rows)`, which shows at most 20 rows and adds "... and N more rows".
- **Error:** no second model call; the reply is a fixed "I couldn't build a working query… rephrase" message.
- **CHAT route:** the router's text is the reply.

The user and reply messages are appended to `history` for the next turn.

### 6. Output
The CLI prints `bot> <reply>`, then a `Results:` block with the raw rows (or `(no rows)`). The Results block is authoritative: the chat LLM sometimes omits rows when summarising. With `--debug`, each stage is also printed as it happens, under a `=== <stage> ===` header:

| # | Stage | What is shown |
|--:|---|---|
| 1 | Router input | System prompt (tables + join guidance), recent history and the user message sent to the chat LLM |
| 2 | Router output | Raw chat LLM reply |
| 3 | Route decision | `SQL`/`CHAT` and the question after the fallback guards |
| 4 | SQL model input | Full prompt sent to the SLM (DDL, join guidance, question) |
| 5 | SQL model raw output | Unprocessed SLM text |
| 6 | Extracted SQL | Query after `extract_sql` |
| 7 | Query result | Rows (max 20 shown) or the SQLite error |
| 8 | Answer input | Question and rows sent to the chat LLM |
| 9 | Final reply | The natural-language answer |

Stages 4 to 8 appear only for data questions; a `CHAT` route prints 1 to 3 and 9. Tracing goes through the optional `trace(stage, text)` callback on `Assistant`.

## Example

```
you> How many employees are in each department?
[router]  SQL: How many employees are in each department?
[SQL SLM] SELECT d.department_name, COUNT(*) FROM employee_data e
          JOIN mst_tag_department d ON d.id = e.department GROUP BY d.department_name;
[SQLite]  [('Civil', 41), ('Engineering', 60), ...]
[answer]  Civil has 41 employees, Engineering has 60, ...
```

(Illustrative only; actual counts and wording come from the live DB and models.)

## Known limitations

- The 0.5B SQL model can still hallucinate columns, add spurious year filters, or use exact name equality where `LIKE` is needed. These show up as errors or empty results.
- The meaning of `employee_status` (`Active` vs `Working`) is not defined in the prompt, so "currently working" questions can undercount.
- Both models load with `use_kernels=False` because the optional Hugging Face kernels need Triton, which is not available on Windows.
