"""Small agent: the model picks an action (sql / search / answer), sees the result, and repeats
up to MAX_STEPS times. Then it writes the final answer from everything it found."""
import json
import sqlite3

import numpy as np
import ollama
import pandas as pd

from config import CHAT_MODEL, DB_PATH, IDS_PATH, TABLE, TOP_K, VECTORS_PATH
from ingest import embed, narrative_column

MAX_STEPS = 3

ACTION_FORMAT = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["sql", "search", "answer"]},
        "input": {"type": "string"},
    },
    "required": ["thought", "action", "input"],
}


# ---------- data ----------
def read_sql(sql):
    if not sql.strip().lower().startswith(("select", "with")):
        raise ValueError("Only SELECT queries are allowed.")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, con)
    finally:
        con.close()


def schema():
    """Column names with a few example values, so the model writes valid SQL."""
    sample = read_sql(f"SELECT * FROM {TABLE} LIMIT 2000")
    text_col = narrative_column(sample)
    lines = []
    for c in sample.columns:
        if c == text_col:
            lines.append(f"- {c}: free-text narrative")
        elif sample[c].nunique() <= 30:
            lines.append(f"- {c}: e.g. {', '.join(map(str, sample[c].dropna().value_counts().index[:4]))}")
        else:
            lines.append(f"- {c}")
    return "\n".join(lines), text_col


def search(query, text_col):
    vectors, ids = np.load(VECTORS_PATH), np.load(IDS_PATH)
    scores = vectors @ embed([query], "search_query: ")[0]
    top = np.argsort(-scores)[:TOP_K]
    hits = read_sql(f"SELECT * FROM {TABLE} WHERE row_id IN ({','.join(str(int(ids[i])) for i in top)})")
    hits["similarity"] = hits["row_id"].map({int(ids[i]): round(float(scores[i]), 2) for i in top})
    return hits.sort_values("similarity", ascending=False)


# ---------- tools ----------
def do_step(action, text, text_col):
    """Run one action. Returns (observation text for the model, DataFrame for the UI)."""
    try:
        if action == "sql":
            df = read_sql(text)
            return df.head(20).to_csv(index=False), df
        hits = search(text, text_col)
        obs = "\n\n".join(f"[row {r.row_id}] {getattr(r, text_col)}" for r in hits.itertuples())
        return obs, hits
    except Exception as e:
        return f"ERROR: {e}. Fix the query and try again.", None


# ---------- agent ----------
def next_action(question, cols, history):
    done = "\n\n".join(f"Step {i + 1}: {s['action']} -> {s['input']}\nResult:\n{s['observation'][:1500]}"
                       for i, s in enumerate(history)) or "Nothing yet."
    prompt = f"""You answer questions about workplace injury reports in SQLite table `{TABLE}`.
Columns:
{cols}

Actions:
- "sql": counts, totals, rankings, trends. input = a SQLite SELECT with LIMIT 20. Match text with LOWER(col) LIKE '%word%'.
- "search": find or describe incidents. input = a short search phrase.
- "answer": you have enough information. input = "done".

Pick ONE action. Use the results so far; don't repeat a step. If a step errored, fix it.
Questions with two parts (e.g. numbers AND examples) need two steps.

Question: {question}

Steps so far:
{done}"""
    reply = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}],
                        format=ACTION_FORMAT, options={"temperature": 0})
    return json.loads(reply.message.content)


def answer_stream(question, history):
    data = "\n\n".join(f"From {s['action']} ({s['input']}):\n{s['observation'][:3000]}" for s in history)
    prompt = f"""Answer the question using only the data below. Be brief and use bullet points.
If the data doesn't answer it, say so. Mention row numbers for any incidents you describe.

Data:
{data or "No data found."}

Question: {question}"""
    stream = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}], stream=True)
    for part in stream:
        yield part.message.content


def run(question, on_step=None):
    """Returns (steps, answer generator). Each step: thought, action, input, observation, df."""
    cols, text_col = schema()
    steps = []
    for _ in range(MAX_STEPS):
        plan = next_action(question, cols, steps)
        if plan.get("action") == "answer" and steps:
            break
        if plan.get("action") in ("sql", "search") and plan.get("input"):
            action, text = plan["action"], plan["input"]
        else:  # tried to answer with no data yet -> search the question itself
            action, text = "search", question
        observation, df = do_step(action, text, text_col)
        step = {"thought": plan.get("thought", ""), "action": action, "input": text,
                "observation": observation, "df": df}
        steps.append(step)
        if on_step:
            on_step(step)
    return steps, answer_stream(question, steps)
