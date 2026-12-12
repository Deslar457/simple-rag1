"""Simplest agentic RAG: 1 LLM call picks the route (SQL or search), 1 LLM call writes the answer."""
import json
import sqlite3

import numpy as np
import ollama
import pandas as pd

from config import CHAT_MODEL, DB_PATH, IDS_PATH, TABLE, TOP_K, VECTORS_PATH
from ingest import embed, narrative_column

ROUTE_FORMAT = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["sql", "search"]},
        "sql": {"type": "string"},
        "search": {"type": "string"},
    },
    "required": ["route"],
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


# ---------- agent ----------
def route(question, cols):
    prompt = f"""You answer questions about workplace injury reports in SQLite table `{TABLE}`.
Columns:
{cols}

Choose ONE route:
- "sql" for counts, totals, rankings, trends. Write a SQLite SELECT with LIMIT 20. Match text with LOWER(col) LIKE '%word%'.
- "search" for finding or describing incidents. Write a short search phrase.

Question: {question}"""
    reply = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}],
                        format=ROUTE_FORMAT, options={"temperature": 0})
    return json.loads(reply.message.content)


def answer_stream(question, context):
    prompt = f"""Answer the question using only the data below. Be brief and use bullet points.
If the data doesn't answer it, say so. Mention row_ids for any incidents you describe.

Data:
{context}

Question: {question}"""
    stream = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}], stream=True)
    for part in stream:
        yield part.message.content


def run(question):
    """Returns (route, sources DataFrame, sql or search phrase, answer generator)."""
    cols, text_col = schema()
    plan = route(question, cols)

    if plan.get("route") == "sql" and plan.get("sql"):
        try:
            df = read_sql(plan["sql"])
            return "sql", df, plan["sql"], answer_stream(question, df.head(20).to_csv(index=False))
        except Exception:
            pass  # bad SQL -> fall back to search

    phrase = plan.get("search") or question
    hits = search(phrase, text_col)
    context = "\n\n".join(f"[row {r.row_id}] {getattr(r, text_col)}" for r in hits.itertuples())
    return "search", hits, phrase, answer_stream(question, context)
