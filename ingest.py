"""Build the store once:  python ingest.py  (or  python ingest.py --rows 2000)

CSV -> SQLite (every row) + numpy vectors (most recent narratives).
"""
import argparse
import re
import sqlite3
import sys

import numpy as np
import ollama
import pandas as pd

from config import DATA_DIR, DB_PATH, EMBED_MODEL, IDS_PATH, STORE_DIR, TABLE, VECTORS_PATH


def embed(texts, prefix):
    """nomic-embed-text expects 'search_document: ' / 'search_query: ' prefixes."""
    vecs = np.array(ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts])["embeddings"],
                    dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def find_data_file():
    files = [p for p in DATA_DIR.glob("*") if p.suffix.lower() in {".csv", ".zip"}]
    return max(files, key=lambda p: p.stat().st_size) if files else None


def load_csv(path):
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [re.sub(r"[^0-9a-z]+", "_", c.lower()).strip("_") for c in df.columns]
    for c in df.columns:
        if "date" in c and "year" not in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            dates = pd.to_datetime(df[c], errors="coerce", format="mixed")
            if dates.notna().mean() > 0.8:
                df[c] = dates.dt.strftime("%Y-%m-%d")
                df["year"] = dates.dt.year
    df.insert(0, "row_id", range(len(df)))
    return df


def narrative_column(df):
    """The free-text column = the text column with the longest average length."""
    text_cols = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    return max(text_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1000, help="narratives to embed (most recent first)")
    args = p.parse_args()

    path = find_data_file()
    if not path:
        sys.exit("Put the incident CSV (or .zip) in the data/ folder first.")

    print(f"Reading {path.name} ...")
    df = load_csv(path)
    text_col = narrative_column(df)
    print(f"{len(df):,} rows. Narrative column: {text_col}")

    STORE_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        df.to_sql(TABLE, con, if_exists="replace", index=False)
    print("Saved SQL table.")

    sub = df[df[text_col].notna()]
    if "year" in sub.columns:
        sub = sub.sort_values("year", ascending=False)
    sub = sub.head(args.rows)

    vecs = []
    texts = sub[text_col].astype(str).tolist()
    for i in range(0, len(texts), 64):
        vecs.append(embed(texts[i:i + 64], "search_document: "))
        print(f"\rEmbedding {min(i + 64, len(texts)):,}/{len(texts):,}", end="", flush=True)

    np.save(VECTORS_PATH, np.vstack(vecs))
    np.save(IDS_PATH, sub["row_id"].to_numpy())
    print(f"\nDone. Now run:  python -m streamlit run app.py")


if __name__ == "__main__":
    main()
