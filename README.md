# H&S Incident Q&A (simple)

Minimal agentic RAG, fully local. Two LLM calls per question:
1. **Route**: the model picks `sql` (counts, rankings) or `search` (find/describe incidents) and writes the query
2. **Answer**: the model answers from the SQL results or the matched narratives

## Files
| File | Job |
|---|---|
| `config.py` | Paths and models |
| `ingest.py` | Run once: CSV → SQLite + narrative embeddings (numpy) |
| `agent.py` | Router + SQL + vector search + answer |
| `app.py` | Streamlit chat |

## Setup
```
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
py -V:3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```
python ingest.py
python -m streamlit run app.py
```
