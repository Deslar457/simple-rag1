import streamlit as st

import agent
from config import CHAT_MODEL, VECTORS_PATH

st.set_page_config(page_title="H&S Incident Q&A", page_icon="🦺")
st.title("🦺 H&S Incident Q&A")
st.caption(f"Local RAG · {CHAT_MODEL} · SQL or search, picked by the model")

if not VECTORS_PATH.exists():
    st.info("No data yet. Put the CSV in `data/`, then run `python ingest.py` in the terminal.")
    st.stop()

st.session_state.setdefault("messages", [])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if "sources" in m:
            with st.expander(m["label"]):
                st.code(m["query"], language="sql" if m["route"] == "sql" else None)
                st.dataframe(m["sources"], hide_index=True)

if question := st.chat_input("e.g. Top 10 injury events by amputations"):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            with st.spinner("Choosing a route…"):
                route, sources, query, stream = agent.run(question)
            answer = st.write_stream(stream)
            label = "🗄️ SQL query and results" if route == "sql" else "🔎 Matched incidents"
            with st.expander(label):
                st.code(query, language="sql" if route == "sql" else None)
                st.dataframe(sources, hide_index=True)
            st.session_state.messages.append({"role": "assistant", "content": answer, "route": route,
                                              "query": query, "sources": sources, "label": label})
        except Exception as e:
            st.error(f"{e}\n\nIs Ollama running, and is `{CHAT_MODEL}` pulled?")
