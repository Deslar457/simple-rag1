import streamlit as st

import agent
from config import CHAT_MODEL, VECTORS_PATH

st.set_page_config(page_title="H&S Incident Q&A", page_icon="🦺")
st.title("🦺 H&S Incident Q&A")
st.caption(f"Local agentic RAG · {CHAT_MODEL} · up to {agent.MAX_STEPS} steps of SQL or search")

if not VECTORS_PATH.exists():
    st.info("No data yet. Put the CSV in `data/`, then run `python ingest.py` in the terminal.")
    st.stop()


def show_steps(steps):
    with st.expander(f"🔧 Agent steps ({len(steps)})"):
        for i, s in enumerate(steps, 1):
            st.markdown(f"**Step {i}: {s['action']}** · _{s['thought']}_")
            st.code(s["input"], language="sql" if s["action"] == "sql" else None)
            if s["df"] is not None:
                st.dataframe(s["df"], hide_index=True)
            else:
                st.caption(s["observation"][:300])


st.session_state.setdefault("messages", [])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            show_steps(m["steps"])

if question := st.chat_input("e.g. Top 5 injury events by amputations, with an example of each"):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            with st.status("Thinking…", expanded=True) as status:
                steps, stream = agent.run(
                    question, on_step=lambda s: status.write(f"🔧 **{s['action']}**: {s['input'][:100]}"))
                status.update(label=f"Done · {len(steps)} step(s)", state="complete", expanded=False)
            answer = st.write_stream(stream)
            show_steps(steps)
            st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
        except Exception as e:
            st.error(f"{e}\n\nIs Ollama running, and is `{CHAT_MODEL}` pulled?")
