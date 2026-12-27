import os
import uuid
import groq
import streamlit as st
from langgraph.types import Command

try:  # cloud secrets
    for k, v in st.secrets.items():
        os.environ[k] = str(v)
except FileNotFoundError:
    pass  # local run uses .env
from team import team

st.title("🤖 Multi-Agent Workflow System")
st.caption("Demo app: don't enter personal information.")
if "chat_id" not in st.session_state:
    st.session_state.chat_id = str(uuid.uuid4())
config = {"configurable": {"thread_id": st.session_state.chat_id}}

state = team.get_state(config)
for m in state.values.get("messages", []):
    if m.type == "human":
        st.chat_message("user").write(m.content)
    elif m.name == "writer":
        st.chat_message("assistant").write(m.content)
    elif m.name in ("helper", "human_reply"):
        st.caption(f"{m.name}: {m.content}")

pending = state.interrupts
if pending:
    st.warning(f"🤚 {pending[0].value}")

text = st.chat_input("Your answer" if pending else "Ask something")
if text:
    try:
        with st.spinner("Agents working..."):
            data = Command(resume=text) if pending else {"messages": [("user", text)]}
            team.invoke(data, config)
        st.rerun()
    except groq.RateLimitError:
        st.error("Free AI limit reached. Please try again later.")