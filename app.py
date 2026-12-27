import streamlit as st
from langgraph.types import Command
from team import team

st.title("🤖 Multi-Agent Workflow System")
chat_id = st.sidebar.text_input("Chat ID", "web")
config = {"configurable": {"thread_id": chat_id}}

state = team.get_state(config)
for m in state.values.get("messages", []):
    if m.type == "human":
        st.chat_message("user").write(m.content)
    elif m.name == "writer":
        st.chat_message("assistant").write(m.content)
    elif m.name in ("helper", "human_reply"):
        st.caption(f"{m.name}: {m.content}")

pending = state.interrupts  # is it waiting for you?
if pending:
    st.warning(f"🤚 {pending[0].value}")

text = st.chat_input("Your answer" if pending else "Ask something")
if text:
    with st.spinner("Agents working..."):
        data = Command(resume=text) if pending else {"messages": [("user", text)]}
        team.invoke(data, config)
    st.rerun()