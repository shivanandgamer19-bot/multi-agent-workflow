import os
import uuid
import streamlit as st
from langgraph.types import Command
from team import create_team

st.set_page_config(page_title="Relay · Agent workspace", page_icon="↗", layout="centered")

@st.cache_resource
def connect():
    try:
        for key in ("GROQ_API_KEY", "MODEL"):
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except FileNotFoundError:
        pass
    return create_team()

st.markdown("""<style>
.block-container {max-width: 850px; padding-top: 4.5rem}
.brand {color:#62debb;font-weight:700;letter-spacing:.16em;font-size:.78rem}
.stButton button {min-height:3.1rem; border-radius:14px}
[data-testid="stChatInput"] {border-radius:18px}
</style><div class="brand">↗ &nbsp; RELAY &nbsp; / &nbsp; AGENT WORKSPACE</div>""", unsafe_allow_html=True)
ss = st.session_state
if st.button("＋ New chat") or "thread" not in ss:
    ss.thread, ss.log, ss.pending, ss.retry = uuid.uuid4().hex, [], "", None
config = {"configurable":{"thread_id":ss.thread}}
examples = ["Calculate 15% off ₹2,400 and give the final price.",
            "What weekday is 45 days from today?",
            "Draft an email requesting leave. Ask for missing details."]
choice = None
if not ss.log:
    st.title("What are we solving?")
    st.write("Work through numbers, plan dates or draft a message. See which tools Relay uses along the way.")
    for col, label, example in zip(st.columns(3), ["Calculate a discount","Plan a deadline","Draft an email"], examples):
        if col.button(label, use_container_width=True, help=example):
            choice = example
st.caption("Demo by Shivanand · Chats are stored on the server and sent to Groq. Leave out personal details.")

def display(item):
    role, body, trace = item
    with st.chat_message(role):
        if trace:
            with st.expander("View workflow"):
                for step in trace:
                    st.text(step)
        if role == "user":
            st.text(body)
        else:
            st.markdown(body)

for item in ss.log:
    display(item)
if ss.pending:
    st.info(ss.pending)
retry = False
if ss.retry is not None:
    st.warning("The run stopped. Retry from the last saved step or start a new chat.")
    retry = st.button("Retry")
text = st.chat_input("Your answer" if ss.pending else "Ask Relay anything…",
                     max_chars=4000, disabled=ss.retry is not None) or choice
if retry or (text and text.strip() and ss.retry is None):
    if not retry:
        ss.log.append(("user", text, []))
        display(ss.log[-1])
        ss.retry = {"reply":bool(ss.pending), "text":text, "started":False}
    job = ss.retry
    with st.status("Working…", expanded=True) as status:
        try:
            team = connect()
            data = Command(resume=job["text"]) if job["reply"] else {"request":job["text"]}
            if job["started"]:
                data = None
            for event in team.stream(data, config, stream_mode="updates"):
                job["started"] = True
                for node, update in event.items():
                    if isinstance(update, dict) and update.get("trace") and node != "finish":
                        st.text(update["trace"][-1])
            state = team.get_state(config)
            if state.interrupts:
                ss.pending = str(state.interrupts[0].value)
            else:
                ss.pending = ""
                ss.log.append(("assistant", state.values["draft"], state.values["trace"]))
            ss.retry = None
            status.update(label="Done", state="complete")
        except Exception as error:
            status.update(label="Run interrupted", state="error")
            st.error("Check the Groq key, model and usage limits. Error type: " + type(error).__name__)
            if st.button("Show recovery options"):
                st.rerun()
            st.stop()
    st.rerun()
