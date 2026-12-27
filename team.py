import os
import re
import sqlite3
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from agent import app as tool_agent

llm = ChatGroq(model=os.getenv("MODEL"), temperature=0)

class State(MessagesState):
    next: str
    question: str

def history(msgs):
    return "\n".join(f"{m.name or m.type}: {m.content}" for m in msgs[-10:])

def turn(state):  # latest request + replies to it
    msgs = state["messages"]
    start = max(i for i, m in enumerate(msgs) if m.type == "human")
    return msgs[start:]

def supervisor(state):  # simple rules, no AI request used
    done = [m.name for m in turn(state)]
    q = turn(state)[0].content.lower()
    if "writer" in done:
        nxt = END
    elif "helper" not in done and re.search(r"\d|\btoday\b|\bdate\b", q):
        nxt = "helper"
    else:
        nxt = "writer"
    print("Supervisor ->", nxt)
    return {"next": nxt}

def helper(state):
    r = tool_agent.invoke({"messages": [
        ("system", "You only get the date and do maths. Reply with results only. Never write emails."),
        ("user", f"Past chat:\n{history(state['messages'])}\n\nCurrent request: {turn(state)[0].content}"),
    ]})
    return {"messages": [AIMessage(content=r["messages"][-1].content, name="helper")]}

def check(state):
    q = turn(state)[0].content.lower()
    if not re.search(r"write|draft|email|letter", q):
        return {"question": ""}
    ans = llm.invoke(
        "If an important detail is missing for this writing task, reply with ONE question. "
        "Otherwise reply exactly OK.\n" + history(state["messages"])
    ).content.strip()
    return {"question": ans if ans.endswith("?") else ""}

def human(state):
    answer = interrupt(state["question"])  # pauses here
    return {"messages": [AIMessage(content=f"Q: {state['question']} A: {answer}", name="human_reply")]}

def writer(state):
    r = llm.invoke(
        "You are the assistant in the Multi-Agent Workflow System, built by Shivanand "
        f"using LangGraph. Your language model is {os.getenv('MODEL')}, served by Groq.\n"
        "Answer the latest user request using this chat. Don't invent details.\n"
        + history(state["messages"])
    )
    return {"messages": [AIMessage(content=r.content, name="writer")]}

g = StateGraph(State)
for node in (supervisor, helper, check, human, writer):
    g.add_node(node.__name__, node)
g.add_edge(START, "supervisor")
g.add_conditional_edges("supervisor", lambda s: s["next"],
                        {"helper": "helper", "writer": "check", END: END})
g.add_edge("helper", "supervisor")
g.add_conditional_edges("check", lambda s: "human" if s["question"] else "writer",
                        ["human", "writer"])
g.add_edge("human", "writer")
g.add_edge("writer", "supervisor")

conn = sqlite3.connect("memory.db", check_same_thread=False)
team = g.compile(checkpointer=SqliteSaver(conn))

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "shiva"}}
    while True:
        q = input("\nAsk (or exit): ")
        if q.lower() == "exit":
            break
        result = team.invoke({"messages": [("user", q)]}, config)
        while "__interrupt__" in result:
            ans = input(f"\n🤚 {result['__interrupt__'][0].value}\nYou: ")
            result = team.invoke(Command(resume=ans), config)
        for m in turn(result)[1:]:
            m.pretty_print()