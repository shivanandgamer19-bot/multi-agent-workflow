import os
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

def supervisor(state):
    done = [m.name for m in turn(state)]
    if "writer" in done:
        nxt = END
    elif "helper" not in done and "yes" in llm.invoke(
        "Does this request need today's date or multiplication? Reply yes or no.\n"
        + turn(state)[0].content
    ).content.lower():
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
    ans = llm.invoke(
        "To do the latest request well, is an important detail missing from this chat "
        "(such as a reason, dates or which subject)? If yes, ask ONE short question. "
        "If not, reply exactly OK.\n" + history(state["messages"])
    ).content.strip()
    return {"question": "" if ans.upper().startswith("OK") else ans}

def human(state):
    answer = interrupt(state["question"])  # pauses here
    return {"messages": [AIMessage(content=f"Q: {state['question']} A: {answer}", name="human_reply")]}

def writer(state):
    r = llm.invoke("Answer the latest user request using this chat. Don't invent details.\n"
                   + history(state["messages"]))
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
        while "__interrupt__" in result:  # system needs you
            ans = input(f"\n🤚 {result['__interrupt__'][0].value}\nYou: ")
            result = team.invoke(Command(resume=ans), config)
        for m in turn(result)[1:]:
            m.pretty_print()