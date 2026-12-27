import os
from datetime import date
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

@tool
def today() -> str:
    """Get today's date."""
    return str(date.today())

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

tools = [today, multiply]
llm = ChatGroq(model=os.getenv("MODEL")).bind_tools(tools)

def agent(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # tool needed?
graph.add_edge("tools", "agent")                       # send result back
app = graph.compile()

if __name__ == "__main__":
    q = input("Ask: ")
    for m in app.invoke({"messages": [("user", q)]})["messages"]:
        m.pretty_print()