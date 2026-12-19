from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from nodes import run_agent_reasoning, tool_node

load_dotenv()

AGENT_REASON="agent_reason"
ACT="act"
LAST="-1"

def should_continue(state: MessagesState) -> str:
    """Determine whether to continue the flow or end it."""
    last_message = state["messages"][LAST]
    if not last_message.tool_calls:
        return END
    else:
        return ACT


flow = StateGraph(MessagesState)

flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)

flow.add_conditional_edges(AGENT_REASON, should_continue, {END: END, ACT: ACT})
flow.add_edge(ACT, AGENT_REASON)

app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow_diagram.png")

if __name__ == "__main__":
    print("hello react langchain with function calling..")
    res = app.invoke({"messages": [HumanMessage(content="What is the weather in Celina? List it and the triple it.")]})
    print(res["messages"][LAST].content)