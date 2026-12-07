"""Graph state for one ReAct question."""

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """State passed between the agent node and the tool node.

    ``messages`` holds the current question, the model's ReAct steps,
    tool calls, and tool results. LangGraph appends each update.
    """
