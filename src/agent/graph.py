"""A small LangGraph tool-calling agent:  START -> agent -> (tools -> agent)* -> END

Uses only stable LangGraph/LangChain-core APIs (the old AgentExecutor was removed
from `langchain` in 1.0).
"""
from dataclasses import dataclass, field
from typing import Annotated, List, Optional, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from src.agent.tools import ALL_TOOLS
from src.models import get_llm

SYSTEM_PROMPT = (
    "You are an enterprise AI assistant for a knowledge base that covers a bank (ZX Bank), "
    "a car maker (Aventro Motors), an airline (CloudWay 24), a university and a phone maker (Velvera).\n"
    "Rules:\n"
    "1. ALWAYS call a retrieval tool before answering - never answer from memory.\n"
    "2. Use search_hybrid_rerank_db for exact terms, numbers, names and policy details; "
    "use search_simple_vector_db for general questions. If the first search is not enough, search again.\n"
    "3. Answer ONLY from the retrieved text, concisely. If the answer is not there, say you could not find it."
)


class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]


def build_agent(tools: Optional[Sequence] = None, llm=None):
    """Compile the agent graph. `tools` restricts which retrievers it may use."""
    tools = list(tools or ALL_TOOLS)
    llm_with_tools = (llm or get_llm()).bind_tools(tools)

    def call_model(state: AgentState):
        reply = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def _message_text(message) -> str:
    """Gemini may return a list of content blocks instead of a plain string."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type", "text") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


@dataclass
class AgentRun:
    answer: str
    contexts: List[str] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)


def run_question(agent, question: str, recursion_limit: int = 12) -> AgentRun:
    """Ask the agent one question and capture its answer + every retrieved chunk."""
    state = agent.invoke({"messages": [HumanMessage(content=question)]}, config={"recursion_limit": recursion_limit})

    contexts: List[str] = []
    tools_used: List[str] = []
    for message in state["messages"]:
        if isinstance(message, ToolMessage):
            tools_used.append(message.name or "")
            if isinstance(message.artifact, list) and message.artifact:
                contexts.extend(d.page_content for d in message.artifact)
            elif message.content:
                contexts.append(_message_text(message))

    answer = ""
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage) and not message.tool_calls:
            answer = _message_text(message).strip()
            break
    return AgentRun(answer=answer or "(no answer produced)", contexts=contexts, tools_used=tools_used)
