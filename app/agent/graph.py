"""LangGraph agent: ReAct-style tool use. Tools are loaded from MCP in main.py lifespan."""
from typing import Optional

from langchain_core.messages import HumanMessage, AIMessage

from app.core.config import Settings, get_settings


def get_agent_llm(settings: Settings):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.agent_llm_model,
        api_key=settings.openai_api_key or None,
        temperature=0,
    )


async def run_agent_async(
    query: str,
    graph,
    settings: Optional[Settings] = None,
    max_iterations: Optional[int] = None,
) -> str:
    """Run the agent (graph built with MCP tools) on a single user query. Uses ainvoke for MCP tool calls."""
    settings = settings or get_settings()
    if graph is None:
        return "No response generated."
    max_steps = max_iterations or settings.agent_max_iterations
    config = {"recursion_limit": max_steps}
    events = await graph.ainvoke({"messages": [HumanMessage(content=query)]}, config=config)
    messages = events.get("messages", [])
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content:
            return m.content
    return "No response generated."
