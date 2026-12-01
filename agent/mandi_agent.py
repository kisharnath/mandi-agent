"""
Mandi price agent — LangGraph + MCP + Groq
==========================================
A tool-calling agent that answers questions about mandi prices.

    user question
         │
         ▼
   ┌───────────┐  tool calls   ┌───────────┐
   │   agent   │──────────────►│   tools   │──► MCP server (agent/mandi_mcp_server.py)
   │ (Groq LLM)│◄──────────────│ (ToolNode)│        └─► MongoDB (read-only)
   └───────────┘  tool results └───────────┘
         │ no more tool calls
         ▼
     final answer

Secrets come from the environment (or a git-ignored .env file), never from code:
  GROQ_API_KEY   required
  GROQ_MODEL     optional, default below
  MONGO_URI, MANDI_DB_NAME, V2_COLLECTION_PREFIX, ALL_MANDI_COLLECTION
                 passed on to the MCP server. GROQ_API_KEY is NOT passed to it.

Usage:
  python agent/mandi_agent.py "What is the onion price in Kolar?"
  python agent/mandi_agent.py            # interactive chat
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

import groq
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"
SERVER_PATH = Path(__file__).with_name("mandi_mcp_server.py")

# Only these variables are handed to the MCP server subprocess.
_SERVER_ENV_KEYS = ("MONGO_URI", "MANDI_DB_NAME", "V2_COLLECTION_PREFIX", "ALL_MANDI_COLLECTION")

SYSTEM_PROMPT = """You are a helpful assistant for Indian farmers and traders asking about mandi \
(agricultural market) prices.

Rules:
- Get every price, mandi or crop fact from the tools. Never guess or invent a number.
- Always say the trading date of each price you quote and its unit (usually Rs per quintal). \
If a price is several days old, say so.
- If a tool returns an error or no data, say that plainly and suggest what to try \
(another spelling, another state). Use find_crops / find_mandis / list_states to fix names.
- To compare or recommend, call the tools and base the answer only on the rows returned.
- Keep answers short and clear: a few lines, or a small list when comparing mandis.
"""


class MissingGroqKey(RuntimeError):
    pass


def make_llm(model: str | None = None) -> BaseChatModel:
    """Groq chat model. Reads GROQ_API_KEY from the environment only."""
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise MissingGroqKey(
            "GROQ_API_KEY is not set. Put it in your environment or a git-ignored .env file "
            "(never in code or a notebook)."
        )
    from langchain_groq import ChatGroq  # imported lazily so tests need no key

    return ChatGroq(model=model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL, temperature=0, api_key=key)


def _server_config() -> dict:
    env = {k: os.environ[k] for k in _SERVER_ENV_KEYS if os.getenv(k)}
    return {
        "mandi": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(SERVER_PATH)],
            "env": env,
        }
    }


async def load_tools():
    """Start the MCP server (stdio subprocess) and return its tools as LangChain tools."""
    client = MultiServerMCPClient(_server_config())
    return await client.get_tools()


def build_graph(llm: BaseChatModel, tools: list, checkpointer=None):
    """The LangGraph: agent <-> tools loop with conversation memory."""
    llm_with_tools = llm.bind_tools(tools)

    async def call_model(state: MessagesState):
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [await llm_with_tools.ainvoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer or MemorySaver())


async def build_agent(llm: BaseChatModel | None = None):
    """Convenience: load MCP tools and compile the graph (Groq LLM unless one is given)."""
    llm = llm or make_llm()
    tools = await load_tools()
    return build_graph(llm, tools)


async def ask(agent, question: str, thread_id: str | None = None, recursion_limit: int = 12, verbose: bool = False) -> str:
    """Run one turn and return the final answer. Reuse `thread_id` to continue a conversation.

    With verbose=True the tool calls and (shortened) tool results are printed as they happen.
    """
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}, "recursion_limit": recursion_limit}
    final = ""
    async for update in agent.astream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
        for node, payload in update.items():
            for msg in payload["messages"]:
                if isinstance(msg, AIMessage):
                    if verbose:
                        for call in msg.tool_calls:
                            print(f"  [tool call] {call['name']}({call['args']})")
                    if not msg.tool_calls:
                        final = msg.content
                elif verbose:
                    print(f"  [tool result] {str(msg.content)[:200]}...")
    return final


async def _main(argv: list[str]) -> None:
    agent = await build_agent()
    if argv:
        print(await ask(agent, " ".join(argv)))
        return
    thread = str(uuid.uuid4())
    print("Mandi agent — ask about prices. Empty line to quit.")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        print(await ask(agent, q, thread), "\n")


if __name__ == "__main__":
    try:
        asyncio.run(_main(sys.argv[1:]))
    except MissingGroqKey as e:
        sys.exit(str(e))
    except groq.AuthenticationError:
        sys.exit("Groq rejected GROQ_API_KEY (invalid or revoked). Check the key.")
