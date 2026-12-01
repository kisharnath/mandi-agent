"""
Demo of the mandi agent (the walkthrough that used to be a notebook).

    python agent/demo.py                 # runs the sample questions
    python agent/demo.py "your question" # asks one question

Needs GROQ_API_KEY, MONGO_URI, MANDI_DB_NAME (and V2_COLLECTION_PREFIX if used) in the
environment or a git-ignored .env. If GROQ_API_KEY is missing you are asked for it
(hidden input; it is only kept in memory for this run).
"""

from __future__ import annotations

import asyncio
import getpass
import os
import sys

import groq

import mandi_agent as ma

SAMPLE_QUESTIONS = [
    "What is the latest onion price in Karnataka?",
    "Which mandi there has paid the best price this week, and how did it move over the last 14 days?",
    "Where should I sell tomatoes in Maharashtra?",
    "Which mandis are within 40 km of latitude 13.14, longitude 78.13?",
]


async def main(argv: list[str]) -> None:
    if not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = getpass.getpass("GROQ_API_KEY: ")
    print(f"Database: {os.getenv('MANDI_DB_NAME') or 'NOT SET'}   Model: {os.getenv('GROQ_MODEL') or ma.DEFAULT_MODEL}\n")

    print("== MCP tools ==")
    tools = await ma.load_tools()
    for t in tools:
        print(f"  {t.name:22} {t.description.splitlines()[0]}")

    print("\n== Direct tool call (no LLM) ==")
    by_name = {t.name: t for t in tools}
    print(await by_name["list_states"].ainvoke({}))

    agent = ma.build_graph(ma.make_llm(), tools)
    print("\n== Graph ==")
    print(agent.get_graph().draw_mermaid())

    # The first two sample questions share one thread, so the follow-up ("there") uses memory.
    questions = [" ".join(argv)] if argv else SAMPLE_QUESTIONS
    for i, q in enumerate(questions):
        print(f"\n== Q: {q}")
        thread = "demo-1" if i < 2 else f"demo-{i}"
        print(await ma.ask(agent, q, thread, verbose=True))


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1:]))
    except ma.MissingGroqKey as e:
        sys.exit(str(e))
    except groq.AuthenticationError:
        sys.exit("Groq rejected GROQ_API_KEY (invalid or revoked). Check the key.")
