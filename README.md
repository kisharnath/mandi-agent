# Mandi price agent

LangGraph agent + MCP server + Groq LLM that answers questions about mandi (market) prices
stored in the v2 MongoDB database.

```
question -> agent (Groq) <-> tools (LangGraph ToolNode) -> MCP server -> MongoDB (read-only)
```

| File | What |
|---|---|
| `agent/mandi_mcp_server.py` | Read-only MCP server, 8 tools (stdio) |
| `agent/mandi_agent.py` | LangGraph agent; also a CLI / chat |
| `agent/demo.py` | Walkthrough: tools, direct call, graph, sample questions |
| `tests/test_mandi_agent.py` | Tests (need the `mongod` binary; uses a throw-away instance) |

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then fill it in; .env is git-ignored
```
Secrets (`GROQ_API_KEY`, `MONGO_URI`) are read from the environment / `.env` only, never from code.

## Run
```
python agent/demo.py
python agent/mandi_agent.py "What is the onion price in Kolar?"
python agent/mandi_agent.py            # interactive
python -m pytest tests -q
```

The server only reads listings that have both `product_id` and `mandi_id` (human-approved),
always returns each price's date and unit, and never exposes review/audit collections.

## Data
The agent reads from a MongoDB database of mandi (market) price listings. Point `MONGO_URI`,
`MANDI_DB_NAME` and `V2_COLLECTION_PREFIX` (see `.env.example`) at your own database. The tests
do not need your data: they start a throw-away `mongod` instance and seed it themselves.

## Example
```
$ python agent/mandi_agent.py "What is the onion price in Kolar?"
```
The answer cites the price, unit and date returned by the MCP tools.
