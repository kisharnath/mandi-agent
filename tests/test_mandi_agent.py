"""
Tests for agent/mandi_mcp_server.py and agent/mandi_agent.py.

Needs the `mongod` binary (a throw-away instance is started on a free port and
seeded; the real database is never touched). Skipped if mongod is missing.
No Groq key / network is needed: the LLM is replaced by a scripted stand-in, so
what is tested is the MCP server, the real MCP stdio protocol and the LangGraph loop.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pymongo import GEOSPHERE, MongoClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

import mandi_agent as agent_mod  # noqa: E402
import mandi_mcp_server as srv  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("mongod") is None, reason="mongod not installed")

DB = "MandiTest"
PREFIX = "v2_"
NOW = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def days_ago(n: int) -> datetime:
    return NOW - timedelta(days=n)


# ─────────────────────────────────────────────
# throw-away mongod + seed data
# ─────────────────────────────────────────────

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def mongo_uri(tmp_path_factory):
    port = _free_port()
    dbpath = tmp_path_factory.mktemp("mongo")
    proc = subprocess.Popen(
        ["mongod", "--dbpath", str(dbpath), "--port", str(port), "--bind_ip", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    uri = f"mongodb://127.0.0.1:{port}"
    client = MongoClient(uri, serverSelectionTimeoutMS=500)
    for _ in range(60):
        try:
            client.admin.command("ping")
            break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.skip("mongod did not start")
    seed(client[DB])
    client.close()
    yield uri
    proc.terminate()
    proc.wait(timeout=20)


def seed(db) -> None:
    p = PREFIX
    db[f"{p}states"].insert_many([
        {"_id": "karnataka", "name": "Karnataka", "spellings": ["karnataka", "karnatak"]},
        {"_id": "maharashtra", "name": "Maharashtra", "spellings": ["maharashtra"]},
    ])
    db[f"{p}crops"].insert_many([
        {"_id": "onion", "name": "Onion", "category": "vegetable", "active": True},
        {"_id": "tomato", "name": "Tomato", "category": "vegetable", "active": True},
        {"_id": "chilli", "name": "Chilli", "category": "spice", "active": True},
        {"_id": "wheat", "name": "Wheat", "category": "cereal", "active": False},
    ])
    db[f"{p}products"].insert_many([
        {"_id": "p_onion", "crop_id": "onion", "name": "Onion raw", "price_unit": "Rs/quintal", "active": True},
        {"_id": "p_tomato", "crop_id": "tomato", "name": "Tomato raw", "price_unit": "Rs/quintal", "active": True},
        {"_id": "p_chilli", "crop_id": "chilli", "name": "Chilli dry", "price_unit": "Rs/quintal", "active": True},
    ])
    db[f"{p}crop_words"].insert_many([
        {"key": "chillies dry", "word": "dry chillies", "crop_id": "chilli", "status": "approved"},
        {"key": "mirchi", "word": "mirchi", "crop_id": "onion", "status": "pending"},  # not approved
    ])
    mandis = [
        ("kolar", "Kolar", "karnataka", "Kolar", 78.13, 13.14),
        ("yesh", "Yeshwanthpur", "karnataka", "Bengaluru Urban", 77.55, 13.02),
        ("laso", "Lasalgaon", "maharashtra", "Nashik", 74.23, 20.14),
        ("pune", "Pune", "maharashtra", "Pune", 73.86, 18.52),
    ]
    db["available_mandi"].insert_many([
        {"_id": i, "name": n, "state": s, "district": d, "aliases": [n.lower() + " apmc"],
         "location": {"type": "Point", "coordinates": [lng, lat]}}
        for i, n, s, d, lng, lat in mandis
    ])
    db["available_mandi"].create_index([("location", GEOSPHERE)])

    def listing(i, product, mandi, state, name, variety="local"):
        return {"_id": i, "product_id": product, "mandi_id": mandi, "state_code": state,
                "market_name": name, "variety": variety, "grade": "fair"}

    db[f"{p}listings"].insert_many([
        listing("L_onion_kolar", "p_onion", "kolar", "karnataka", "kolar"),
        listing("L_onion_laso", "p_onion", "laso", "maharashtra", "lasalgaon", "red"),
        listing("L_onion_pune", "p_onion", "pune", "maharashtra", "pune"),          # stale data
        listing("L_onion_unreviewed_mandi", "p_onion", None, "karnataka", "mystery market"),  # hidden
        listing("L_unreviewed_crop_yesh", None, "yesh", "karnataka", "yeshwanthpur"),         # hidden
        listing("L_tomato_kolar", "p_tomato", "kolar", "karnataka", "kolar"),
        listing("L_chilli_laso", "p_chilli", "laso", "maharashtra", "lasalgaon"),
    ])

    def price(listing_id, date, modal, lo=None, hi=None):
        return {"market_commodity_id": listing_id, "date": date, "modal_price": modal,
                "min_price": lo if lo is not None else modal - 100,
                "max_price": hi if hi is not None else modal + 100,
                "arrival_quantity": 50.0, "run_id": "r1"}

    db[f"{p}price_records"].insert_many([
        price("L_onion_kolar", days_ago(0), 2000), price("L_onion_kolar", days_ago(1), 1900),
        price("L_onion_kolar", days_ago(2), 1800), price("L_onion_kolar", days_ago(40), 999),
        price("L_onion_laso", days_ago(1), 2500),
        price("L_onion_laso", days_ago(2).date().isoformat(), 2400),  # ISO-string date (mixed types)
        price("L_onion_pune", days_ago(25), 9999),                    # stale: must not win "best"
        price("L_onion_unreviewed_mandi", days_ago(0), 8888),
        price("L_unreviewed_crop_yesh", days_ago(0), 7777),
        price("L_tomato_kolar", days_ago(0), 1200),
        price("L_chilli_laso", days_ago(0), 15000),
    ])
    db[f"{p}ingestion_runs"].insert_many([
        {"run_id": "r1", "source": "karnataka", "success": True, "started_at": days_ago(1),
         "finished_at": days_ago(1), "records_normalised": 120, "error": "SECRET-INTERNAL"},
        {"run_id": "r2", "source": "karnataka", "success": False, "started_at": days_ago(0), "error": "boom"},
        {"run_id": "r1", "source": "_pipeline", "success": True, "started_at": days_ago(1)},
    ])
    # collections that must never be exposed
    db[f"{p}review_items"].insert_one({"type": "price_invalid", "secret": "review-only"})
    db[f"{p}crop_names"].insert_one({"raw_name": "secret-link"})


@pytest.fixture(autouse=True)
def env(mongo_uri, monkeypatch):
    monkeypatch.setenv("MONGO_URI", mongo_uri)
    monkeypatch.setenv("MANDI_DB_NAME", DB)
    monkeypatch.setenv("V2_COLLECTION_PREFIX", PREFIX)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key")


# ─────────────────────────────────────────────
# tool logic (in-process, real MongoDB)
# ─────────────────────────────────────────────

def test_list_states():
    out = srv.list_states()
    assert {s["code"] for s in out["states"]} == {"karnataka", "maharashtra"}


def test_find_crops_by_name_and_farmer_word():
    assert [c["name"] for c in srv.find_crops("onio")["crops"]] == ["Onion"]
    assert [c["name"] for c in srv.find_crops("dry chillies")["crops"]] == ["Chilli"]
    # pending farmer words and inactive crops are not offered
    assert srv.find_crops("mirchi")["crops"] == []
    assert srv.find_crops("wheat")["crops"] == []


def test_find_mandis_by_name_alias_district_and_state():
    assert [m["name"] for m in srv.find_mandis("kolar")["mandis"]] == ["Kolar"]
    assert [m["name"] for m in srv.find_mandis("lasalgaon apmc")["mandis"]] == ["Lasalgaon"]
    assert [m["name"] for m in srv.find_mandis("nashik")["mandis"]] == ["Lasalgaon"]
    assert srv.find_mandis("kolar", state="maharashtra")["mandis"] == []


def test_nearest_mandis_sorted_by_distance():
    out = srv.nearest_mandis(13.0, 77.6, max_distance_km=100)["mandis"]
    assert [m["name"] for m in out] == ["Yeshwanthpur", "Kolar"]
    assert out[0]["distance_km"] < out[1]["distance_km"] < 100
    assert "error" in srv.nearest_mandis(95, 0)


def test_latest_prices_hides_unreviewed_and_carries_date_and_unit():
    rows = srv.get_latest_prices("onion", limit=50)["prices"]
    mandis = {r["mandi"] for r in rows}
    assert mandis == {"Kolar", "Lasalgaon", "Pune"}      # 'mystery market' / unreviewed crop hidden
    assert not any(r["modal_price"] in (8888, 7777) for r in rows)
    for r in rows:
        assert r["date"] and r["price_unit"] == "Rs/quintal" and r["crop"] == "Onion"
    kolar = next(r for r in rows if r["mandi"] == "Kolar")
    assert kolar["modal_price"] == 2000 and kolar["date"] == days_ago(0).date().isoformat()  # newest row, not the 40-day-old one
    assert rows[0]["date"] >= rows[-1]["date"]                                  # newest first


def test_latest_prices_filters():
    ka = srv.get_latest_prices("onion", state="Karnataka")["prices"]
    assert [r["mandi"] for r in ka] == ["Kolar"]
    assert [r["mandi"] for r in srv.get_latest_prices("onion", mandi="lasalgaon")["prices"]] == ["Lasalgaon"]
    assert [r["crop"] for r in srv.get_latest_prices("dry chillies")["prices"]] == ["Chilli"]


def test_latest_prices_errors_are_actionable():
    assert "list_states" in srv.get_latest_prices("onion", state="atlantis")["error"]
    assert "find_crops" in srv.get_latest_prices("unobtainium")["error"]
    assert "find_mandis" in srv.get_latest_prices("onion", mandi="nowhere")["error"]
    assert "empty" in srv.get_latest_prices("  ")["error"]
    assert "too long" in srv.get_latest_prices("x" * 500)["error"]


def test_user_text_is_never_a_regex():
    assert "error" in srv.get_latest_prices(".*")           # would match everything as a regex
    assert srv.find_crops(".*")["crops"] == []
    assert srv.find_mandis("(")["mandis"] == []             # invalid regex must not crash


def test_price_history_window_and_mixed_date_types():
    out = srv.get_price_history("onion", "kolar", days=30)
    dates = [r["date"] for r in out["history"]]
    assert dates == sorted(dates) and len(dates) == 3        # 40-day-old row excluded
    assert out["summary"]["lowest_modal"] == 1800 and out["summary"]["highest_modal"] == 2000
    assert out["summary"]["first_modal"] == 1800 and out["summary"]["last_modal"] == 2000
    # ISO-string dated row at Lasalgaon is found too
    laso = srv.get_price_history("onion", "lasalgaon", days=30)
    assert len(laso["history"]) == 2
    assert len(srv.get_price_history("onion", "kolar", days=365)["history"]) == 4


def test_best_mandis_ranks_by_price_and_ignores_stale():
    out = srv.best_mandis_to_sell("onion", within_days=3)
    assert [r["mandi"] for r in out["mandis"]] == ["Lasalgaon", "Kolar"]   # Pune 9999 is 25 days old
    assert out["newest_data_date"] == days_ago(0).date().isoformat()
    wide = srv.best_mandis_to_sell("onion", within_days=30)
    assert wide["mandis"][0]["mandi"] == "Pune"                           # window widened: now it counts


def test_data_freshness_hides_errors_and_pipeline_row():
    out = srv.data_freshness()
    assert [s["source"] for s in out["sources"]] == ["karnataka"]
    assert "SECRET-INTERNAL" not in json.dumps(out)


def test_limit_is_clamped():
    assert len(srv.get_latest_prices("onion", limit=1)["prices"]) == 1
    assert len(srv.get_latest_prices("onion", limit=-5)["prices"]) == 1
    assert len(srv.get_latest_prices("onion", limit=10**9)["prices"]) == 3


def test_server_is_read_only_and_exposes_no_review_data():
    client = MongoClient(srv._config()["uri"])
    snapshot = lambda: {n: client[DB][n].count_documents({}) for n in client[DB].list_collection_names()}
    before = snapshot()
    srv.list_states(); srv.find_crops("o"); srv.find_mandis("a"); srv.nearest_mandis(13, 77)
    srv.get_latest_prices("onion"); srv.get_price_history("onion", "kolar"); srv.best_mandis_to_sell("onion")
    srv.data_freshness()
    assert snapshot() == before
    blob = json.dumps([srv.find_crops("o"), srv.find_mandis("a"), srv.get_latest_prices("onion"), srv.data_freshness()], default=str)
    assert "secret-link" not in blob and "review-only" not in blob


def test_unconfigured_and_unreachable_database(monkeypatch):
    monkeypatch.delenv("MANDI_DB_NAME")
    assert "MANDI_DB_NAME" in srv.list_states()["error"]
    monkeypatch.setenv("MANDI_DB_NAME", DB)
    monkeypatch.setenv("MONGO_URI", f"mongodb://127.0.0.1:{_free_port()}/?serverSelectionTimeoutMS=300")
    out = srv.list_states()
    assert "unavailable" in out["error"] and "127.0.0.1" not in out["error"]   # no host leak


# ─────────────────────────────────────────────
# real MCP protocol over stdio
# ─────────────────────────────────────────────

def test_mcp_server_over_stdio():
    async def run():
        tools = await agent_mod.load_tools()
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {
            "list_states", "find_crops", "find_mandis", "nearest_mandis", "get_latest_prices",
            "get_price_history", "best_mandis_to_sell", "data_freshness",
        }
        raw = await by_name["get_latest_prices"].ainvoke({"crop": "onion", "state": "karnataka"})
        return raw

    raw = asyncio.run(run())
    text = json.dumps(raw, default=str)
    assert "Kolar" in text and "2000" in text and "Rs/quintal" in text


def test_server_subprocess_does_not_get_groq_key():
    cfg = agent_mod._server_config()["mandi"]
    assert "GROQ_API_KEY" not in cfg["env"]
    assert cfg["env"]["MANDI_DB_NAME"] == DB


# ─────────────────────────────────────────────
# LangGraph agent (scripted LLM, real graph + real MCP tools)
# ─────────────────────────────────────────────

class ScriptedLLM(BaseChatModel):
    """Calls one tool for the first user turn, then answers from the tool output."""

    tool_name: str = "get_latest_prices"
    tool_args: dict = {"crop": "onion", "state": "karnataka"}
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.seen.append(("bound", sorted(t.name for t in tools)))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(("call", list(messages)))
        if isinstance(messages[-1], ToolMessage):
            msg = AIMessage(content=f"ANSWER based on: {messages[-1].content}")
        else:
            msg = AIMessage(content="", tool_calls=[{"name": self.tool_name, "args": self.tool_args, "id": "call_1"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_agent_graph_calls_mcp_tool_and_answers():
    async def run():
        llm = ScriptedLLM(seen=[])
        agent = await agent_mod.build_agent(llm)
        answer = await agent_mod.ask(agent, "Onion price in Karnataka?", thread_id="t1")
        return llm, answer

    llm, answer = asyncio.run(run())
    assert answer.startswith("ANSWER based on:") and "Kolar" in answer and "2000" in answer
    bound = next(x for k, x in llm.seen if k == "bound")
    assert "get_latest_prices" in bound and len(bound) == 8
    first_call = next(x for k, x in llm.seen if k == "call")
    assert first_call[0].content == agent_mod.SYSTEM_PROMPT       # system prompt is applied


def test_agent_remembers_conversation_per_thread():
    async def run():
        llm = ScriptedLLM(seen=[])
        agent = await agent_mod.build_agent(llm)
        await agent_mod.ask(agent, "first question", thread_id="A")
        n_before = len(llm.seen)
        await agent_mod.ask(agent, "second question", thread_id="A")
        second_a = [x for k, x in llm.seen[n_before:] if k == "call"][0]
        await agent_mod.ask(agent, "other thread", thread_id="B")
        first_b = [x for k, x in llm.seen if k == "call"][-2]
        return second_a, first_b

    second_a, first_b = asyncio.run(run())
    texts_a = " ".join(str(m.content) for m in second_a)
    assert "first question" in texts_a and "second question" in texts_a
    assert "first question" not in " ".join(str(m.content) for m in first_b)


def test_agent_survives_tool_errors():
    async def run():
        llm = ScriptedLLM(seen=[], tool_args={"crop": "unobtainium"})
        agent = await agent_mod.build_agent(llm)
        return await agent_mod.ask(agent, "price of unobtainium?")

    assert "No crop matches" in asyncio.run(run())


# ─────────────────────────────────────────────
# Groq wiring
# ─────────────────────────────────────────────

def test_missing_groq_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(agent_mod.MissingGroqKey, match="GROQ_API_KEY"):
        agent_mod.make_llm()


def test_groq_llm_is_built_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "some-model")
    llm = agent_mod.make_llm()
    assert llm.model_name == "some-model"
    assert agent_mod.make_llm("explicit").model_name == "explicit"


def test_no_hardcoded_secrets_in_agent_files():
    import re
    root = Path(__file__).resolve().parents[1] / "agent"
    for f in [*root.glob("*.py"), *root.glob("*.ipynb")]:
        assert not re.search(r"gsk_[A-Za-z0-9]{20,}", f.read_text()), f"Groq key found in {f.name}"
