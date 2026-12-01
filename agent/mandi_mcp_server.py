"""
Mandi MCP server (read-only)
============================
Exposes the v2 mandi price database (MongoDB) to an LLM agent over the
Model Context Protocol. It only ever *reads*: no insert/update/delete, and
none of the review collections (`*_names`, `review_items`, `audit_log`,
`migration_info`) are exposed — see docs/v2_database_design.md section 8.

Rules followed from the design doc:
  * only listings with BOTH `product_id` and `mandi_id` set are used
    (everything else is unreviewed and must not reach farmers)
  * every price row carries its trading `date` (a mandi's newest row can be old)
  * every price row carries its unit (`products.price_unit`)

Configuration (environment variables / .env, never hard-coded):
  MONGO_URI              default mongodb://localhost:27017
  MANDI_DB_NAME          required (e.g. Price or PriceV2)
  V2_COLLECTION_PREFIX   e.g. "v2_" if v2 lives next to v1 in one database
  ALL_MANDI_COLLECTION   default available_mandi

Run standalone (stdio transport, which is what the agent uses):
  python agent/mandi_mcp_server.py
"""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from functools import lru_cache, wraps
from typing import Any

from dotenv import load_dotenv
from fastmcp import FastMCP
from pymongo import MongoClient
from pymongo.errors import PyMongoError

load_dotenv()

MAX_LIMIT = 50
MAX_QUERY_LEN = 80

mcp = FastMCP(
    "mandi-prices",
    instructions=(
        "Read-only access to Indian mandi (agricultural market) prices. Prices are in Rs per "
        "the unit shown on each row (normally quintal) and every row has a trading date. "
        "Call find_crops / find_mandis / list_states first if you are unsure of a name."
    ),
)


# ─────────────────────────────────────────────
# DB access
# ─────────────────────────────────────────────

class UserFacingError(Exception):
    """A problem the model can act on (bad name, unknown state, no data)."""


def _config() -> dict[str, str]:
    db_name = (os.getenv("MANDI_DB_NAME") or "").strip()
    if not db_name:
        raise UserFacingError("Server is not configured: MANDI_DB_NAME is not set.")
    return {
        "uri": os.getenv("MONGO_URI", "mongodb://localhost:27017"),
        "db": db_name,
        "prefix": (os.getenv("V2_COLLECTION_PREFIX") or "").strip(),
        "mandi": (os.getenv("ALL_MANDI_COLLECTION") or "available_mandi").strip(),
    }


@lru_cache(maxsize=4)
def _client(uri: str) -> MongoClient:
    return MongoClient(uri, serverSelectionTimeoutMS=5000, appname="mandi-mcp")


def _db():
    cfg = _config()
    return _client(cfg["uri"])[cfg["db"]]


def _coll(name: str):
    """v2 collection by short name ('listings'), honouring V2_COLLECTION_PREFIX."""
    cfg = _config()
    return _db()[f"{cfg['prefix']}{name}"]


def _mandi_coll():
    return _db()[_config()["mandi"]]


# ─────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────

def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    return re.sub(r"\s+", " ", text)


def _clean_query(value: str, what: str) -> str:
    q = _norm(value)
    if not q:
        raise UserFacingError(f"{what} must not be empty.")
    if len(q) > MAX_QUERY_LEN:
        raise UserFacingError(f"{what} is too long (max {MAX_QUERY_LEN} characters).")
    return q


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(n)))


def _contains(q: str) -> dict:
    # re.escape: the model's text is data, never a regex.
    return {"$regex": re.escape(q), "$options": "i"}


def _exact(q: str) -> dict:
    return {"$regex": f"^{re.escape(q)}$", "$options": "i"}


def _iso(d: Any) -> str | None:
    """date column may be a BSON date or an ISO string (open point in the design doc)."""
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date().isoformat()
    return str(d)[:10]


def _price_row(rec: dict, listing: dict, mandi: dict | None, unit: str | None, crop: str | None) -> dict:
    return {
        "crop": crop,
        "variety": listing.get("variety"),
        "grade": listing.get("grade"),
        "mandi": (mandi or {}).get("name") or listing.get("market_name"),
        "district": (mandi or {}).get("district"),
        "state": (mandi or {}).get("state") or listing.get("state_code"),
        "date": _iso(rec.get("date")),
        "min_price": rec.get("min_price"),
        "max_price": rec.get("max_price"),
        "modal_price": rec.get("modal_price"),
        "arrival_quantity": rec.get("arrival_quantity"),
        "price_unit": unit,
    }


def _resolve_state(state: str) -> str:
    """Any spelling -> state code (v2_states._id)."""
    q = _clean_query(state, "state")
    doc = _coll("states").find_one(
        {"$or": [{"_id": q}, {"spellings": q}, {"name": _exact(q)}]}, {"_id": 1}
    )
    if not doc:
        raise UserFacingError(f"Unknown state {state!r}. Call list_states to see valid states.")
    return doc["_id"]


def _resolve_products(crop: str) -> tuple[dict, dict]:
    """Crop words -> ({product_id: crop name}, {product_id: price_unit}).

    Matches crop names, then approved farmer words (crop_words). Only active
    products are used.
    """
    q = _clean_query(crop, "crop")
    crops = list(_coll("crops").find({"name": _exact(q), "active": {"$ne": False}}, {"name": 1}).limit(5))
    if not crops:
        crops = list(_coll("crops").find({"name": _contains(q), "active": {"$ne": False}}, {"name": 1}).limit(5))
    if not crops:
        words = _coll("crop_words").find(
            {"status": "approved", "word": _contains(q), "crop_id": {"$ne": None}}, {"crop_id": 1}
        ).limit(10)
        ids = list({w["crop_id"] for w in words})
        if ids:
            crops = list(_coll("crops").find({"_id": {"$in": ids}, "active": {"$ne": False}}, {"name": 1}))
    if not crops:
        raise UserFacingError(f"No crop matches {crop!r}. Call find_crops with a shorter or different word.")

    name_by_crop = {c["_id"]: c["name"] for c in crops}
    names: dict = {}
    units: dict = {}
    for p in _coll("products").find({"crop_id": {"$in": list(name_by_crop)}, "active": {"$ne": False}}):
        names[p["_id"]] = name_by_crop[p["crop_id"]]
        units[p["_id"]] = p.get("price_unit")
    if not names:
        raise UserFacingError(f"Crop {crop!r} has no active products.")
    return names, units


def _resolve_mandi_ids(mandi: str, state: str | None = None) -> list:
    q = _clean_query(mandi, "mandi")
    filt: dict = {"$or": [{"name": _contains(q)}, {"aliases": _contains(q)}]}
    if state:
        filt["state"] = _exact(_clean_query(state, "state"))
    ids = [m["_id"] for m in _mandi_coll().find(filt, {"_id": 1}).limit(20)]
    if not ids:
        raise UserFacingError(f"No mandi matches {mandi!r}. Call find_mandis to search.")
    return ids


def _approved_listings(product_ids: list, state_code: str | None, mandi_ids: list | None) -> dict:
    """{listing_id: listing} for approved listings only (product_id AND mandi_id set)."""
    filt: dict = {"product_id": {"$in": product_ids}, "mandi_id": {"$ne": None}}
    if state_code:
        filt["state_code"] = state_code
    if mandi_ids is not None:
        filt["mandi_id"] = {"$in": mandi_ids}
    fields = {"product_id": 1, "mandi_id": 1, "variety": 1, "grade": 1, "market_name": 1, "state_code": 1}
    return {l["_id"]: l for l in _coll("listings").find(filt, fields)}


def _mandis_by_id(ids: list) -> dict:
    return {m["_id"]: m for m in _mandi_coll().find({"_id": {"$in": ids}}, {"name": 1, "state": 1, "district": 1})}


def _latest_per_listing(listing_ids: list, since: datetime | None) -> list[dict]:
    match: dict = {"market_commodity_id": {"$in": listing_ids}}
    if since is not None:
        # $or covers both a BSON date and an ISO string column (mixed types never compare).
        match["$or"] = [{"date": {"$gte": since}}, {"date": {"$gte": since.date().isoformat()}}]
    pipeline = [
        {"$match": match},
        {"$sort": {"date": -1}},
        {"$group": {"_id": "$market_commodity_id", "rec": {"$first": "$$ROOT"}}},
    ]
    return [g["rec"] for g in _coll("price_records").aggregate(pipeline, allowDiskUse=True)]


def _rows_for(recs: list[dict], listings: dict, names: dict, units: dict) -> list[dict]:
    mandis = _mandis_by_id(list({listings[r["market_commodity_id"]]["mandi_id"] for r in recs}))
    out = []
    for r in recs:
        l = listings[r["market_commodity_id"]]
        out.append(_price_row(r, l, mandis.get(l["mandi_id"]), units.get(l["product_id"]), names.get(l["product_id"])))
    return out


def _guard(fn):
    """Turn DB / config failures into a clean message the agent can relay."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except UserFacingError as e:
            return {"error": str(e)}
        except PyMongoError:
            return {"error": "The price database is unavailable right now. Try again later."}
    return wrapper


# ─────────────────────────────────────────────
# Tool implementations (plain functions: easy to test)
# ─────────────────────────────────────────────

def list_states_impl() -> dict:
    states = list(_coll("states").find({}, {"name": 1}).sort("_id", 1))
    return {"states": [{"code": s["_id"], "name": s.get("name") or s["_id"]} for s in states]}


def find_crops_impl(query: str, limit: int = 10) -> dict:
    q = _clean_query(query, "query")
    limit = _clamp(limit, 1, MAX_LIMIT)
    found = {c["_id"]: c for c in _coll("crops").find({"name": _contains(q), "active": {"$ne": False}}).limit(limit)}
    for w in _coll("crop_words").find(
        {"status": "approved", "word": _contains(q), "crop_id": {"$ne": None}}, {"crop_id": 1}
    ).limit(limit):
        if w["crop_id"] not in found:
            c = _coll("crops").find_one({"_id": w["crop_id"], "active": {"$ne": False}})
            if c:
                found[c["_id"]] = c
    crops = list(found.values())[:limit]
    return {"crops": [{"name": c["name"], "category": c.get("category")} for c in crops]}


def find_mandis_impl(query: str, state: str | None = None, limit: int = 10) -> dict:
    q = _clean_query(query, "query")
    limit = _clamp(limit, 1, MAX_LIMIT)
    filt: dict = {"$or": [{"name": _contains(q)}, {"aliases": _contains(q)}, {"district": _contains(q)}]}
    if state:
        filt["state"] = _exact(_clean_query(state, "state"))
    docs = _mandi_coll().find(filt, {"name": 1, "state": 1, "district": 1, "postcode": 1}).limit(limit)
    return {"mandis": [
        {"name": d.get("name"), "district": d.get("district"), "state": d.get("state"), "postcode": d.get("postcode")}
        for d in docs
    ]}


def nearest_mandis_impl(latitude: float, longitude: float, max_distance_km: float = 50, limit: int = 5) -> dict:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise UserFacingError("latitude must be -90..90 and longitude -180..180.")
    limit = _clamp(limit, 1, MAX_LIMIT)
    max_km = max(1.0, min(float(max_distance_km), 500.0))
    pipeline = [
        {"$geoNear": {
            "near": {"type": "Point", "coordinates": [longitude, latitude]},
            "distanceField": "distance_m",
            "maxDistance": max_km * 1000,
            "spherical": True,
        }},
        {"$limit": limit},
        {"$project": {"name": 1, "state": 1, "district": 1, "distance_m": 1}},
    ]
    docs = list(_mandi_coll().aggregate(pipeline))
    return {"mandis": [
        {"name": d.get("name"), "district": d.get("district"), "state": d.get("state"),
         "distance_km": round(d["distance_m"] / 1000, 1)}
        for d in docs
    ]}


def get_latest_prices_impl(crop: str, state: str | None = None, mandi: str | None = None, limit: int = 10) -> dict:
    limit = _clamp(limit, 1, MAX_LIMIT)
    names, units = _resolve_products(crop)
    state_code = _resolve_state(state) if state else None
    mandi_ids = _resolve_mandi_ids(mandi, state) if mandi else None
    listings = _approved_listings(list(names), state_code, mandi_ids)
    if not listings:
        return {"prices": [], "note": "No approved listings for that crop/location."}
    recs = _latest_per_listing(list(listings), since=None)
    rows = _rows_for(recs, listings, names, units)
    rows.sort(key=lambda r: (r["date"] or "", r["modal_price"] or 0), reverse=True)
    return {"prices": rows[:limit], "total_matches": len(rows)}


def get_price_history_impl(crop: str, mandi: str, state: str | None = None, days: int = 30) -> dict:
    days = _clamp(days, 1, 365)
    names, units = _resolve_products(crop)
    state_code = _resolve_state(state) if state else None
    mandi_ids = _resolve_mandi_ids(mandi, state)
    listings = _approved_listings(list(names), state_code, mandi_ids)
    if not listings:
        return {"history": [], "note": "No approved listings for that crop at that mandi."}
    since = datetime.now(timezone.utc) - timedelta(days=days)
    cursor = _coll("price_records").find({
        "market_commodity_id": {"$in": list(listings)},
        "$or": [{"date": {"$gte": since}}, {"date": {"$gte": since.date().isoformat()}}],
    }).sort("date", 1)
    recs = list(cursor)
    rows = _rows_for(recs, listings, names, units)
    modal = [r["modal_price"] for r in rows if r["modal_price"] is not None]
    summary = None
    if modal:
        summary = {
            "records": len(modal),
            "lowest_modal": min(modal),
            "highest_modal": max(modal),
            "average_modal": round(sum(modal) / len(modal), 2),
            "first_date": rows[0]["date"],
            "last_date": rows[-1]["date"],
            "first_modal": modal[0],
            "last_modal": modal[-1],
        }
    return {"summary": summary, "history": rows[-60:], "window_days": days}


def best_mandis_to_sell_impl(crop: str, state: str | None = None, within_days: int = 3, limit: int = 5) -> dict:
    limit = _clamp(limit, 1, MAX_LIMIT)
    within_days = _clamp(within_days, 1, 30)
    names, units = _resolve_products(crop)
    state_code = _resolve_state(state) if state else None
    listings = _approved_listings(list(names), state_code, None)
    if not listings:
        return {"mandis": [], "note": "No approved listings for that crop/location."}
    recs = _latest_per_listing(list(listings), since=None)
    dated = [r for r in recs if r.get("modal_price") is not None and r.get("date") is not None]
    if not dated:
        return {"mandis": [], "note": "No modal prices recorded."}
    newest = max(_iso(r["date"]) for r in dated)
    cutoff = (datetime.fromisoformat(newest) - timedelta(days=within_days)).date().isoformat()
    recent = [r for r in dated if _iso(r["date"]) >= cutoff]
    rows = _rows_for(recent, listings, names, units)
    rows.sort(key=lambda r: r["modal_price"], reverse=True)
    return {"mandis": rows[:limit], "newest_data_date": newest, "considered_since": cutoff}


def data_freshness_impl() -> dict:
    out = []
    for src in _coll("ingestion_runs").distinct("source"):
        if src == "_pipeline":
            continue
        last = _coll("ingestion_runs").find_one({"source": src, "success": True}, sort=[("started_at", -1)])
        if last:
            out.append({"source": src, "last_successful_run": str(last.get("finished_at") or last.get("started_at")),
                        "records_normalised": last.get("records_normalised")})
        else:
            out.append({"source": src, "last_successful_run": None})
    return {"sources": sorted(out, key=lambda s: s["source"])}


# ─────────────────────────────────────────────
# MCP tools (thin, documented wrappers — the docstrings are what the LLM reads)
# ─────────────────────────────────────────────

@mcp.tool()
@_guard
def list_states() -> dict:
    """List the states for which mandi price data exists (code and name)."""
    return list_states_impl()


@mcp.tool()
@_guard
def find_crops(query: str, limit: int = 10) -> dict:
    """Search crop names (and approved farmer words such as 'dry chillies').

    Args:
        query: part of a crop name in English, e.g. "onion".
        limit: maximum results (1-50).
    """
    return find_crops_impl(query, limit)


@mcp.tool()
@_guard
def find_mandis(query: str, state: str | None = None, limit: int = 10) -> dict:
    """Search mandis (markets) by name, alias or district.

    Args:
        query: part of a mandi name or district, e.g. "kolar".
        state: optional state name to narrow the search.
        limit: maximum results (1-50).
    """
    return find_mandis_impl(query, state, limit)


@mcp.tool()
@_guard
def nearest_mandis(latitude: float, longitude: float, max_distance_km: float = 50, limit: int = 5) -> dict:
    """Find the mandis closest to a point, nearest first, with distance in km.

    Args:
        latitude: -90..90.
        longitude: -180..180.
        max_distance_km: search radius (1-500).
        limit: maximum results (1-50).
    """
    return nearest_mandis_impl(latitude, longitude, max_distance_km, limit)


@mcp.tool()
@_guard
def get_latest_prices(crop: str, state: str | None = None, mandi: str | None = None, limit: int = 10) -> dict:
    """Latest known price of a crop, one row per mandi/variety, newest date first.

    Every row has its trading date (it may be days old) and price unit.

    Args:
        crop: crop name, e.g. "onion" or "tomato".
        state: optional state name, e.g. "karnataka".
        mandi: optional mandi name (partial ok), e.g. "kolar".
        limit: maximum rows (1-50).
    """
    return get_latest_prices_impl(crop, state, mandi, limit)


@mcp.tool()
@_guard
def get_price_history(crop: str, mandi: str, state: str | None = None, days: int = 30) -> dict:
    """Price history of a crop at a mandi over the last N days, with a summary.

    Args:
        crop: crop name, e.g. "wheat".
        mandi: mandi name (partial ok).
        state: optional state name to disambiguate the mandi.
        days: window in days (1-365).
    """
    return get_price_history_impl(crop, mandi, state, days)


@mcp.tool()
@_guard
def best_mandis_to_sell(crop: str, state: str | None = None, within_days: int = 3, limit: int = 5) -> dict:
    """Rank mandis by recent modal price for a crop, highest first (where to sell).

    Only prices within `within_days` of the newest data are compared, so stale rows
    do not win.

    Args:
        crop: crop name.
        state: optional state name.
        within_days: how recent a price must be (1-30 days before the newest data).
        limit: maximum rows (1-50).
    """
    return best_mandis_to_sell_impl(crop, state, within_days, limit)


@mcp.tool()
@_guard
def data_freshness() -> dict:
    """When each data source last scraped successfully (use to caveat old prices)."""
    return data_freshness_impl()


if __name__ == "__main__":
    mcp.run(show_banner=False)  # stdio (the banner would clutter the agent's stderr)
