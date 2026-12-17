"""
AssetFeed discussion tool, /assetfeed command and briefing line — all offline.

HTTP is replaced with httpx.MockTransport, the database with small fakes; no key,
network or Mongo is needed.
"""
import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from services.financial import assetfeed as af
from services.financial import cache as fcache

KEY = "test-assetfeed-key-0123456789"


def _today():
    return datetime.now(timezone.utc).date()


def _series(values, end_offset=1):
    """Daily series whose last entry is `end_offset` days before today (1 = yesterday, 0 = today)."""
    last = _today() - timedelta(days=end_offset)
    n = len(values)
    return [{"date": (last - timedelta(days=n - 1 - i)).isoformat(), "value": v} for i, v in enumerate(values)]


def _ok(ticker, series):
    return httpx.Response(200, json={"success": True, "data": {
        "asset": {"class": "stock", "identifier": ticker, "name": ticker},
        "kind": "mentions", "days": 7, "series": series}, "meta": None})


@pytest.fixture(autouse=True)
def _clean_cache():
    fcache.clear()
    yield
    fcache.clear()


@pytest.fixture
def http(monkeypatch):
    """Route every httpx.AsyncClient to a handler; returns the list of seen requests."""
    state = {"handler": lambda request: httpx.Response(500)}

    class Seen(list):
        def install(self, fn):
            state["handler"] = fn

    seen = Seen()

    def handler(request):
        seen.append(request)
        return state["handler"](request)

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(af.httpx, "AsyncClient", factory)
    return seen


# ─── Ticker + request shape ───────────────────────────────────────────────────

def test_ticker_spelling():
    assert af.api_ticker("aapl") == "AAPL"
    assert af.api_ticker("BRK-B") == "BRK.B"
    assert af.api_ticker("brk-b") == "BRK.B"
    assert af.api_ticker("BRK.B") == "BRK.B"
    assert af.api_ticker("BTC-USD") == "BTC-USD"   # not a share class: left alone
    assert af.api_ticker("^GSPC") is None
    assert af.api_ticker("") is None


@pytest.mark.asyncio
async def test_request_uses_documented_parameters_and_header_only(http):
    http.install(lambda r: _ok("BRK.B", _series([5, 6, 7])))
    out = await af.fetch_series(1, KEY, "BRK-B", "mentions")
    assert len(out) == 3
    req = http[0]
    assert req.url.host == "api.assetfeed.com" and req.url.path == "/api/v2/get_chart_data"
    q = dict(req.url.params)
    assert q == {"class": "stock", "identifier": "BRK.B", "kind": "mentions", "days": "7"}
    assert req.headers["X-Api-Token"] == KEY
    assert KEY not in str(req.url)


@pytest.mark.asyncio
async def test_other_asset_in_answer_is_not_used(http):
    http.install(lambda r: _ok("MSFT", _series([50, 60, 70, 80])))
    with pytest.raises(af.AssetFeedError) as e:
        await af.fetch_series(1, KEY, "AAPL")
    assert e.value.kind == "no_data"
    text = await af.discussion_summary(2, KEY, "AAPL")
    assert "80" not in text and "no discussion data" in text.lower()


@pytest.mark.asyncio
async def test_identifier_match_ignores_case(http):
    http.install(lambda r: _ok("aapl", _series([1, 2, 3])))
    assert len(await af.fetch_series(1, KEY, "AAPL")) == 3


# ─── Errors never crash, and say something useful ─────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("status,body,needle", [
    (401, {"success": False, "error": {"message": "bad key"}}, "/assetfeed"),
    (403, {"success": False, "error": {"message": "no"}}, "not allowed"),
    (429, {"success": False, "error": {"code": "credits_exhausted", "resets_at": "2026-12-01T00:00:00Z"}}, "credits"),
    (429, {"success": False, "error": {"code": "rate_limited"}}, "limiting"),
])
async def test_auth_and_limit_errors_become_messages(http, status, body, needle):
    http.install(lambda r: httpx.Response(status, json=body))
    text = await af.discussion_summary(1, KEY, "AAPL")
    assert needle.lower() in text.lower()
    assert KEY not in text


@pytest.mark.asyncio
async def test_network_error_and_garbage_do_not_raise(http):
    def boom(request):
        raise httpx.ConnectError("connection refused")
    http.install(boom)
    assert "not available" in (await af.discussion_summary(1, KEY, "AAPL")).lower()
    fcache.clear()
    http.install(lambda r: httpx.Response(200, text="<html>oops</html>"))
    assert "could not read" in (await af.discussion_summary(1, KEY, "AAPL")).lower()
    fcache.clear()
    http.install(lambda r: httpx.Response(502))
    assert "not available" in (await af.discussion_summary(1, KEY, "AAPL")).lower()


@pytest.mark.asyncio
async def test_error_is_logged_without_the_key(http, caplog):
    http.install(lambda r: (_ for _ in ()).throw(httpx.ReadTimeout(f"timeout for {KEY}")))
    with caplog.at_level(logging.DEBUG, logger="finbot"):
        await af.discussion_summary(1, KEY, "AAPL")
    assert KEY not in caplog.text


# ─── Cache: one request a day, per user ───────────────────────────────────────

@pytest.mark.asyncio
async def test_answer_is_cached_per_user_and_evicted_on_demand(http):
    http.install(lambda r: _ok("AAPL", _series([10, 11, 12])))
    await af.fetch_series(1, KEY, "AAPL")
    await af.fetch_series(1, KEY, "aapl")
    assert len(http) == 1                      # second call came from the cache
    await af.fetch_series(2, KEY, "AAPL")
    assert len(http) == 2                      # another user never reads this user's cache
    af.evict_user_cache(1)
    await af.fetch_series(1, KEY, "AAPL")
    assert len(http) == 3
    await af.fetch_series(2, KEY, "AAPL")
    assert len(http) == 3                      # user 2 untouched by user 1's eviction


@pytest.mark.asyncio
async def test_no_data_is_remembered_but_transient_errors_are_not(http):
    http.install(lambda r: httpx.Response(422, json={"success": False}))
    for _ in range(2):
        assert "no discussion data" in (await af.discussion_summary(1, KEY, "ZZZZ")).lower()
    assert len(http) == 1
    fcache.clear()
    http.clear()
    http.install(lambda r: httpx.Response(429, json={"success": False}))
    for _ in range(2):
        await af.discussion_summary(1, KEY, "AAPL")
    assert len(http) == 2


# ─── Full days and the spike rule ─────────────────────────────────────────────

def test_full_days_drop_today_nulls_and_junk():
    today = _today()
    rows = _series([1, None, 3, "x", True, -4, 7], end_offset=0)  # last row is today
    got = af.full_days(rows, today)
    assert [v for _, v in got] == [1.0, 3.0]
    assert all(d < today for d, _ in got)


def _spike(values, **kw):
    return af.mention_spike(_series(values), **kw)


def test_spike_rule_boundaries():
    # last day 40 vs average 20 -> exactly 2x and >= 20: yes
    assert _spike([20, 20, 20, 20, 20, 40])["mentions"] == 40
    # 39 is below 2x the average of 20
    assert _spike([20, 20, 20, 20, 20, 39]) is None
    # 2x holds but below the 20-mention floor
    assert _spike([5, 5, 5, 5, 5, 19]) is None
    assert _spike([5, 5, 5, 5, 5, 20])["mentions"] == 20
    # average is taken over the days before the last one only
    assert _spike([100, 0, 0, 0, 0, 40]) is not None   # avg 20
    assert _spike([100, 100, 0, 0, 0, 40]) is None      # avg 40


def test_spike_needs_enough_prior_days_and_ignores_open_day():
    assert _spike([10, 10, 50]) is None                 # only 2 earlier days
    assert _spike([10, 10, 10, 50])["mentions"] == 50   # 3 earlier days are enough
    # the spike sits on today (still open): the latest FULL day is quiet
    rows = _series([20, 20, 20, 20, 20, 20, 500], end_offset=0)
    assert af.mention_spike(rows) is None
    # same data, but yesterday is the spike
    rows = _series([20, 20, 20, 20, 20, 60, 500], end_offset=0)
    got = af.mention_spike(rows)
    assert got["mentions"] == 60 and got["date"] == (_today() - timedelta(days=1)).isoformat()


def test_spike_skips_null_days_in_average():
    rows = _series([20, None, 20, None, 20, 45])
    got = af.mention_spike(rows)
    assert got is not None and got["average"] == 20


def test_briefing_line_is_one_line_with_the_date():
    spike = _spike([20, 20, 20, 20, 20, 60])
    line = af.briefing_line("AAPL", spike)
    assert "\n" not in line and spike["date"] in line and "AAPL" in line and "60" in line
    assert "<script>" not in af.briefing_line("<script>", spike)


def test_sentiment_bands():
    assert af.sentiment_word(72) == "positive" and af.sentiment_word(60) == "positive"
    assert af.sentiment_word(31) == "negative" and af.sentiment_word(40) == "negative"
    assert af.sentiment_word(50) == "neutral"


# ─── Tool summary ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_summary_has_mentions_and_sentiment(http):
    def handler(request):
        kind = request.url.params["kind"]
        values = [30, 40, 50, 60] if kind == "mentions" else [55, 62, None, 35]
        return _ok("AAPL", _series(values))
    http.install(handler)
    text = await af.discussion_summary(1, KEY, "AAPL")
    assert "60 mentions" in text and "sentiment index 35/100 (negative)" in text
    assert "(positive)" in text
    assert "Sentiment is not available" not in text
    assert {r.url.params["kind"] for r in http} == {"mentions", "index"}
    assert KEY not in text


@pytest.mark.asyncio
async def test_summary_falls_back_to_mentions_only(http):
    def handler(request):
        if request.url.params["kind"] == "index":
            return httpx.Response(422, json={"success": False, "error": {"message": "no index"}})
        return _ok("AAPL", _series([30, 40, 50, 60]))
    http.install(handler)
    text = await af.discussion_summary(1, KEY, "AAPL")
    assert "60 mentions" in text and "sentiment index" not in text
    assert "Sentiment is not available" in text


@pytest.mark.asyncio
async def test_summary_when_index_is_all_null(http):
    def handler(request):
        values = [30, 40, 50] if request.url.params["kind"] == "mentions" else [None, None, None]
        return _ok("AAPL", _series(values))
    http.install(handler)
    text = await af.discussion_summary(1, KEY, "AAPL")
    assert "50 mentions" in text and "Sentiment is not available" in text


@pytest.mark.asyncio
async def test_summary_uses_latest_full_day_not_today(http):
    http.install(lambda r: _ok("AAPL", _series([10, 20, 30, 999], end_offset=0)))
    text = await af.discussion_summary(1, KEY, "AAPL")
    assert "999" not in text and "30 mentions" in text


# ─── Tool wiring: the model only sees the tool when the user has a key ─────────

def _names(tool):
    return {d.name for d in tool.function_declarations}


def test_tool_is_declared_only_for_users_with_a_key():
    from ai.tools import FINANCIAL_TOOLS, tools_for_user
    none = {"integrations": {"assetfeed": {"has_key": False}}}
    assert tools_for_user(None) is FINANCIAL_TOOLS
    assert tools_for_user({}) is FINANCIAL_TOOLS
    assert tools_for_user(none) is FINANCIAL_TOOLS
    assert tools_for_user({"integrations": {"byok": {"has_key": True}}}) is FINANCIAL_TOOLS
    assert "get_stock_discussion" not in _names(FINANCIAL_TOOLS)
    with_key = tools_for_user({"integrations": {"assetfeed": {"has_key": True}}})
    assert _names(with_key) == _names(FINANCIAL_TOOLS) | {"get_stock_discussion"}


def test_discussion_words_only_matter_with_a_key():
    from ai.agent import _needs_tools
    msg = "what do people say about Tesla"
    assert _needs_tools(msg) is False
    assert _needs_tools(msg, discussion=True) is True
    # everything else is decided exactly as before
    for m in ("hello there", "price of AAPL", "what is the weather", "thanks", "buy NVDA", "How are you?"):
        assert _needs_tools(m) == _needs_tools(m, discussion=True)


@pytest.mark.asyncio
async def test_execute_tool_without_key_and_with_key():
    from ai.tools import execute_tool
    with patch("db.crud.get_assetfeed_key", new=AsyncMock(return_value=None)):
        out = await execute_tool("get_stock_discussion", {"ticker": "AAPL"}, user_id=5)
        assert "/assetfeed" in out
    with patch("db.crud.get_assetfeed_key", new=AsyncMock(return_value=KEY)), \
         patch("services.financial.assetfeed.discussion_summary", new=AsyncMock(return_value="SUMMARY")) as summ:
        assert await execute_tool("get_stock_discussion", {"ticker": "brk-b"}, user_id=5) == "SUMMARY"
        summ.assert_awaited_once_with(5, KEY, "BRK-B")
        assert "valid stock ticker" in await execute_tool("get_stock_discussion", {"ticker": "!!"}, user_id=5)
        assert "user context" in await execute_tool("get_stock_discussion", {"ticker": "AAPL"})


# ─── Storage: encrypted, and removed with the user ────────────────────────────

class _FakeUsers:
    def __init__(self):
        self.doc = {"telegram_id": 7, "integrations": {}}

    async def update_one(self, flt, update):
        for k, v in update["$set"].items():
            parts = k.split(".")
            node = self.doc
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v

    async def find_one(self, flt, proj=None):
        return self.doc

    async def delete_one(self, flt):
        self.doc = None
        return NS(deleted_count=1)


def _fake_db(users):
    return NS(users=users,
              messages=NS(delete_many=AsyncMock(return_value=NS(deleted_count=2))),
              alerts=NS(delete_many=AsyncMock(return_value=NS(deleted_count=1))))


@pytest.mark.asyncio
async def test_key_is_stored_encrypted_round_trips_and_clears():
    from db import crud
    users = _FakeUsers()
    with patch.object(crud, "get_db", return_value=_fake_db(users)):
        await crud.set_assetfeed_key(7, f"  {KEY}  ")
        stored = users.doc["integrations"]["assetfeed"]
        assert stored["has_key"] is True and KEY not in json.dumps(stored, default=str)
        assert stored["key_encrypted"] and stored["key_encrypted"] != KEY
        assert await crud.get_assetfeed_key(7) == KEY
        assert crud.assetfeed_key_from_user(users.doc) == KEY
        assert await crud.clear_assetfeed_key(7) is True
        assert await crud.get_assetfeed_key(7) is None
        assert await crud.clear_assetfeed_key(7) is False
    assert crud.assetfeed_key_from_user(None) is None
    assert crud.assetfeed_key_from_user({"integrations": {"assetfeed": {"has_key": True, "key_encrypted": "garbage"}}}) is None


@pytest.mark.asyncio
async def test_delete_my_data_removes_key_and_cached_answers(http):
    from db import crud
    http.install(lambda r: _ok("AAPL", _series([1, 2, 3])))
    await af.fetch_series(7, KEY, "AAPL")
    assert fcache.get_cached(af._cache_key(7, "AAPL", "mentions")) is not None
    users = _FakeUsers()
    with patch.object(crud, "get_db", return_value=_fake_db(users)), \
         patch("ai.memory.get_memory_manager", return_value=NS(delete_user_memories=AsyncMock())):
        await crud.set_assetfeed_key(7, KEY)
        counts = await crud.delete_all_user_data(7)
    assert counts["users"] == 1 and users.doc is None          # the user document, key included, is gone
    assert fcache.get_cached(af._cache_key(7, "AAPL", "mentions")) is None


def test_new_users_start_without_a_key():
    from db.models import new_user
    assert new_user(1)["integrations"]["assetfeed"] == {"has_key": False, "key_encrypted": None, "added_at": None}


def test_key_validation():
    from security.validation import is_valid_assetfeed_key as ok
    assert ok(KEY) and ok("12|AbCdEfGhIjKlMnOpQrStUvWxYz0123456789")
    assert not ok("short") and not ok("has space in the middle of the key") and not ok("bad\nkey" * 5)
    assert not ok("x" * 300) and not ok(None) and not ok("key-with-$-char-0123456789")


# ─── /assetfeed command ───────────────────────────────────────────────────────

def _update(text_args):
    msg = NS(reply_text=AsyncMock(), delete=AsyncMock())
    upd = NS(message=msg, effective_user=NS(id=123, username="u", first_name="F"))
    ctx = NS(args=text_args, bot=NS(send_message=AsyncMock()))
    return upd, ctx, msg


@pytest.fixture
def open_gate():
    from security import rate_limit as rl
    rl._limiter = None
    with patch("bot.handlers._gate", new=AsyncMock(return_value=True)):
        yield


@pytest.mark.asyncio
async def test_command_saves_key_deletes_message_and_never_echoes_it(open_gate, caplog):
    from bot.handlers import handle_assetfeed
    upd, ctx, msg = _update([KEY])
    with patch("db.crud.set_assetfeed_key", new=AsyncMock()) as setter, caplog.at_level(logging.DEBUG):
        await handle_assetfeed(upd, ctx)
    setter.assert_awaited_once_with(123, KEY)
    msg.delete.assert_awaited_once()
    sent = ctx.bot.send_message.call_args.kwargs
    assert sent["chat_id"] == 123 and "saved" in sent["text"] and KEY not in sent["text"]
    msg.reply_text.assert_not_called()
    assert KEY not in caplog.text


@pytest.mark.asyncio
async def test_command_rejects_malformed_key(open_gate):
    from bot.handlers import handle_assetfeed
    upd, ctx, msg = _update(["nope"])
    with patch("db.crud.set_assetfeed_key", new=AsyncMock()) as setter:
        await handle_assetfeed(upd, ctx)
    setter.assert_not_called()
    assert "valid AssetFeed" in msg.reply_text.call_args[0][0]
    msg.delete.assert_not_called()


@pytest.mark.asyncio
async def test_command_status_and_clear_and_help(open_gate):
    from bot.handlers import handle_assetfeed
    user = {"integrations": {"assetfeed": {"has_key": True, "added_at": "2026-12-01T10:00:00"}}}
    upd, ctx, msg = _update(["status"])
    with patch("db.crud.get_user", new=AsyncMock(return_value=user)):
        await handle_assetfeed(upd, ctx)
    assert "active" in msg.reply_text.call_args[0][0] and "2026-12-01" in msg.reply_text.call_args[0][0]

    upd, ctx, msg = _update(["clear"])
    af_cache_key = af._cache_key(123, "AAPL", "mentions")
    fcache.set_cached(af_cache_key, {"asset": "AAPL", "series": []}, ttl=60)
    with patch("db.crud.clear_assetfeed_key", new=AsyncMock(return_value=True)) as clr:
        await handle_assetfeed(upd, ctx)
    clr.assert_awaited_once_with(123)
    assert "removed" in msg.reply_text.call_args[0][0]
    assert fcache.get_cached(af_cache_key) is None

    upd, ctx, msg = _update([])
    with patch("db.crud.get_user", new=AsyncMock(return_value={"integrations": {}})):
        await handle_assetfeed(upd, ctx)
    assert "/assetfeed" in msg.reply_text.call_args[0][0]


def test_command_is_registered_and_listed_in_help():
    from bot import handlers
    added = []
    app = NS(add_handler=lambda h: added.append(h))
    handlers.setup_handlers(app)
    commands = {c for h in added for c in getattr(h, "commands", [])}
    assert {"assetfeed", "byok"} <= commands


# ─── Morning briefing ─────────────────────────────────────────────────────────

def _user_with_key(watchlist=("AAPL", "TSLA")):
    from security.token_crypto import encrypt_token_blob
    return {"telegram_id": 9, "first_name": "Ann",
            "profile": {"watchlist": list(watchlist), "role": "Investor", "interests": []},
            "integrations": {"assetfeed": {"has_key": True, "key_encrypted": encrypt_token_blob({"k": KEY})}}}


@pytest.mark.asyncio
async def test_briefing_adds_one_line_per_unusual_stock(http):
    from jobs.briefings import _assetfeed_buzz_lines

    def handler(request):
        if request.url.params["identifier"] == "AAPL":
            return _ok("AAPL", _series([20, 20, 20, 20, 20, 20, 80]))   # 4x, 80 mentions
        return _ok("TSLA", _series([20, 20, 20, 20, 20, 20, 30]))      # quiet
    http.install(handler)
    out = await _assetfeed_buzz_lines(_user_with_key(), ["AAPL", "TSLA"])
    assert out.count("\n") == 0 and "AAPL" in out and "TSLA" not in out
    assert (_today() - timedelta(days=1)).isoformat() in out
    assert {r.url.params["kind"] for r in http} == {"mentions"}      # no sentiment request in the briefing


@pytest.mark.asyncio
async def test_briefing_is_untouched_without_a_key(http):
    from jobs.briefings import _assetfeed_buzz_lines
    user = {"telegram_id": 9, "integrations": {"assetfeed": {"has_key": False}}}
    assert await _assetfeed_buzz_lines(user, ["AAPL"]) == ""
    assert await _assetfeed_buzz_lines({"telegram_id": 9}, ["AAPL"]) == ""
    assert len(http) == 0


@pytest.mark.asyncio
async def test_briefing_survives_errors_and_stops_on_a_dead_key(http):
    from jobs.briefings import _assetfeed_buzz_lines
    http.install(lambda r: httpx.Response(401, json={"success": False}))
    assert await _assetfeed_buzz_lines(_user_with_key(), ["AAPL", "TSLA", "MSFT"]) == ""
    assert len(http) == 1                                              # stopped after the first 401
    fcache.clear()
    http.clear()
    http.install(lambda r: (_ for _ in ()).throw(RuntimeError("boom")))
    assert await _assetfeed_buzz_lines(_user_with_key(), ["AAPL"]) == ""


@pytest.mark.asyncio
async def test_full_briefing_text_gains_the_line_only_with_a_key(http):
    from jobs import briefings
    http.install(lambda r: _ok(r.url.params["identifier"], _series([20, 20, 20, 20, 20, 20, 90])))
    gw = NS(generate=AsyncMock(return_value="Good morning!"))
    with patch.object(briefings, "get_gateway", return_value=gw), \
         patch.object(briefings, "get_market_summary", new=AsyncMock(return_value="m")), \
         patch.object(briefings, "get_earnings_calendar", new=AsyncMock(return_value="e")), \
         patch.object(briefings, "get_market_news", new=AsyncMock(return_value="n")), \
         patch.object(briefings, "get_stock_quote", new=AsyncMock(return_value="q")):
        with_key = await briefings._generate_briefing(_user_with_key(["AAPL"]))
        plain_user = _user_with_key(["AAPL"])
        plain_user["integrations"]["assetfeed"] = {"has_key": False, "key_encrypted": None}
        without = await briefings._generate_briefing(plain_user)
    assert with_key.startswith("Good morning!\n\n") and "AAPL" in with_key and "90 mentions" in with_key
    assert without == "Good morning!"
