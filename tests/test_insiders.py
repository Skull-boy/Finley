from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from pydantic import SecretStr
from telegram import Bot, Update

from bot.handlers import handle_insiders, setup_handlers
from config import settings
from services.financial.insiders import recent_trades

URL = "https://www.sec.gov/Archives/edgar/data/123/456/filing.htm"


def _item(code, ownership, url=URL):
    return {
        "original": {"url": url, "ownership_form": ownership},
        "insider": {
            "transaction_code": code, "shares": "25", "insider_name": "A & B",
            "transaction_date": "2026-12-11", "filed_at": "2026-12-14T16:30:10Z",
        },
    }


@pytest.mark.asyncio
async def test_two_groups_in_one_filing():
    def reply(request):
        assert request.url.copy_with(query=None) == httpx.URL("https://api.alphai.io/api/news/insider/")
        assert dict(request.url.params) == {"symbol": "ABC", "page_size": "5", "min_relevance": "1"}
        assert request.headers["Authorization"] == "Bearer dummy"
        assert "dummy" not in str(request.url)
        return httpx.Response(200, json={"results": [
            _item("P", "direct"), _item("S", "indirect"),
            _item("D", None, "https://www.sec.gov.example.org/untrusted"),
        ]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("services.financial.insiders.httpx.AsyncClient", return_value=client):
        result = await recent_trades("ABC", "dummy")
    assert result.count(URL) == 2
    assert "A &amp; B bought 25 shares (direct)" in result
    assert "sold 25 shares (indirect)" in result
    assert "2026-12-11" in result and "2026-12-14 16:30 UTC" in result
    assert "transferred 25 shares to the issuer" in result
    assert "untrusted" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [
    (200, "No recent"), (401, "denied"), (403, "denied"), (429, "limit"), (503, "unavailable"),
])
async def test_empty_and_errors(status, expected):
    def reply(request):
        return httpx.Response(status, json={"results": [], "message": "dummy"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("services.financial.insiders.httpx.AsyncClient", return_value=client):
        result = await recent_trades("ABC", "dummy")
    assert expected in result and "dummy" not in result


@pytest.mark.asyncio
async def test_partial_page_preserves_valid_groups_and_utc():
    good = _item("S", "indirect")
    good["insider"].update(shares="4.2500", is_10b5_1=True, filed_at="2026-12-14T23:30:00-05:00")
    bad = _item("P", "direct")
    bad["insider"]["filed_at"] = "2026-12-14T12:00:00"

    def reply(request):
        return httpx.Response(200, json={"results": [{"insider": None}, good, bad]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("services.financial.insiders.httpx.AsyncClient", return_value=client):
        result = await recent_trades("ABC", "dummy")
    assert result.count(URL) == 1
    assert "sold 4.2500 shares (indirect, 10b5-1)" in result
    assert "Filed 2026-12-15 04:30 UTC" in result and "Some filings" in result


@pytest.mark.asyncio
async def test_timeout_keeps_errors_private():
    def reply(request):
        raise httpx.ReadTimeout("dummy")

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("services.financial.insiders.httpx.AsyncClient", return_value=client):
        result = await recent_trades("ABC", "dummy")
    assert "unavailable" in result and "dummy" not in result


def _update(user=42, chat=42, kind="message"):
    bot = Mock(spec=Bot, username="test_bot", send_message=AsyncMock())
    message = {
        "message_id": 5, "date": 123, "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
        "from": {"id": user, "first_name": "Test", "is_bot": False},
        "text": "/insiders abc", "entities": [{"type": "bot_command", "offset": 0, "length": 9}],
    }
    return Update.de_json({"update_id": 123, kind: message}, bot)


@pytest.mark.asyncio
@pytest.mark.parametrize("user,chat,key,args,allowed,called", [
    (42, 42, "dummy", ["abc"], True, True),
    (42, 42, "dummy", ["abc"], False, False),
    (42, 42, "", ["abc"], True, False),
    (42, -1, "dummy", ["abc"], True, False),
    (42, 43, "dummy", ["abc"], True, False),
    (43, 43, "dummy", ["abc"], True, False),
    (42, 42, "dummy", ["<tag>"], True, False),
])
async def test_private_owner_only(monkeypatch, user, chat, key, args, allowed, called):
    monkeypatch.setattr(settings, "alphai_owner_id", "42")
    monkeypatch.setattr(settings, "alphai_api_key", SecretStr(key))
    update = _update(user, chat)
    with patch("bot.handlers._gate", AsyncMock(return_value=allowed)), \
         patch("services.financial.insiders.recent_trades", AsyncMock(return_value="OK")) as lookup:
        await handle_insiders(update, SimpleNamespace(args=args))
        if called:
            lookup.assert_awaited_once_with("ABC", "dummy")
            assert update.get_bot().send_message.await_args.kwargs["text"] == "OK"
        else:
            lookup.assert_not_awaited()
            if user != 42 or chat != 42:
                update.get_bot().send_message.assert_not_awaited()


@pytest.mark.parametrize("key,owner,webhook,secret,enabled", [
    ("", "42", "", "", False),
    ("dummy", "", "", "", False),
    ("dummy", "invalid", "", "", False),
    ("dummy", "42", "", "", True),
    ("dummy", "42", "https://example.org/hook", "", False),
    ("dummy", "42", "https://example.org/hook", "x" * 16, True),
])
def test_command_registration(monkeypatch, key, owner, webhook, secret, enabled):
    monkeypatch.setattr(settings, "alphai_owner_id", owner)
    monkeypatch.setattr(settings, "alphai_api_key", SecretStr(key))
    monkeypatch.setattr(settings, "telegram_webhook_url", webhook)
    monkeypatch.setattr(settings, "telegram_webhook_secret", secret)
    app = Mock()
    setup_handlers(app)
    handlers = {call.args[0].callback: call.args[0] for call in app.add_handler.call_args_list}
    assert (handle_insiders in handlers) == enabled
    if enabled:
        handler = handlers[handle_insiders]
        assert handler.check_update(_update())
        assert not handler.check_update(_update(chat=-1))
        assert not handler.check_update(_update(kind="edited_message"))
        assert not handler.check_update(_update(kind="business_message"))
