from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import SecretStr

from bot.handlers import handle_insiders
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
        assert request.url.params["symbol"] == "ABC"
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
    assert "disposed to issuer" in result
    assert "untrusted" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [(200, "No recent"), (401, "unavailable"), (429, "limit")])
async def test_empty_and_errors(status, expected):
    def reply(request):
        return httpx.Response(status, json={"results": [], "message": "dummy"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    with patch("services.financial.insiders.httpx.AsyncClient", return_value=client):
        result = await recent_trades("ABC", "dummy")
    assert expected in result and "dummy" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("user,chat,key,args,allowed,called", [
    (42, 42, "dummy", ["abc"], True, True),
    (42, 42, "dummy", ["abc"], False, False),
    (42, 42, "", ["abc"], True, False),
    (42, -1, "dummy", ["abc"], True, False),
    (43, 43, "dummy", ["abc"], True, False),
    (42, 42, "dummy", ["<tag>"], True, False),
])
async def test_private_owner_only(monkeypatch, user, chat, key, args, allowed, called):
    monkeypatch.setattr(settings, "alphai_owner_id", "42")
    monkeypatch.setattr(settings, "alphai_api_key", SecretStr(key))
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat), effective_user=SimpleNamespace(id=user),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    with patch("bot.handlers._gate", AsyncMock(return_value=allowed)), \
         patch("services.financial.insiders.recent_trades", AsyncMock(return_value="OK")) as lookup:
        await handle_insiders(update, SimpleNamespace(args=args))
        if called:
            lookup.assert_awaited_once_with("ABC", "dummy")
        else:
            lookup.assert_not_awaited()


def test_command_is_disabled_until_both_settings_exist(monkeypatch):
    from unittest.mock import Mock

    from bot.handlers import setup_handlers

    for key, owner, enabled in [("", "42", False), ("dummy", "", False), ("dummy", "42", True)]:
        monkeypatch.setattr(settings, "alphai_owner_id", owner)
        monkeypatch.setattr(settings, "alphai_api_key", SecretStr(key))
        app = Mock()
        setup_handlers(app)
        callbacks = [call.args[0].callback for call in app.add_handler.call_args_list]
        assert (handle_insiders in callbacks) == enabled
