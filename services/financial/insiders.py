"""Private, on-demand Form 4 lookup. No chat messages or user IDs leave Finley."""

import re
from datetime import datetime, timezone
from html import escape

import httpx

API_URL = "https://api.alphai.io/api/news/insider/"
_SEC = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/[0-9]+/[0-9]+/[A-Za-z0-9_./-]+")
_VERBS = {"P": "bought", "S": "sold", "D": "disposed to issuer"}


def _line(item: dict) -> str:
    trade = item["insider"]
    original = item["original"]
    owner = escape(trade["insider_name"][:100])
    shares = escape(trade["shares"][:30])
    verb = _VERBS.get(trade["transaction_code"], "reported")
    flags = []
    if original.get("ownership_form") in ("direct", "indirect"):
        flags.append(original["ownership_form"])
    if trade.get("is_10b5_1"):
        flags.append("10b5-1")
    suffix = f" ({', '.join(flags)})" if flags else ""
    filed = datetime.fromisoformat(trade["filed_at"]).astimezone(timezone.utc)
    url = original["url"]
    link = f' · <a href="{url}">Form 4</a>' if len(url) <= 260 and _SEC.fullmatch(url) else ""
    return (
        f"{owner} {verb} {shares} shares{suffix}\n"
        f"Last trade {escape(trade['transaction_date'])} · Filed {filed:%Y-%m-%d %H:%M} UTC{link}"
    )


async def recent_trades(ticker: str, api_key: str) -> str:
    """Keep distinct transactions in one filing. A missing feed is different from zero results."""
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.get(
                API_URL,
                params={"symbol": ticker, "page_size": 5, "min_relevance": 1},
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if response.status_code == 429:
            return "AlphAI request limit reached. Try again later."
        response.raise_for_status()
        items = response.json()["results"]
        if not isinstance(items, list):
            raise ValueError("Unexpected feed")
        if not items:
            return f"No recent Form 4 transactions returned for {escape(ticker)}."
        lines = [_line(item) for item in items[:5] if item.get("insider")]
        if not lines:
            return "These filings have no structured transaction details."
        return "\n\n".join([f"<b>{escape(ticker)} · Form 4 via AlphAI</b>", *lines])
    except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError):
        return "Form 4 details are unavailable. Try Finley's direct EDGAR lookup."
