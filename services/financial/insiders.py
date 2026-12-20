"""Private, on-demand Form 4 lookup. No chat messages or user IDs leave Finley."""

import re
from datetime import UTC, date, datetime
from html import escape

import httpx

API_URL = "https://api.alphai.io/api/news/insider/"
_SEC = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/[0-9]+/[0-9]+/[A-Za-z0-9_./-]+")
_VERBS = {"P": "bought", "S": "sold", "D": "transferred"}


def _line(item: dict) -> str:
    trade = item["insider"]
    original = item["original"]
    owner = escape(trade["insider_name"][:100])
    shares = trade["shares"]
    if len(shares) > 30 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", shares):
        raise ValueError("Invalid share count")
    code = trade["transaction_code"]
    verb = _VERBS.get(code, "reported")
    recipient = " to the issuer" if code == "D" else ""
    flags = []
    if original.get("ownership_form") in ("direct", "indirect"):
        flags.append(original["ownership_form"])
    if trade.get("is_10b5_1"):
        flags.append("10b5-1")
    suffix = f" ({', '.join(flags)})" if flags else ""
    traded = date.fromisoformat(trade["transaction_date"])
    filed = datetime.fromisoformat(trade["filed_at"])
    if filed.tzinfo is None:
        raise ValueError("Missing filing time zone")
    url = original["url"]
    link = f' · <a href="{url}">Form 4</a>' if len(url) <= 260 and _SEC.fullmatch(url) else ""
    return (
        f"{owner} {verb} {shares} shares{recipient}{suffix}\n"
        f"Last trade {traded} · Filed {filed.astimezone(UTC):%Y-%m-%d %H:%M} UTC{link}"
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
        if response.status_code in (401, 403):
            return "AlphAI denied access. Check ALPHAI_API_KEY on the server."
        if response.status_code == 429:
            return "AlphAI request limit reached. Try again later."
        response.raise_for_status()
        items = response.json()["results"]
        if not isinstance(items, list):
            raise TypeError("Unexpected feed")
        if not items:
            return f"No recent Form 4 transactions returned for {escape(ticker)}."
        lines = []
        for item in items[:5]:
            try:
                lines.append(_line(item))
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                # A legacy row can lack its transaction block. Keep the other groups.
                continue
        if not lines:
            return "These filings have no usable transaction details."
        if len(lines) < len(items[:5]):
            lines.append("Some filings had no usable transaction details.")
        return "\n\n".join([f"<b>{escape(ticker)} · Form 4 via AlphAI</b>", *lines])
    except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError):
        return "Form 4 details are unavailable. Try Finley's direct EDGAR lookup."
