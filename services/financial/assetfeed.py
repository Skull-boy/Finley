"""
AssetFeed discussion data: daily mentions and sentiment for a stock.

Optional, per-user: every call uses the user's own AssetFeed key (added with
/assetfeed). Without a key nothing in this module is reached.

Endpoint: GET https://api.assetfeed.com/api/v2/get_chart_data
          ?class=stock&identifier=AAPL&kind=mentions&days=7   (header X-Api-Token)
  kind=mentions -> one mention count per UTC day
  kind=index    -> AssetFeed Sentiment Index per UTC day, 0 (very bearish) .. 100 (very bullish);
                   a day can be null when there were too few posts.

Rules this module enforces:
  * The key travels only in the X-Api-Token header — never in a URL, a log line,
    an exception message or a cached value.
  * The response is used only if data.asset.identifier matches the requested ticker.
  * 7 days are requested and each answer is cached for a day (per user, per ticker,
    per kind, per UTC date), so a repeated question or the morning briefing does not
    spend another request.
  * Only full UTC days count: today (still open) and null days are dropped, and the
    latest remaining day is "the latest full day".
  * 401 / 403 / 429 and network problems become an AssetFeedError carrying a plain
    message for the user; nothing here raises anything else to the caller.
"""
import html
import logging
import re
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from services.financial.cache import get_cached, invalidate_prefix, set_cached

logger = logging.getLogger("finbot")

API_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
DAYS = 7
CACHE_TTL = 24 * 3600
_TIMEOUT = 10

# Morning-briefing rule: last full day >= 2x the average of the earlier days and >= 20 mentions.
SPIKE_RATIO = 2.0
SPIKE_MIN_MENTIONS = 20
SPIKE_MIN_PRIOR_DAYS = 3  # an average over fewer days than this says nothing

# Sentiment index bands (0-100). Between the bands the day reads as neutral.
POSITIVE_FROM = 60
NEGATIVE_UPTO = 40

_SHARE_CLASS = re.compile(r"^[A-Z]{1,5}-[A-Z]{1,2}$")


class AssetFeedError(Exception):
    """Expected failure; `kind` is machine-readable, `user_message` is safe to show."""

    def __init__(self, kind: str, user_message: str) -> None:
        super().__init__(user_message)
        self.kind = kind
        self.user_message = user_message


def api_ticker(ticker: str) -> Optional[str]:
    """Ticker as AssetFeed spells it: upper case, share class with a dot (BRK-B -> BRK.B).

    Returns None for anything that is not a plain stock ticker (indices such as ^GSPC, empty values).
    """
    t = (ticker or "").strip().upper()
    if not t or t.startswith("^"):
        return None
    if _SHARE_CLASS.match(t):
        t = t.replace("-", ".")
    return t


def cache_prefix(user_id: int) -> str:
    return f"assetfeed:{user_id}:"


def evict_user_cache(user_id: int) -> None:
    """Drop every cached AssetFeed answer of one user (key changed or removed, data erased)."""
    try:
        invalidate_prefix(cache_prefix(user_id))
    except Exception:  # noqa: BLE001 - cache hygiene must never break the caller
        logger.debug("assetfeed cache eviction failed for user %s", user_id)


def _today_utc() -> date:
    return datetime.now(timezone.utc).date()


def _cache_key(user_id: int, ticker: str, kind: str) -> str:
    return f"{cache_prefix(user_id)}{ticker}:{kind}:{_today_utc().isoformat()}"


def _error_for_status(status: int, body: Any) -> AssetFeedError:
    code = ""
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        code = str(body["error"].get("code") or "")
    if status == 401:
        return AssetFeedError(
            "auth", "AssetFeed rejected your key (401). Check it with /assetfeed status "
                    "or send a new one with /assetfeed <key>.")
    if status == 403:
        return AssetFeedError(
            "forbidden", "AssetFeed says your key is not allowed to read this data (403). "
                         "Check your AssetFeed account, or replace the key with /assetfeed <key>.")
    if status == 429:
        if code == "credits_exhausted":
            return AssetFeedError(
                "rate_limited", "Your AssetFeed credits for this period are used up (429). "
                                "They reset at the start of the next period; no data from AssetFeed until then.")
        return AssetFeedError(
            "rate_limited", "AssetFeed is limiting your requests right now (429). Try again a little later.")
    if status in (404, 422):
        return AssetFeedError("no_data", "AssetFeed has no discussion data for this ticker.")
    return AssetFeedError("unavailable", "AssetFeed is not available right now. Try again later.")


async def _request(api_key: str, ticker: str, kind: str) -> Dict[str, Any]:
    """One HTTP call; returns the validated {"asset": ..., "series": [...]} or raises AssetFeedError."""
    params = {"class": "stock", "identifier": ticker, "kind": kind, "days": DAYS}
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(API_URL, params=params, headers={"X-Api-Token": api_key})
    except httpx.HTTPError as exc:
        # Only the exception class: a message could echo request details.
        logger.warning("AssetFeed request failed: %s", type(exc).__name__)
        raise AssetFeedError("unavailable", "AssetFeed is not available right now. Try again later.") from None

    try:
        body = resp.json()
    except ValueError:
        body = None

    if resp.status_code != 200:
        raise _error_for_status(resp.status_code, body)

    data = body.get("data") if isinstance(body, dict) and body.get("success") is not False else None
    asset = data.get("asset") if isinstance(data, dict) else None
    series = data.get("series") if isinstance(data, dict) else None
    if not isinstance(asset, dict) or not isinstance(series, list):
        raise AssetFeedError("unavailable", "AssetFeed sent an answer I could not read. Try again later.")
    if str(asset.get("identifier", "")).strip().upper() != ticker.upper():
        # Do not use data for another asset.
        logger.warning("AssetFeed answered for a different asset than requested; data discarded")
        raise AssetFeedError("no_data", "AssetFeed has no discussion data for this ticker.")
    return {"asset": str(asset.get("identifier")), "series": series}


async def fetch_series(user_id: int, api_key: str, ticker: str, kind: str = "mentions") -> List[Dict[str, Any]]:
    """Daily series for `ticker` (validated, cached for the UTC day). Raises AssetFeedError."""
    sym = api_ticker(ticker)
    if sym is None:
        raise AssetFeedError("no_data", "That is not a stock ticker AssetFeed can look up.")
    key = _cache_key(user_id, sym, kind)
    hit = get_cached(key)
    if isinstance(hit, dict):
        if hit.get("error"):
            raise AssetFeedError(hit["error"], hit.get("message", ""))
        return hit["series"]
    try:
        result = await _request(api_key, sym, kind)
    except AssetFeedError as exc:
        if exc.kind == "no_data":  # asking again today would only spend another request
            set_cached(key, {"error": exc.kind, "message": exc.user_message}, ttl=CACHE_TTL)
        raise
    set_cached(key, result, ttl=CACHE_TTL)
    return result["series"]


# ─── Series helpers (pure) ────────────────────────────────────────────────────

def full_days(series: List[Dict[str, Any]], today: Optional[date] = None) -> List[Tuple[date, float]]:
    """Ascending (date, value) pairs for complete UTC days with a real number.

    Today's (still open) day, null or non-numeric values, bad dates and repeats are dropped.
    """
    today = today or _today_utc()
    out: Dict[date, float] = {}
    for row in series or []:
        if not isinstance(row, dict):
            continue
        value = row.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value < 0:
            continue
        try:
            day = date.fromisoformat(str(row.get("date"))[:10])
        except ValueError:
            continue
        if day < today:
            out[day] = float(value)
    return sorted(out.items())


def mention_spike(series: List[Dict[str, Any]], today: Optional[date] = None) -> Optional[Dict[str, Any]]:
    """Briefing rule. Returns {"date", "mentions", "average", "ratio"} or None.

    The latest full day must have at least SPIKE_MIN_MENTIONS mentions and at least
    SPIKE_RATIO times the average of the full days before it (needs SPIKE_MIN_PRIOR_DAYS of them).
    """
    days = full_days(series, today)
    if len(days) < SPIKE_MIN_PRIOR_DAYS + 1:
        return None
    last_day, last_value = days[-1]
    prior = [v for _, v in days[:-1]]
    average = sum(prior) / len(prior)
    if last_value < SPIKE_MIN_MENTIONS or last_value < SPIKE_RATIO * average:
        return None
    return {"date": last_day.isoformat(), "mentions": int(last_value), "average": average,
            "ratio": (last_value / average) if average > 0 else None}


def sentiment_word(value: float) -> str:
    if value >= POSITIVE_FROM:
        return "positive"
    if value <= NEGATIVE_UPTO:
        return "negative"
    return "neutral"


def briefing_line(ticker: str, spike: Dict[str, Any]) -> str:
    """One HTML-safe line for the morning briefing."""
    avg = spike["average"]
    avg_txt = f"{avg:.0f}" if avg >= 10 else f"{avg:.1f}"
    ratio = spike["ratio"]
    ratio_txt = f", {ratio:.1f}x" if ratio else ""
    return (f"💬 <b>{html.escape(ticker)}</b>: {spike['mentions']} mentions on {spike['date']} "
            f"(average of the days before: {avg_txt}{ratio_txt}) — AssetFeed")


# ─── Tool-facing summary ──────────────────────────────────────────────────────

async def discussion_summary(user_id: int, api_key: str, ticker: str) -> str:
    """Plain-text answer for the agent tool: daily mentions, plus sentiment when available."""
    sym = api_ticker(ticker)
    if sym is None:
        return "That is not a stock ticker AssetFeed can look up."
    try:
        mentions = full_days(await fetch_series(user_id, api_key, sym, "mentions"))
    except AssetFeedError as exc:
        return exc.user_message
    if not mentions:
        return (f"AssetFeed returned no complete day of mentions for {sym} yet. "
                "Try again later.")

    sentiment: Dict[date, float] = {}
    try:
        sentiment = dict(full_days(await fetch_series(user_id, api_key, sym, "index")))
    except AssetFeedError:
        pass  # sentiment is optional: show mentions only

    lines = [f"AssetFeed discussion for {sym} (complete UTC days, source: AssetFeed):"]
    for day, count in mentions:
        s = sentiment.get(day)
        tail = f", sentiment index {s:.0f}/100 ({sentiment_word(s)})" if s is not None else ""
        lines.append(f"- {day.isoformat()}: {int(count)} mentions{tail}")
    last_day, last_count = mentions[-1]
    prior = [v for _, v in mentions[:-1]]
    if prior:
        lines.append(f"Latest complete day {last_day.isoformat()}: {int(last_count)} mentions; "
                     f"average of the {len(prior)} days before: {sum(prior) / len(prior):.1f}.")
    else:
        lines.append(f"Latest complete day {last_day.isoformat()}: {int(last_count)} mentions.")
    if sentiment:
        lines.append("Sentiment index: 0 = very bearish, 100 = very bullish; "
                     f"{POSITIVE_FROM}+ read as positive, {NEGATIVE_UPTO} or less as negative.")
    else:
        lines.append("Sentiment is not available for this ticker right now; only mentions are shown.")
    lines.append("Mention counts describe how much people talk, not whether the stock will rise or fall.")
    return "\n".join(lines)
