"""
Gemini Function Calling Tool Definitions + Executor.

Tools are registered with Gemini so the AI can decide WHEN to call them.
The AI automatically picks which tools to use based on the user's request.
No user command needed — just natural language.

Uses the new `google.genai` SDK types.
"""
import asyncio
import functools
import logging
import time
from typing import Any, Dict, List, Optional

from google.genai import types

logger = logging.getLogger("finbot")


def _timed(component: str, extra_fn=None):
    """Step 2 latency probe — logs duration, never alters logic or exceptions."""
    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            _t0 = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                try:
                    _extra = extra_fn(*args, **kwargs) if extra_fn else ""
                except Exception:
                    _extra = ""
                logger.info(
                    "LATENCY | component=%s | duration=%.3f | extra=%s",
                    component, time.perf_counter() - _t0, _extra,
                )
        return wrapper
    return deco


# ─── Tool Declarations ────────────────────────────────────────────────────────

def _make_tools() -> types.Tool:
    """Build the complete set of financial tools for Gemini function calling."""
    declarations = [
        types.FunctionDeclaration(
            name="get_stock_quote",
            description="Get the current real-time stock price, change percentage, and key metrics for a stock ticker symbol.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="Stock ticker symbol (e.g., AAPL, TSLA, NVDA)"
                    )
                },
                required=["ticker"]
            )
        ),
        types.FunctionDeclaration(
            name="get_company_news",
            description="Get the latest news articles for a specific company. Use when the user asks about recent events, announcements, or what's happening with a company.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="Stock ticker symbol"
                    ),
                    "days": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of days of news to retrieve (default: 7)"
                    )
                },
                required=["ticker"]
            )
        ),
        types.FunctionDeclaration(
            name="get_market_summary",
            description="Get the current market overview including major index performance (S&P 500, NASDAQ, Dow Jones). Use for 'what's happening in the market' type questions.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "placeholder": types.Schema(
                        type=types.Type.STRING,
                        description="Not used. Pass empty string."
                    )
                }
            )
        ),
        types.FunctionDeclaration(
            name="get_company_financials",
            description="Get fundamental financial data for a company: revenue, earnings, P/E ratio, profit margins, debt levels. Use for investment analysis or company comparison.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="Stock ticker symbol"
                    )
                },
                required=["ticker"]
            )
        ),
        types.FunctionDeclaration(
            name="get_earnings_calendar",
            description="Get upcoming earnings announcements for the next N days, or for a specific company. Use when user asks about upcoming earnings reports.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "days_ahead": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of days ahead to look (default: 7)"
                    ),
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="Specific ticker to check (optional)"
                    )
                }
            )
        ),
        types.FunctionDeclaration(
            name="search_sec_filings",
            description="Search SEC EDGAR for recent regulatory filings (10-K, 10-Q, 8-K, insider transactions) for a company.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="Stock ticker symbol"
                    ),
                    "filing_type": types.Schema(
                        type=types.Type.STRING,
                        description="Type of filing: 10-K, 10-Q, 8-K, 4 (insider). Leave empty for all recent."
                    )
                },
                required=["ticker"]
            )
        ),
        types.FunctionDeclaration(
            name="get_market_news",
            description="Get general financial market news not tied to a specific company. Use for questions about macro events, Fed, inflation, economic data.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "category": types.Schema(
                        type=types.Type.STRING,
                        description="News category: general, forex, crypto, merger, technology"
                    )
                }
            )
        ),
        types.FunctionDeclaration(
            name="add_to_watchlist",
            description="Add one or more stock tickers to the user's personal watchlist for ongoing monitoring.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "tickers": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="List of ticker symbols to add"
                    )
                },
                required=["tickers"]
            )
        ),
        types.FunctionDeclaration(
            name="set_price_alert",
            description="Set a price alert for a stock. The user will be notified when the price crosses the threshold.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(type=types.Type.STRING, description="Ticker symbol"),
                    "threshold": types.Schema(type=types.Type.NUMBER, description="Price threshold"),
                    "direction": types.Schema(
                        type=types.Type.STRING,
                        description="above or below — alert when price goes above or below threshold"
                    )
                },
                required=["ticker", "threshold", "direction"]
            )
        ),
        types.FunctionDeclaration(
            name="get_watchlist_summary",
            description="Get a quick summary of the user's current watchlist including latest prices and changes.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "placeholder": types.Schema(
                        type=types.Type.STRING,
                        description="Not used. Pass empty string."
                    )
                }
            )
        ),
        types.FunctionDeclaration(
            name="compare_companies",
            description="Compare two or more companies across key financial metrics: revenue growth, profitability, valuation, and analyst sentiment.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "tickers": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="List of ticker symbols to compare (2-4 companies)"
                    )
                },
                required=["tickers"]
            )
        ),
        types.FunctionDeclaration(
            name="get_analyst_ratings",
            description="Get the latest analyst ratings and price targets for a stock.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(type=types.Type.STRING, description="Ticker symbol")
                },
                required=["ticker"]
            )
        ),
    ]
    return types.Tool(function_declarations=declarations)


def _make_discussion_declaration() -> types.FunctionDeclaration:
    """The AssetFeed discussion tool. Offered only to users who added their own key (/assetfeed)."""
    return types.FunctionDeclaration(
        name="get_stock_discussion",
        description=(
            "Get what people are saying about a stock: daily mentions and sentiment "
            "(positive/negative) for the latest complete days, from AssetFeed. Use when the user asks "
            "what people say, the buzz, chatter, discussion or sentiment about a stock."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "ticker": types.Schema(
                    type=types.Type.STRING,
                    description="Stock ticker symbol (e.g., AAPL, TSLA, BRK-B)"
                )
            },
            required=["ticker"]
        )
    )


def tools_for_user(user: Optional[Dict[str, Any]]) -> types.Tool:
    """
    Tool set for one user. Users without an AssetFeed key get exactly FINANCIAL_TOOLS
    (the discussion tool is not even declared to the model); users with a key get it added.
    """
    if (user or {}).get("integrations", {}).get("assetfeed", {}).get("has_key"):
        return _TOOLS_WITH_DISCUSSION
    return FINANCIAL_TOOLS


# ─── Tool Executor ────────────────────────────────────────────────────────────


def _cap(text: str, max_chars: int) -> str:
    """Step 5A: bound LLM-bound tool payloads without breaking meaning.

    Cuts at a line boundary so surviving items stay well-formed (headlines,
    links, metrics intact); the tail — oldest news, later calendar dates —
    is what goes. Service outputs themselves are untouched (/watchlist and
    caches display the raw strings).
    """
    if not text or len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].rstrip() + "\n…[truncated]"


@_timed("tool_call", lambda tool_name, *a, **k: f"tool={tool_name}")
async def execute_tool(tool_name: str, args: Dict[str, Any], user_id: Optional[int] = None) -> str:
    """
    Route a tool call to the appropriate service function.
    Returns a formatted string result that Gemini will use to generate its response.

    user_id is threaded through from the request context so concurrent
    users never share state.
    """
    from security.validation import clean_ticker

    def _ticker() -> str:
        ticker = clean_ticker(args.get("ticker", ""))
        if not ticker:
            raise _InvalidTicker()
        return ticker

    try:
        if tool_name == "get_stock_quote":
            from services.financial.market import get_stock_quote
            return await get_stock_quote(_ticker())

        elif tool_name == "get_company_news":
            from services.financial.news import get_company_news
            return _cap(await get_company_news(_ticker(), args.get("days", 7)), 1500)

        elif tool_name == "get_market_summary":
            from services.financial.market import get_market_summary
            return await get_market_summary()

        elif tool_name == "get_company_financials":
            from services.financial.fundamentals import get_company_financials
            return _cap(await get_company_financials(_ticker()), 1500)

        elif tool_name == "get_earnings_calendar":
            from services.financial.earnings import get_earnings_calendar
            return _cap(await get_earnings_calendar(
                days_ahead=args.get("days_ahead", 7),
                ticker=_ticker() if args.get("ticker") else None
            ), 1200)

        elif tool_name == "search_sec_filings":
            from services.financial.sec_edgar import search_sec_filings
            return _cap(await search_sec_filings(_ticker(), args.get("filing_type", "")), 1500)

        elif tool_name == "get_market_news":
            from services.financial.news import get_market_news
            return _cap(await get_market_news(args.get("category", "general")), 1200)

        elif tool_name == "add_to_watchlist":
            if user_id:
                from db.crud import add_to_watchlist
                tickers = args.get("tickers", [])
                if tickers:
                    added = await add_to_watchlist(user_id, tickers)
                    if added == 0:
                        return "Couldn't add those to your watchlist — invalid tickers, or the watchlist is full (max 50)."
                    return f"Added {', '.join(tickers[:added])} to your watchlist."
            return "Could not add to watchlist — user context missing."

        elif tool_name == "set_price_alert":
            if user_id:
                from db.crud import create_alert, get_active_alerts, get_user
                from security.validation import (
                    clean_ticker, is_valid_direction, is_valid_threshold,
                )
                from security.tiers import alert_limit_for
                ticker = clean_ticker(args.get("ticker", ""))
                direction = args.get("direction", "")
                try:
                    threshold = float(args["threshold"])
                except (KeyError, TypeError, ValueError):
                    threshold = float("nan")

                if not ticker:
                    return "I couldn't set that alert — please use a valid stock ticker (e.g. AAPL)."
                if not is_valid_threshold(threshold):
                    return "I couldn't set that alert — the price threshold must be a positive number."
                if not is_valid_direction(direction):
                    return "I couldn't set that alert — direction must be 'above' or 'below'."

                # Phase 3 tiered alert cap (free 5, pro 50)
                try:
                    user = await get_user(user_id)
                except Exception:
                    user = None
                limit = alert_limit_for(user, user_id)
                existing = await get_active_alerts(user_id)
                if len(existing) >= limit:
                    if limit <= 5:
                        return (
                            f"You have {len(existing)}/{limit} alerts (Free tier). "
                            f"Add /byok for 50 alerts or delete one via /alerts."
                        )
                    return (
                        f"You already have {limit} active alerts — "
                        "deactivate some before adding more."
                    )

                await create_alert(
                    user_id,
                    f"price_{direction}",
                    ticker,
                    {"threshold": threshold, "direction": direction},
                    f"{ticker} {direction} ${threshold:.2f}"
                )
                return f"Alert set: I'll notify you when {ticker} goes {direction} ${threshold:.2f}."
            return "Could not set alert — user context missing."

        elif tool_name == "get_watchlist_summary":
            if user_id:
                from db.crud import get_user
                from services.financial.market import get_stock_quote
                user = await get_user(user_id)
                if not user:
                    return "Could not retrieve watchlist."
                watchlist = user.get("profile", {}).get("watchlist", [])
                if not watchlist:
                    return "Your watchlist is empty. Add tickers by saying 'add AAPL to my watchlist'."
                quotes = await asyncio.gather(*[get_stock_quote(t) for t in watchlist[:10]])
                return _cap("\n\n".join(q for q in quotes if q), 2000)
            return "Could not get watchlist — user context missing."

        elif tool_name == "compare_companies":
            from services.financial.fundamentals import compare_companies
            tickers = [t for t in (clean_ticker(t) for t in args.get("tickers", [])) if t]
            if not tickers:
                raise _InvalidTicker()
            return _cap(await compare_companies(tickers), 1500)

        elif tool_name == "get_analyst_ratings":
            from services.financial.fundamentals import get_analyst_ratings
            return await get_analyst_ratings(_ticker())

        elif tool_name == "get_stock_discussion":
            if not user_id:
                return "Could not look up discussion — user context missing."
            from db.crud import get_assetfeed_key
            from services.financial.assetfeed import discussion_summary
            api_key = await get_assetfeed_key(user_id)
            if not api_key:
                return ("No AssetFeed key is set. The user can add their own with /assetfeed <key> "
                        "to see what people say about a stock.")
            return _cap(await discussion_summary(user_id, api_key, _ticker()), 1500)

        else:
            return f"Unknown tool: {tool_name}"

    except _InvalidTicker:
        return "That doesn't look like a valid stock ticker — ask the user to confirm the ticker symbol."
    except KeyError as e:
        return f"Tool {tool_name} called with missing required argument: {e}"
    except Exception as e:
        return f"Tool {tool_name} encountered an error: {str(e)}"


# ─── Exported Tools Object ────────────────────────────────────────────────────
FINANCIAL_TOOLS = _make_tools()
_TOOLS_WITH_DISCUSSION = types.Tool(
    function_declarations=[*(FINANCIAL_TOOLS.function_declarations or []), _make_discussion_declaration()]
)


class _InvalidTicker(Exception):
    """Raised internally when a tool receives an invalid ticker format."""
