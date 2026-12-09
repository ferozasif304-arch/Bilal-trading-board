import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_UP
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Optional, Tuple

import ccxt.pro as ccxt_pro
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from openai import OpenAI

load_dotenv()

BOARD_API_KEY = os.getenv("TRADING_BOARD_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_TRANSCRIBE_MODEL = os.getenv("OPENAI_TRANSCRIBE_MODEL", "whisper-1").strip()
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "tts-1").strip()
OPENAI_TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "alloy").strip()
APP_PORT = int(os.getenv("PORT", "8000"))

ALLOW_LIVE_ORDERS = os.getenv("ALLOW_LIVE_ORDERS", "false").strip().lower() == "true"
TAKER_FEE_RATE = Decimal(os.getenv("TAKER_FEE_RATE", "0.0005"))

STATE_STORAGE_FILE = os.getenv("STATE_STORAGE_FILE", "enterprise_scalper_state.json")
HISTORY_STORAGE_FILE = os.getenv(
    "HISTORY_STORAGE_FILE", "enterprise_trade_history.json"
)

DEFAULT_NEWS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | [ENTERPRISE-TRADER] | %(levelname)s | %(message)s",
    handlers=[
        RotatingFileHandler(
            "trading_board.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("enterprise-trader")

_http_client: Optional[httpx.AsyncClient] = None
_openai_client: Optional[OpenAI] = (
    OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
)


async def _generate_llm_text(system_prompt: str, user_prompt: str) -> str:
    if _openai_client is None:
        return ""

    def _call() -> str:
        if hasattr(_openai_client, "responses"):
            resp = _openai_client.responses.create(
                model=OPENAI_MODEL,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            txt = (getattr(resp, "output_text", "") or "").strip()
            if txt:
                return txt
        chat_resp = _openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        choices = getattr(chat_resp, "choices", None) or []
        if choices and getattr(choices[0], "message", None):
            return (getattr(choices[0].message, "content", "") or "").strip()
        return ""

    return await asyncio.to_thread(_call)


def _is_rate_limit_or_ip_ban(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    markers = (
        "-1003",
        "418",
        "429",
        "too many requests",
        "ip(",
        "banned until",
        "ddos",
        "rate limit",
    )
    return any(m in msg for m in markers)


async def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=2.5),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            follow_redirects=True,
        )
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None


def _normalize_symbol(symbol: str) -> str:
    return symbol.split(":")[0].strip().upper() if symbol else ""


def _verify_board_key(x_board_key: Optional[str]) -> None:
    if BOARD_API_KEY and (x_board_key or "").strip() != BOARD_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


@dataclass
class Position:
    symbol: str
    side: str
    entry_price: float
    size: float
    sl_price: float
    tp_price: float
    strategy: str
    highest_price: float
    lowest_price: float
    timestamp: float
    initial_margin: float
    breakeven_activated: bool = False


class EnterpriseRiskManager:
    def __init__(
        self,
        start_capital: float = 6.0,
        target_goal: float = 100.0,
        base_risk_pct: float = 0.22,
        leverage: int = 15,
        max_concurrent_positions: int = 4,
        min_safe_notional: float = 6.0,
        min_balance_floor: float = 3.5,
    ) -> None:
        self.start_capital: float = float(
            os.getenv("DEFAULT_START_CAPITAL", str(start_capital))
        )
        self.target_goal: float = float(
            os.getenv("DEFAULT_TARGET_GOAL", str(target_goal))
        )
        self.target_reached: bool = False
        self.base_risk_pct: Decimal = Decimal(
            str(os.getenv("BASE_RISK_PCT", str(base_risk_pct)))
        )
        self.leverage: int = int(os.getenv("DEFAULT_LEVERAGE", str(leverage)))
        self.max_concurrent_positions: int = int(
            os.getenv("MAX_CONCURRENT_POSITIONS", str(max_concurrent_positions))
        )
        self.min_safe_notional: Decimal = Decimal(
            str(os.getenv("MIN_SAFE_NOTIONAL_USDT", str(min_safe_notional)))
        )
        self.min_balance_floor: Decimal = Decimal(
            str(os.getenv("MIN_BALANCE_FLOOR_USDT", str(min_balance_floor)))
        )
        self.consecutive_losses: int = 0
        self.daily_drawdown: float = 0.0
        self.total_fees_paid: float = 0.0
        self.net_realized_pnl: float = 0.0
        self.adaptive_vol_threshold: float = float(
            os.getenv("DEFAULT_VOL_THRESHOLD", "1.15")
        )
        self.side_loss_streak: Dict[str, int] = {"long": 0, "short": 0}
        self.side_cooldown_until: Dict[str, float] = {"long": 0.0, "short": 0.0}
        self.symbol_loss_streak: Dict[str, int] = {}
        self.symbol_cooldown_until: Dict[str, float] = {}
        self.last_regime_seen: str = "SCANNING"

    def get_tier_profile(self, equity: Optional[float] = None) -> Dict[str, Any]:
        ref = (
            float(equity)
            if (equity is not None and equity > 0)
            else self.start_capital
        )
        if ref <= 12.0 and self.target_goal <= 150.0:
            return {
                "tier_name": "MICRO_TO_100_STRICT ($6-$10 -> $100)",
                "risk_pct": Decimal("0.22"),
                "max_slots": min(self.max_concurrent_positions, 2),
                "floor": Decimal("3.50"),
                "min_notional": Decimal("6.00"),
            }
        if ref < 150.0 and self.target_goal <= 150.0:
            return {
                "tier_name": "GROWTH_TO_100_STRICT (-> $100)",
                "risk_pct": Decimal("0.20"),
                "max_slots": min(self.max_concurrent_positions, 3),
                "floor": Decimal("5.00"),
                "min_notional": Decimal("6.00"),
            }
        return {
            "tier_name": "SCALE_TO_1000_STRICT ($100 -> $1000)",
            "risk_pct": Decimal("0.16"),
            "max_slots": self.max_concurrent_positions,
            "floor": Decimal("65.00"),
            "min_notional": Decimal("12.00"),
        }

    def update_target(self, goal: float, start_cap: Optional[float] = None) -> None:
        if start_cap is not None and start_cap > 0:
            self.start_capital = float(start_cap)
        if goal is not None and goal > 0:
            self.target_goal = float(goal)
        self.target_reached = False
        if start_cap is not None and start_cap > 0:
            profile = self.get_tier_profile(self.start_capital)
            self.min_balance_floor = profile["floor"]

    def check_target_status(self, confirmed_equity: float) -> Tuple[bool, float]:
        if self.target_goal <= 0:
            return False, 0.0
        progress_pct = min(
            100.0, max(0.0, (confirmed_equity / self.target_goal) * 100.0)
        )
        if confirmed_equity >= self.target_goal:
            self.target_reached = True
            return True, 100.0
        self.target_reached = False
        return False, progress_pct

    def is_side_allowed(self, side: str) -> bool:
        return time.monotonic() >= self.side_cooldown_until.get(side, 0.0)

    def is_symbol_allowed(self, symbol: str) -> bool:
        sym = _normalize_symbol(symbol)
        return time.monotonic() >= self.symbol_cooldown_until.get(sym, 0.0)

    def learn_from_trade_outcome(
        self, net_pnl: float, fee_paid: float = 0.0, side: str = "long", symbol: str = ""
    ) -> None:
        sym = _normalize_symbol(symbol)
        self.total_fees_paid = round(self.total_fees_paid + max(0.0, fee_paid), 6)
        self.net_realized_pnl = round(self.net_realized_pnl + net_pnl, 6)
        if net_pnl < 0:
            self.consecutive_losses += 1
            self.daily_drawdown += abs(net_pnl)
            self.adaptive_vol_threshold = min(
                1.85, round(self.adaptive_vol_threshold + 0.07, 2)
            )
            if side in self.side_loss_streak:
                self.side_loss_streak[side] += 1
                if self.side_loss_streak[side] >= 2:
                    self.side_cooldown_until[side] = time.monotonic() + 210.0
            if sym:
                self.symbol_loss_streak[sym] = (
                    self.symbol_loss_streak.get(sym, 0) + 1
                )
                if self.symbol_loss_streak[sym] >= 2:
                    self.symbol_cooldown_until[sym] = time.monotonic() + 240.0
        else:
            self.consecutive_losses = 0
            if side in self.side_loss_streak:
                self.side_loss_streak[side] = 0
                self.side_cooldown_until[side] = 0.0
            if sym:
                self.symbol_loss_streak[sym] = 0
                self.symbol_cooldown_until[sym] = 0.0
            self.adaptive_vol_threshold = max(
                1.08, round(self.adaptive_vol_threshold - 0.04, 2)
            )

    def is_balance_above_floor(
        self, total_equity: Optional[float], free_usdt: Optional[float] = None
    ) -> bool:
        try:
            floor = float(self.min_balance_floor)
            if total_equity is not None and float(total_equity) <= floor:
                return False
            return True
        except Exception:
            return False

    def compute_allocated_margin(
        self,
        total_equity: Optional[float],
        free_usdt: Optional[float],
        active_positions_count: int = 0,
        quality_boost: Decimal = Decimal("1.15"),
    ) -> float:
        try:
            if total_equity is None or free_usdt is None or self.leverage <= 0:
                return 0.0
            equity_dec = Decimal(str(total_equity))
            free_dec = Decimal(str(free_usdt))
            if equity_dec <= self.min_balance_floor or free_dec <= Decimal("0.0"):
                return 0.0
            profile = self.get_tier_profile(total_equity)
            tier_risk_pct: Decimal = profile["risk_pct"]
            tier_slots: int = profile["max_slots"]
            tier_notional: Decimal = max(
                self.min_safe_notional, profile["min_notional"]
            )

            lev_dec = Decimal(str(self.leverage))
            min_required_margin = (tier_notional / lev_dec).quantize(
                Decimal("0.01"), rounding=ROUND_UP
            )
            if free_dec < min_required_margin or equity_dec < min_required_margin:
                return 0.0
            slots_remaining = max(1, tier_slots - active_positions_count)
            risk_multiplier = (
                Decimal("0.72") if self.consecutive_losses >= 2 else Decimal("1.0")
            )
            boost_clamped = min(Decimal("1.35"), max(Decimal("1.0"), quality_boost))
            calculated_margin = (
                equity_dec * tier_risk_pct * risk_multiplier * boost_clamped
            )
            final_margin = max(calculated_margin, min_required_margin)
            reserved_for_other_slots = min_required_margin * Decimal(
                str(max(0, slots_remaining - 1))
            )
            usable_free = max(Decimal("0.0"), free_dec - reserved_for_other_slots)
            max_allowed = usable_free * Decimal("0.88")
            allocated = min(final_margin, max_allowed)
            if allocated * lev_dec < tier_notional:
                if free_dec * lev_dec >= tier_notional:
                    allocated = min(free_dec * Decimal("0.90"), min_required_margin)
                else:
                    return 0.0
            return float(allocated.quantize(Decimal("0.01")))
        except Exception:
            return 0.0

    def evaluate_circuit_breaker(
        self,
        current_pnl_pct: float,
        total_equity: Optional[float] = None,
        free_usdt: Optional[float] = None,
    ) -> bool:
        try:
            if not self.is_balance_above_floor(total_equity, free_usdt):
                return True
            return False
        except Exception:
            return False


class EnterpriseSignalEngine:
    REQUIRED_FILTERS = 4
    TOTAL_FILTERS = 4

    @staticmethod
    def _calc_ema(values: List[float], period: int) -> float:
        n = len(values)
        if n == 0:
            return 0.0
        if n < period:
            return sum(values) / n
        k = 2.0 / (period + 1)
        ema = sum(values[:period]) / period
        for price in values[period:]:
            ema = (price * k) + (ema * (1.0 - k))
        return ema

    @staticmethod
    def _calc_vwap(rows: List[Tuple[float, float, float, float, float]]) -> float:
        cum_pv = 0.0
        cum_vol = 0.0
        for _, h, l, c, v in rows[-20:]:
            tp = (h + l + c) / 3.0
            cum_pv += tp * v
            cum_vol += v
        return (cum_pv / cum_vol) if cum_vol > 0 else rows[-1][3]

    @staticmethod
    def _build_5m_from_1m(ohlcv_1m: List[list]) -> List[list]:
        if not ohlcv_1m or len(ohlcv_1m) < 10:
            return []
        buckets: Dict[int, list] = {}
        for c in ohlcv_1m:
            if not c or len(c) < 6:
                continue
            ts_sec = int(c[0]) // 1000
            bucket_ts = (ts_sec // 300) * 300 * 1000
            o, h, l, cl, v = (
                float(c[1]),
                float(c[2]),
                float(c[3]),
                float(c[4]),
                float(c[5]),
            )
            if bucket_ts not in buckets:
                buckets[bucket_ts] = [bucket_ts, o, h, l, cl, v]
            else:
                b = buckets[bucket_ts]
                b[2] = max(b[2], h)
                b[3] = min(b[3], l)
                b[4] = cl
                b[5] += v
        return [buckets[k] for k in sorted(buckets.keys())]

    @staticmethod
    def _get_htf_bias(ohlcv_1m: List[list]) -> str:
        candles_5m = EnterpriseSignalEngine._build_5m_from_1m(ohlcv_1m)
        if len(candles_5m) < 6:
            return "NEUTRAL"
        closes_5m = [float(c[4]) for c in candles_5m]
        ema_fast = EnterpriseSignalEngine._calc_ema(closes_5m, 3)
        ema_slow = EnterpriseSignalEngine._calc_ema(closes_5m, 6)
        last_5m = closes_5m[-1]
        if ema_fast > ema_slow and last_5m >= ema_slow:
            return "BULLISH"
        if ema_fast < ema_slow and last_5m <= ema_slow:
            return "BEARISH"
        return "NEUTRAL"

    @staticmethod
    def process_market_data(ohlcv_1m: List[list]) -> dict:
        n = len(ohlcv_1m) if ohlcv_1m else 0
        if n < 20:
            return {}

        rows = [
            (float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5]))
            for c in ohlcv_1m
        ]
        closes_1m = [r[3] for r in rows]
        highs_1m = [r[1] for r in rows]
        lows_1m = [r[2] for r in rows]
        volumes_1m = [r[4] for r in rows]

        vwap = EnterpriseSignalEngine._calc_vwap(rows)
        ema_3 = EnterpriseSignalEngine._calc_ema(closes_1m, 3)
        ema_8 = EnterpriseSignalEngine._calc_ema(closes_1m, 8)
        ema_15 = EnterpriseSignalEngine._calc_ema(closes_1m, 15)

        tr_list = [
            max(
                highs_1m[i] - lows_1m[i],
                abs(highs_1m[i] - closes_1m[i - 1]),
                abs(lows_1m[i] - closes_1m[i - 1]),
            )
            for i in range(1, n)
        ]
        atr = (
            sum(tr_list[-10:]) / 10.0
            if len(tr_list) >= 10
            else max(highs_1m[-1] - lows_1m[-1], 1e-6)
        )
        baseline_atr = sum(tr_list[-20:-10]) / 10.0 if len(tr_list) >= 20 else atr
        atr_spike_ratio = atr / baseline_atr if baseline_atr > 0 else 1.0

        gains = 0.0
        losses = 0.0
        for i in range(-8, 0):
            diff = closes_1m[i] - closes_1m[i - 1]
            if diff > 0:
                gains += diff
            else:
                losses -= diff
        if losses == 0:
            rsi = 100.0
        else:
            rs = (gains / 8.0) / (losses / 8.0)
            rsi = 100.0 - (100.0 / (1.0 + rs))

        avg_vol = (
            sum(volumes_1m[-11:-1]) / 10.0
            if len(volumes_1m) >= 11
            else max(volumes_1m[-1], 1e-6)
        )
        vol_ratio = volumes_1m[-1] / avg_vol if avg_vol > 0 else 1.0

        last_open, last_high, last_low, last_close, _ = rows[-1]
        total_range = last_high - last_low
        if total_range > 0:
            upper_wick_ratio = (last_high - max(last_open, last_close)) / total_range
            lower_wick_ratio = (min(last_open, last_close) - last_low) / total_range
        else:
            upper_wick_ratio = 0.15
            lower_wick_ratio = 0.15

        htf_bias = EnterpriseSignalEngine._get_htf_bias(ohlcv_1m)

        if atr_spike_ratio > 3.2 or vol_ratio > 6.5:
            market_regime = "1M_SPIKE_GUARD"
        elif ema_3 > ema_8 > ema_15 and last_close >= vwap:
            market_regime = "1M_BULL_SCALP"
        elif ema_3 < ema_8 < ema_15 and last_close <= vwap:
            market_regime = "1M_BEAR_SCALP"
        else:
            market_regime = "1M_RANGE_SCALP"

        return {
            "atr": atr,
            "ema_3": ema_3,
            "ema_8": ema_8,
            "ema_15": ema_15,
            "vwap": vwap,
            "rsi": rsi,
            "vol_ratio": vol_ratio,
            "current_close": last_close,
            "upper_wick_ratio": upper_wick_ratio,
            "lower_wick_ratio": lower_wick_ratio,
            "market_regime": market_regime,
            "htf_bias": htf_bias,
        }

    @staticmethod
    def evaluate_with_reason(
        indicators: dict, sentiment: str, required_vol_ratio: float
    ) -> Tuple[str, str, float, str]:
        if not indicators:
            return "NONE", "NONE", 0.0, "waiting_1m_live_stream"

        regime = indicators.get("market_regime", "1M_RANGE_SCALP")
        htf_bias = indicators.get("htf_bias", "NEUTRAL")
        atr = indicators["atr"]
        if atr <= 0:
            return "NONE", "NONE", atr, "invalid_atr"
        if regime == "1M_SPIKE_GUARD":
            return "NONE", "NONE", atr, "1m_spike_guard_active"

        close_px = indicators["current_close"]
        vol_ratio = indicators["vol_ratio"]
        rsi = indicators["rsi"]
        vol_req = max(1.12, required_vol_ratio)

        l_f1_trend = bool(
            indicators["ema_3"] > indicators["ema_8"] > indicators["ema_15"]
            and htf_bias != "BEARISH"
        )
        l_f2_vwap = bool(close_px >= indicators["vwap"])
        l_f3_volume = bool(vol_ratio >= vol_req)
        l_f4_rsi_wick = bool(
            42.0 <= rsi <= 70.0
            and indicators["upper_wick_ratio"] < 0.35
            and sentiment != "BEARISH"
        )
        long_score = sum([l_f1_trend, l_f2_vwap, l_f3_volume, l_f4_rsi_wick])

        s_f1_trend = bool(
            indicators["ema_3"] < indicators["ema_8"] < indicators["ema_15"]
            and htf_bias != "BULLISH"
        )
        s_f2_vwap = bool(close_px <= indicators["vwap"])
        s_f3_volume = bool(vol_ratio >= vol_req)
        s_f4_rsi_wick = bool(
            30.0 <= rsi <= 58.0
            and indicators["lower_wick_ratio"] < 0.35
            and sentiment != "BULLISH"
        )
        short_score = sum([s_f1_trend, s_f2_vwap, s_f3_volume, s_f4_rsi_wick])

        req_f = EnterpriseSignalEngine.REQUIRED_FILTERS
        tot_f = EnterpriseSignalEngine.TOTAL_FILTERS

        if long_score >= req_f and sentiment != "BEARISH":
            boost_tag = (
                "FAST-BOOST"
                if htf_bias == "BULLISH" and vol_ratio >= vol_req * 1.15
                else "STRICT"
            )
            return (
                f"{boost_tag}-LONG ({long_score}/{tot_f})",
                "long",
                atr,
                f"long_strict filters={long_score}/{tot_f} htf={htf_bias} vol={vol_ratio:.2f} rsi={rsi:.1f}",
            )

        if short_score >= req_f and sentiment != "BULLISH":
            boost_tag = (
                "FAST-BOOST"
                if htf_bias == "BEARISH" and vol_ratio >= vol_req * 1.15
                else "STRICT"
            )
            return (
                f"{boost_tag}-SHORT ({short_score}/{tot_f})",
                "short",
                atr,
                f"short_strict filters={short_score}/{tot_f} htf={htf_bias} vol={vol_ratio:.2f} rsi={rsi:.1f}",
            )

        reason = (
            f"strict_4of4+htf({htf_bias}) | {regime} | L={long_score}/{tot_f} S={short_score}/{tot_f} "
            f"| vol={vol_ratio:.2f}/{vol_req:.2f} | rsi={rsi:.1f}"
        )
        return "NONE", "NONE", atr, reason

    @staticmethod
    def evaluate_signals(
        indicators: dict, sentiment: str, required_vol_ratio: float
    ) -> Tuple[str, str, float]:
        strat, side, atr, _ = EnterpriseSignalEngine.evaluate_with_reason(
            indicators, sentiment, required_vol_ratio
        )
        return strat, side, atr


class NewsSentimentAnalyzer:
    @staticmethod
    async def fetch_live_headlines(limit: int = 12) -> List[str]:
        feeds_env = os.getenv("CRYPTO_NEWS_RSS_URLS", "").strip()
        feeds = (
            [u.strip() for u in feeds_env.split(",") if u.strip()]
            if feeds_env
            else DEFAULT_NEWS_FEEDS
        )
        client = await get_http_client()
        headlines: List[str] = []

        for url in feeds:
            try:
                resp = await client.get(url)
                if resp.status_code != 200 or not resp.text:
                    continue
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item/title")[:6]:
                    title = (item.text or "").strip()
                    if title and title not in headlines:
                        headlines.append(title)
            except Exception as exc:
                logger.debug(f"News feed skip ({url}): {exc}")

        return headlines[:limit]

    @staticmethod
    async def analyze(headlines: Optional[List[str]] = None) -> Tuple[str, bool, str]:
        if not headlines:
            return "NEUTRAL", False, "No headlines available"

        joined = " | ".join(headlines[-12:])
        low = joined.lower()

        shock_terms = (
            "hack",
            "hacked",
            "exploit",
            "exploited",
            "solvency",
            "insolvent",
            "bankruptcy",
            "delist",
            "emergency halt",
            "flash crash",
            "market crash",
            "sec sues",
        )
        matched_shocks = [t for t in shock_terms if t in low]
        if matched_shocks:
            return (
                "BEARISH",
                True,
                f"Extreme shock detected ({', '.join(matched_shocks)})",
            )

        if _openai_client is not None:
            try:
                out = await _generate_llm_text(
                    "You are a concise crypto news sentiment classifier.",
                    "Analyze these latest crypto news headlines for short-term market impact. "
                    "Reply in strict format: SENTIMENT | SHORT_REASON\n"
                    "Where SENTIMENT is strictly BULLISH, BEARISH, or NEUTRAL.\n"
                    "Headlines: " + joined,
                )
                upper_out = out.upper()
                reason_part = out.split("|", 1)[1].strip() if "|" in out else out
                if "BULLISH" in upper_out:
                    return "BULLISH", False, reason_part[:120]
                if "BEARISH" in upper_out:
                    return "BEARISH", False, reason_part[:120]
                return "NEUTRAL", False, reason_part[:120]
            except Exception as exc:
                logger.warning(f"OpenAI sentiment fallback: {exc}")

        bull_words = (
            "etf",
            "approval",
            "approved",
            "inflow",
            "inflows",
            "surge",
            "surges",
            "rally",
            "rallies",
            "bull",
            "bullish",
            "upgrade",
            "adoption",
            "institutional",
            "partnership",
            "all-time high",
            "ath",
            "rate cut",
        )
        bear_words = (
            "outflow",
            "outflows",
            "drop",
            "drops",
            "dump",
            "plunge",
            "plunges",
            "fine",
            "lawsuit",
            "selloff",
            "sell-off",
            "bear",
            "bearish",
            "ban",
            "crackdown",
            "liquidation",
            "rate hike",
        )
        b_cnt = sum(1 for w in bull_words if w in low)
        s_cnt = sum(1 for w in bear_words if w in low)
        if b_cnt > s_cnt:
            return "BULLISH", False, f"Bullish signals ({b_cnt} vs {s_cnt})"
        if s_cnt > b_cnt:
            return "BEARISH", False, f"Bearish signals ({s_cnt} vs {b_cnt})"
        return "NEUTRAL", False, f"Balanced/Neutral ({b_cnt} vs {s_cnt})"


class EnterpriseAutonomousEngine:
    def __init__(
        self,
        exchange: Any,
        risk_manager: EnterpriseRiskManager,
        symbols: Optional[List[str]] = None,
        loop_interval_sec: float = 7.0,
    ) -> None:
        self.exchange = exchange
        self.risk_manager = risk_manager
        self.symbols = symbols or [
            s.strip()
            for s in os.getenv(
                "TRADING_SYMBOLS", "BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT"
            ).split(",")
            if s.strip()
        ]
        self.loop_interval_sec = max(
            5.0, float(os.getenv("LOOP_INTERVAL_SEC", str(loop_interval_sec)))
        )

        self.running: bool = os.getenv("AUTO_START_TRADING", "true").lower() == "true"
        self.allow_new_trades: bool = self.running
        self.positions: Dict[str, Position] = {}
        self.trade_history: List[dict] = []
        self.latest_headlines: List[str] = []
        self.last_news_fetch_ts: float = 0.0
        self.news_fetch_interval_sec: float = float(
            os.getenv("NEWS_FETCH_INTERVAL_SEC", "300")
        )
        self.extreme_news_shock: bool = False
        self.last_news_summary: str = "Initializing news analyzer"

        self.live_ohlcv: Dict[str, List[list]] = {}
        self.live_prices: Dict[str, float] = {}
        self.stream_connected: Dict[str, bool] = {s: False for s in self.symbols}
        self._initial_sync_done: bool = False
        self._last_balance_sync_ts: float = 0.0
        self._balance_sync_interval_sec: float = float(
            os.getenv("BALANCE_SYNC_INTERVAL_SEC", "180")
        )
        self._api_cooldown_until: float = 0.0
        self._rate_limit_streak: int = 0

        self.current_symbol: str = self.symbols[0] if self.symbols else "BTC/USDT"
        self.current_action: str = "Initializing Binance live WebSocket stream"
        self.last_reason: str = "Connecting to Binance live feed"
        self.last_sentiment: str = "NEUTRAL"
        self.last_trade_status: str = "No trade executed yet"
        self.equity: Optional[float] = None
        self.free_usdt: Optional[float] = None
        self.recent_logs: List[str] = []
        self.conversation_history: List[Dict[str, str]] = []

        self._trade_task: Optional[asyncio.Task] = None
        self._stream_tasks: List[asyncio.Task] = []
        self._lock = asyncio.Lock()

        self._load_persisted_state()

    def _has_real_credentials(self) -> bool:
        if not ALLOW_LIVE_ORDERS or self.exchange is None:
            return False
        api_key = getattr(self.exchange, "apiKey", "") or ""
        secret = getattr(self.exchange, "secret", "") or ""
        return bool(str(api_key).strip() and str(secret).strip())

    def _calc_gross_and_net_pnl(
        self, pos: Position, exit_price: float
    ) -> Tuple[float, float, float]:
        gross_pnl = (
            (exit_price - pos.entry_price) * pos.size
            if pos.side == "long"
            else (pos.entry_price - exit_price) * pos.size
        )
        open_notional = Decimal(str(pos.entry_price)) * Decimal(str(pos.size))
        close_notional = Decimal(str(exit_price)) * Decimal(str(pos.size))
        total_fee = float((open_notional + close_notional) * TAKER_FEE_RATE)
        net_pnl = gross_pnl - total_fee
        return round(gross_pnl, 6), round(total_fee, 6), round(net_pnl, 6)

    def _get_confirmed_equity(self) -> float:
        if self.equity is not None:
            return float(self.equity)
        return round(
            self.risk_manager.start_capital + self.risk_manager.net_realized_pnl, 6
        )

    def _trigger_api_cooldown(self, exc: Exception, base_sec: float = 60.0) -> float:
        self._rate_limit_streak = min(6, self._rate_limit_streak + 1)
        wait_sec = min(300.0, base_sec * (1.5 ** (self._rate_limit_streak - 1)))
        now = time.monotonic()
        self._api_cooldown_until = max(self._api_cooldown_until, now + wait_sec)
        logger.warning(
            f"Binance rate-limit/IP guard active for {wait_sec:.0f}s due to: {exc}"
        )
        return wait_sec

    def _clear_rate_limit_streak(self) -> None:
        self._rate_limit_streak = 0

    def _is_in_api_cooldown(self) -> bool:
        return time.monotonic() < self._api_cooldown_until

    def _append_log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {text}"
        self.current_action = text
        self.recent_logs.append(line)
        if len(self.recent_logs) > 12:
            self.recent_logs = self.recent_logs[-12:]
        logger.info(line)

    def _load_persisted_state(self) -> None:
        try:
            if os.path.exists(STATE_STORAGE_FILE):
                with open(STATE_STORAGE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.running = bool(data.get("running", self.running))
                self.allow_new_trades = bool(
                    data.get("allow_new_trades", self.running)
                )
                if "start_capital" in data and data["start_capital"]:
                    self.risk_manager.start_capital = float(data["start_capital"])
                if "target_goal" in data and data["target_goal"]:
                    self.risk_manager.target_goal = float(data["target_goal"])
                self.risk_manager.total_fees_paid = float(
                    data.get("total_fees_paid", 0.0)
                )
                self.risk_manager.net_realized_pnl = float(
                    data.get("net_realized_pnl", 0.0)
                )
                self.risk_manager.target_reached = bool(
                    data.get("target_reached", False)
                )
                raw_pos = data.get("positions", {})
                for sym, p in raw_pos.items():
                    self.positions[sym] = Position(**p)
                if self.positions:
                    self._append_log(
                        f"Restored {len(self.positions)} open trade(s) with saved TP/SL targets"
                    )
                self.last_trade_status = data.get(
                    "last_trade_status", self.last_trade_status
                )
                self.recent_logs = data.get("recent_logs", [])[-12:]
        except Exception as exc:
            logger.warning(f"Failed loading state: {exc}")

        try:
            if os.path.exists(HISTORY_STORAGE_FILE):
                with open(HISTORY_STORAGE_FILE, "r", encoding="utf-8") as f:
                    self.trade_history = json.load(f)[-200:]
        except Exception as exc:
            logger.warning(f"Failed loading trade history: {exc}")

    def persist_state(self) -> None:
        confirmed_eq = self._get_confirmed_equity()
        tier = self.risk_manager.get_tier_profile(confirmed_eq)
        reached, progress_pct = self.risk_manager.check_target_status(confirmed_eq)
        snapshot = {
            "updated_at": time.time(),
            "status": "RUNNING" if self.running else "STOPPED",
            "running": self.running,
            "allow_new_trades": self.allow_new_trades,
            "new_trades_status": "ON"
            if (self.running and self.allow_new_trades)
            else "OFF",
            "execution_mode": "LIVE_ORDERS" if self._has_real_credentials() else "PAPER_SIM_LIVE_FEED",
            "feed_mode": "BINANCE_LIVE_WEBSOCKET",
            "streams_connected": self.stream_connected,
            "live_prices": self.live_prices,
            "tier_profile": tier["tier_name"],
            "start_capital": self.risk_manager.start_capital,
            "target_goal": self.risk_manager.target_goal,
            "target_reached": reached,
            "target_progress_pct": round(progress_pct, 2),
            "total_fees_paid": self.risk_manager.total_fees_paid,
            "net_realized_pnl": self.risk_manager.net_realized_pnl,
            "leverage": self.risk_manager.leverage,
            "regime": self.risk_manager.last_regime_seen,
            "vol_threshold": self.risk_manager.adaptive_vol_threshold,
            "sentiment": self.last_sentiment,
            "extreme_news_shock": self.extreme_news_shock,
            "news_summary": self.last_news_summary,
            "latest_headlines": self.latest_headlines[:5],
            "current_symbol": self.current_symbol,
            "current_action": self.current_action,
            "last_reason": self.last_reason,
            "last_trade_status": self.last_trade_status,
            "equity": self.equity,
            "confirmed_equity": confirmed_eq,
            "free_usdt": self.free_usdt,
            "active_positions_count": len(self.positions),
            "positions": {k: asdict(v) for k, v in self.positions.items()},
            "recent_logs": self.recent_logs,
        }
        try:
            tmp = f"{STATE_STORAGE_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
            os.replace(tmp, STATE_STORAGE_FILE)
        except Exception as exc:
            logger.warning(f"Failed saving state: {exc}")

    def _record_trade_history(self, record: dict) -> None:
        self.trade_history.append(record)
        self.trade_history = self.trade_history[-200:]
        try:
            tmp = f"{HISTORY_STORAGE_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.trade_history, f, indent=2)
            os.replace(tmp, HISTORY_STORAGE_FILE)
        except Exception as exc:
            logger.warning(f"Failed saving trade history: {exc}")

    def _format_amount(self, symbol: str, raw_amount: float) -> float:
        if raw_amount <= 0:
            return 0.0
        if self.exchange is not None and hasattr(self.exchange, "amount_to_precision"):
            try:
                formatted = self.exchange.amount_to_precision(symbol, raw_amount)
                val = float(formatted)
                market = getattr(self.exchange, "markets", {}).get(symbol, {})
                min_amt = (market.get("limits", {}).get("amount", {}) or {}).get("min")
                if min_amt is not None and val < float(min_amt):
                    return 0.0
                return val
            except Exception:
                pass
        return round(raw_amount, 6)

    def _format_price(self, symbol: str, raw_price: float) -> float:
        if raw_price <= 0:
            return 0.0
        if self.exchange is not None and hasattr(self.exchange, "price_to_precision"):
            try:
                return float(self.exchange.price_to_precision(symbol, raw_price))
            except Exception:
                pass
        return round(raw_price, 6)

    async def _close_position_at_target(
        self, symbol: str, pos: Position, target_price: float, reason: str
    ) -> None:
        gross_pnl, fee_paid, net_pnl = self._calc_gross_and_net_pnl(pos, target_price)

        if self._has_real_credentials() and hasattr(self.exchange, "create_order"):
            close_side = "sell" if pos.side == "long" else "buy"
            try:
                await asyncio.wait_for(
                    self.exchange.create_order(
                        symbol,
                        "market",
                        close_side,
                        pos.size,
                        params={"reduceOnly": True},
                    ),
                    timeout=5.0,
                )
            except Exception as exc:
                if _is_rate_limit_or_ip_ban(exc):
                    self._trigger_api_cooldown(exc, base_sec=60.0)
                logger.warning(
                    f"Target close order warning on {symbol} ({reason}): {exc}"
                )

        self.positions.pop(symbol, None)
        self.risk_manager.learn_from_trade_outcome(
            net_pnl=net_pnl, fee_paid=fee_paid, side=pos.side, symbol=symbol
        )
        if not self._has_real_credentials():
            base_eq = self.equity if self.equity is not None else self.risk_manager.start_capital
            self.equity = round(max(0.0, base_eq + net_pnl), 6)
            base_free = self.free_usdt if self.free_usdt is not None else self.equity
            self.free_usdt = round(max(0.0, base_free + pos.initial_margin + net_pnl), 6)

        self.last_trade_status = (
            f"CLOSED {pos.side.upper()} {symbol} @ {target_price} | "
            f"Gross {gross_pnl:+.4f} - Fee {fee_paid:.4f} = Net {net_pnl:+.4f} ({reason})"
        )
        self._append_log(self.last_trade_status)
        self._record_trade_history(
            {
                "ts": time.time(),
                "event": "CLOSE",
                "symbol": symbol,
                "side": pos.side,
                "entry_price": pos.entry_price,
                "exit_price": target_price,
                "tp_target": pos.tp_price,
                "sl_target": pos.sl_price,
                "size": pos.size,
                "gross_pnl": gross_pnl,
                "fee_paid": fee_paid,
                "net_pnl": net_pnl,
                "pnl": net_pnl,
                "reason": reason,
                "strategy": pos.strategy,
            }
        )
        await self.refresh_balances(force=True)
        self.persist_state()

    def _merge_live_candle(self, symbol: str, incoming: List[list]) -> None:
        if not incoming:
            return
        buf = self.live_ohlcv.setdefault(symbol, [])
        for candle in incoming:
            if not candle or len(candle) < 6:
                continue
            ts = candle[0]
            if buf and buf[-1][0] == ts:
                buf[-1] = candle
            elif not buf or ts > buf[-1][0]:
                buf.append(candle)
        if len(buf) > 80:
            self.live_ohlcv[symbol] = buf[-80:]
        if buf:
            self.live_prices[symbol] = float(buf[-1][4])

    async def initial_one_time_load(self) -> None:
        if self._initial_sync_done:
            return
        if self._is_in_api_cooldown():
            rem = max(1.0, self._api_cooldown_until - time.monotonic())
            self._append_log(
                f"Rate-limit cooldown active ({rem:.0f}s left); skipping initial REST load"
            )
            return
        await self.refresh_balances(force=True)
        if self.exchange is not None and not self._is_in_api_cooldown():
            try:
                if hasattr(self.exchange, "load_markets") and not getattr(
                    self.exchange, "markets", None
                ):
                    await self.exchange.load_markets()
                for sym in self.symbols:
                    if self._is_in_api_cooldown():
                        break
                    if not self.live_ohlcv.get(sym):
                        candles = await self.exchange.fetch_ohlcv(
                            sym, timeframe="1m", limit=50
                        )
                        if candles:
                            self._merge_live_candle(sym, candles)
                        await asyncio.sleep(0.8)
                self._clear_rate_limit_streak()
                self._append_log(
                    "One-time initial history loaded; switching to continuous Binance live stream"
                )
            except Exception as exc:
                if _is_rate_limit_or_ip_ban(exc):
                    wait_sec = self._trigger_api_cooldown(exc, base_sec=75.0)
                    self._append_log(
                        f"Binance IP rate limit detected — pausing REST calls for {wait_sec:.0f}s (TP/SL intact)"
                    )
                else:
                    logger.warning(f"Initial one-time load warning: {exc}")
        self._initial_sync_done = True

    async def _symbol_live_stream_worker(self, symbol: str) -> None:
        sym_idx = self.symbols.index(symbol) if symbol in self.symbols else 0
        await asyncio.sleep(sym_idx * 1.5)

        while True:
            try:
                if self._is_in_api_cooldown():
                    self.stream_connected[symbol] = False
                    rem = max(2.0, self._api_cooldown_until - time.monotonic())
                    await asyncio.sleep(min(15.0, rem))
                    continue

                if self.exchange is None or not hasattr(self.exchange, "watch_ohlcv"):
                    await asyncio.sleep(8.0)
                    continue

                if hasattr(self.exchange, "load_markets") and not getattr(
                    self.exchange, "markets", None
                ):
                    await self.exchange.load_markets()

                if not self.live_ohlcv.get(symbol) and not self._is_in_api_cooldown():
                    seed = await self.exchange.fetch_ohlcv(
                        symbol, timeframe="1m", limit=50
                    )
                    if seed:
                        self._merge_live_candle(symbol, seed)

                while True:
                    if self._is_in_api_cooldown():
                        self.stream_connected[symbol] = False
                        break
                    updates = await self.exchange.watch_ohlcv(
                        symbol, timeframe="1m", limit=50
                    )
                    self._clear_rate_limit_streak()
                    if not self.stream_connected.get(symbol):
                        self.stream_connected[symbol] = True
                        self._append_log(f"LIVE STREAM CONNECTED: {symbol}")
                    if updates:
                        self._merge_live_candle(symbol, updates)
            except asyncio.CancelledError:
                self.stream_connected[symbol] = False
                break
            except Exception as exc:
                self.stream_connected[symbol] = False
                if _is_rate_limit_or_ip_ban(exc):
                    wait_sec = self._trigger_api_cooldown(exc, base_sec=75.0)
                    logger.warning(
                        f"Live stream disconnect on {symbol} (rate limit/IP ban, backing off {wait_sec:.0f}s) — keeping TP/SL targets intact"
                    )
                    await asyncio.sleep(min(30.0, wait_sec))
                else:
                    logger.warning(
                        f"Live stream disconnect on {symbol}: {exc} — keeping TP/SL targets intact"
                    )
                    await asyncio.sleep(8.0)

    async def update_news_sentiment(
        self, custom_headlines: Optional[List[str]] = None, force: bool = False
    ) -> Tuple[str, bool]:
        now = time.monotonic()
        if custom_headlines:
            self.latest_headlines = [
                str(h).strip() for h in custom_headlines if str(h).strip()
            ][:12]
            self.last_news_fetch_ts = now
        elif force or (now - self.last_news_fetch_ts) >= self.news_fetch_interval_sec:
            fetched = await NewsSentimentAnalyzer.fetch_live_headlines(limit=12)
            if fetched:
                self.latest_headlines = fetched
            self.last_news_fetch_ts = now
        else:
            return self.last_sentiment, self.extreme_news_shock

        sentiment, shock, summary = await NewsSentimentAnalyzer.analyze(
            self.latest_headlines
        )
        self.last_sentiment = sentiment
        self.extreme_news_shock = shock
        self.last_news_summary = summary
        self._append_log(f"News [{sentiment}]: {summary}")
        return sentiment, shock

    async def refresh_balances(self, force: bool = False) -> None:
        locked_margin = sum(
            max(0.0, float(p.initial_margin)) for p in self.positions.values()
        )
        if not self._has_real_credentials() or not hasattr(
            self.exchange, "fetch_balance"
        ):
            if self.equity is None:
                self.equity = round(
                    self.risk_manager.start_capital + self.risk_manager.net_realized_pnl,
                    6,
                )
            if self.free_usdt is None:
                self.free_usdt = round(max(0.0, self.equity - locked_margin), 6)
            return

        if self._is_in_api_cooldown():
            return

        now = time.monotonic()
        if (
            not force
            and self.equity is not None
            and (now - self._last_balance_sync_ts) < self._balance_sync_interval_sec
        ):
            return

        try:
            bal = await self.exchange.fetch_balance()
            usdt_info = bal.get("USDT") if isinstance(bal, dict) else None
            total_val = (
                usdt_info.get("total") if isinstance(usdt_info, dict) else None
            )
            free_val = usdt_info.get("free") if isinstance(usdt_info, dict) else None

            if isinstance(bal.get("info"), dict):
                assets = bal["info"].get("assets")
                if isinstance(assets, list):
                    for a in assets:
                        if str(a.get("asset", "")).upper() == "USDT":
                            wb = a.get("walletBalance")
                            upnl = a.get("unrealizedProfit")
                            ab = a.get("availableBalance")
                            if wb is not None:
                                total_val = float(wb) + float(upnl or 0.0)
                            if ab is not None:
                                free_val = float(ab)
                            break

            if total_val is not None:
                self.equity = float(total_val)
            if free_val is not None:
                self.free_usdt = float(free_val)
            self._last_balance_sync_ts = now
            self._clear_rate_limit_streak()
        except Exception as exc:
            self._last_balance_sync_ts = now
            if _is_rate_limit_or_ip_ban(exc):
                self._trigger_api_cooldown(exc, base_sec=75.0)
            logger.warning(f"Balance fetch error: {exc}")

    async def monitor_and_manage_positions(
        self, symbol: str, current_price: float
    ) -> None:
        pos = self.positions.get(symbol)
        if not pos or current_price <= 0:
            return

        pos.highest_price = max(pos.highest_price, current_price)
        pos.lowest_price = min(pos.lowest_price, current_price)

        if pos.side == "long":
            move_up = current_price - pos.entry_price
            tp_span = max(pos.tp_price - pos.entry_price, 1e-6)
            if not pos.breakeven_activated and move_up >= tp_span * 0.45:
                be_sl = self._format_price(symbol, pos.entry_price * 1.0005)
                if be_sl > pos.sl_price:
                    pos.sl_price = be_sl
                    pos.breakeven_activated = True
            if pos.breakeven_activated and move_up >= tp_span * 0.70:
                trail_sl = self._format_price(
                    symbol, pos.entry_price + (move_up * 0.50)
                )
                if trail_sl > pos.sl_price:
                    pos.sl_price = trail_sl

            if current_price >= pos.tp_price:
                await self._close_position_at_target(
                    symbol, pos, pos.tp_price, "TAKE_PROFIT_TARGET"
                )
            elif current_price <= pos.sl_price:
                reason = (
                    "TRAILING_BREAKEVEN_LOCK"
                    if pos.breakeven_activated
                    else "STOP_LOSS_TARGET"
                )
                await self._close_position_at_target(
                    symbol, pos, pos.sl_price, reason
                )
        else:
            move_down = pos.entry_price - current_price
            tp_span = max(pos.entry_price - pos.tp_price, 1e-6)
            if not pos.breakeven_activated and move_down >= tp_span * 0.45:
                be_sl = self._format_price(symbol, pos.entry_price * 0.9995)
                if be_sl < pos.sl_price:
                    pos.sl_price = be_sl
                    pos.breakeven_activated = True
            if pos.breakeven_activated and move_down >= tp_span * 0.70:
                trail_sl = self._format_price(
                    symbol, pos.entry_price - (move_down * 0.50)
                )
                if trail_sl < pos.sl_price:
                    pos.sl_price = trail_sl

            if current_price <= pos.tp_price:
                await self._close_position_at_target(
                    symbol, pos, pos.tp_price, "TAKE_PROFIT_TARGET"
                )
            elif current_price >= pos.sl_price:
                reason = (
                    "TRAILING_BREAKEVEN_LOCK"
                    if pos.breakeven_activated
                    else "STOP_LOSS_TARGET"
                )
                await self._close_position_at_target(
                    symbol, pos, pos.sl_price, reason
                )

    async def open_position_from_signal(
        self, symbol: str, side: str, strategy: str, price: float, atr: float
    ) -> bool:
        if not self.running or not self.allow_new_trades:
            self.last_reason = "new_trades_stopped"
            return False
        if self._is_in_api_cooldown():
            self.last_reason = "api_rate_limit_cooldown"
            return False
        if symbol in self.positions:
            return False
        tier = self.risk_manager.get_tier_profile(self._get_confirmed_equity())
        max_slots = int(tier["max_slots"])
        if len(self.positions) >= max_slots:
            self.last_reason = (
                f"max_positions_reached ({len(self.positions)}/{max_slots})"
            )
            return False
        if not self.risk_manager.is_side_allowed(
            side
        ) or not self.risk_manager.is_symbol_allowed(symbol):
            self.last_reason = f"cooldown_active ({symbol} / {side})"
            return False

        eq = self._get_confirmed_equity()
        free = self.free_usdt if self.free_usdt is not None else eq

        boost = Decimal("1.22") if "FAST-BOOST" in strategy else Decimal("1.12")
        margin = self.risk_manager.compute_allocated_margin(
            total_equity=eq,
            free_usdt=free,
            active_positions_count=len(self.positions),
            quality_boost=boost,
        )
        if margin <= 0:
            self.last_reason = f"insufficient_margin (eq={eq:.2f}, free={free:.2f})"
            return False

        tier_notional = max(
            float(self.risk_manager.min_safe_notional),
            float(tier["min_notional"]),
        )
        notional = max(
            tier_notional,
            margin * self.risk_manager.leverage,
        )
        size = self._format_amount(symbol, notional / price if price > 0 else 0.0)
        if size <= 0:
            self.last_reason = f"invalid_or_below_min_amount ({symbol})"
            return False

        sl_dist = max(atr * 1.15, price * 0.0042)
        tp_dist = max(atr * 2.50, price * 0.0095)

        if side == "long":
            sl_price = self._format_price(symbol, price - sl_dist)
            tp_price = self._format_price(symbol, price + tp_dist)
            order_side = "buy"
        else:
            sl_price = self._format_price(symbol, price + sl_dist)
            tp_price = self._format_price(symbol, price - tp_dist)
            order_side = "sell"

        if self._has_real_credentials() and hasattr(self.exchange, "create_order"):
            try:
                if hasattr(self.exchange, "set_leverage"):
                    try:
                        await self.exchange.set_leverage(
                            self.risk_manager.leverage, symbol
                        )
                    except Exception:
                        pass
                await self.exchange.create_order(symbol, "market", order_side, size)
                self._clear_rate_limit_streak()
            except Exception as exc:
                if _is_rate_limit_or_ip_ban(exc):
                    self._trigger_api_cooldown(exc, base_sec=75.0)
                self.last_reason = f"order_failed: {exc}"
                self._append_log(f"Order error on {symbol}: {exc}")
                self.persist_state()
                return False

        pos = Position(
            symbol=symbol,
            side=side,
            entry_price=price,
            size=size,
            sl_price=sl_price,
            tp_price=tp_price,
            strategy=strategy,
            highest_price=price,
            lowest_price=price,
            timestamp=time.time(),
            initial_margin=margin,
            breakeven_activated=False,
        )
        self.positions[symbol] = pos
        if self.free_usdt is not None:
            self.free_usdt = round(max(0.0, self.free_usdt - margin), 6)

        mode_tag = "LIVE" if self._has_real_credentials() else "SIM"
        self.last_trade_status = (
            f"[{mode_tag}] OPEN {side.upper()} {symbol} @ {price} | Target TP {tp_price} | SL {sl_price}"
        )
        self._append_log(self.last_trade_status)
        self._record_trade_history(
            {
                "ts": time.time(),
                "event": "OPEN",
                "mode": mode_tag,
                "symbol": symbol,
                "side": side,
                "entry_price": price,
                "size": size,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "margin": margin,
                "strategy": strategy,
            }
        )
        await self.refresh_balances(force=True)
        self.persist_state()
        return True

    async def run_scan_cycle(self, headlines: Optional[List[str]] = None) -> None:
        async with self._lock:
            if not self.running:
                self.current_action = "STOPPED"
                self.persist_state()
                return

            if not self._initial_sync_done:
                await self.initial_one_time_load()

            await self.refresh_balances(force=False)

            if self._is_in_api_cooldown():
                rem = max(1.0, self._api_cooldown_until - time.monotonic())
                for sym in self.symbols:
                    if sym in self.positions and self.live_prices.get(sym):
                        await self.monitor_and_manage_positions(
                            sym, self.live_prices[sym]
                        )
                self.current_action = (
                    f"IP Rate-Limit Cooldown ({rem:.0f}s left) — TP/SL targets protected"
                )
                self.last_reason = "binance_ip_cooldown_active"
                self.persist_state()
                return

            if not self.allow_new_trades:
                for sym in self.symbols:
                    if sym in self.positions:
                        ohlcv = self.live_ohlcv.get(sym)
                        if ohlcv:
                            indicators = EnterpriseSignalEngine.process_market_data(
                                ohlcv
                            )
                            if indicators:
                                self.risk_manager.last_regime_seen = indicators[
                                    "market_regime"
                                ]
                                await self.monitor_and_manage_positions(
                                    sym, indicators["current_close"]
                                )
                self.current_action = (
                    f"NEW TRADES OFF — {len(self.positions)} trade(s) waiting for TP/SL target"
                )
                self.last_reason = "new_trades_stopped_waiting_target"
                self.persist_state()
                return

            eq = self._get_confirmed_equity()
            free = self.free_usdt if self.free_usdt is not None else eq

            reached, _ = self.risk_manager.check_target_status(eq)
            if reached:
                self.allow_new_trades = False
                self.last_trade_status = (
                    f"TARGET CONFIRMED (${eq:.2f} >= ${self.risk_manager.target_goal:.2f}) — "
                    f"Net PnL ${self.risk_manager.net_realized_pnl:+.2f}, Fees ${self.risk_manager.total_fees_paid:.4f}"
                )
                self._append_log(self.last_trade_status)
                self.persist_state()
                return

            pnl_pct = (
                (
                    (eq - self.risk_manager.start_capital)
                    / self.risk_manager.start_capital
                )
                * 100.0
                if self.risk_manager.start_capital > 0
                else 0.0
            )
            if self.risk_manager.evaluate_circuit_breaker(pnl_pct, eq, free):
                self.allow_new_trades = False
                floor_val = float(self.risk_manager.min_balance_floor)
                self.last_trade_status = (
                    f"CIRCUIT BREAKER (${eq:.2f} <= ${floor_val:.2f}) — New trades OFF"
                )
                self._append_log(self.last_trade_status)
                self.persist_state()
                return

            sentiment, extreme_shock = await self.update_news_sentiment(
                custom_headlines=headlines
            )

            active_streams = sum(1 for v in self.stream_connected.values() if v)
            mode_lbl = "LIVE" if self._has_real_credentials() else "SIM"
            self.current_action = (
                f"[{mode_lbl}] Binance Live Stream ({active_streams}/{len(self.symbols)} active) | {sentiment}"
            )

            for sym in self.symbols:
                if not self.running:
                    break
                self.current_symbol = sym

                ohlcv = self.live_ohlcv.get(sym)
                if not ohlcv:
                    self.last_reason = f"{sym}: waiting_live_stream"
                    continue

                indicators = EnterpriseSignalEngine.process_market_data(ohlcv)
                if not indicators:
                    self.last_reason = f"{sym}: insufficient_candles"
                    continue

                last_px = indicators["current_close"]
                self.risk_manager.last_regime_seen = indicators["market_regime"]
                await self.monitor_and_manage_positions(sym, last_px)

                eq_now = self._get_confirmed_equity()
                reached_now, _ = self.risk_manager.check_target_status(eq_now)
                if reached_now:
                    self.allow_new_trades = False
                    self.last_trade_status = (
                        f"TARGET CONFIRMED (${eq_now:.2f} >= ${self.risk_manager.target_goal:.2f}) — "
                        f"Net PnL ${self.risk_manager.net_realized_pnl:+.2f}, Fees ${self.risk_manager.total_fees_paid:.4f}"
                    )
                    self._append_log(self.last_trade_status)
                    break

                if not self.allow_new_trades:
                    self.last_reason = f"{sym}: new_trades_stopped"
                    continue

                if extreme_shock:
                    self.last_reason = f"{sym}: blocked_extreme_news_shock"
                    continue

                strategy, side, atr, reason = (
                    EnterpriseSignalEngine.evaluate_with_reason(
                        indicators=indicators,
                        sentiment=sentiment,
                        required_vol_ratio=self.risk_manager.adaptive_vol_threshold,
                    )
                )
                self.last_reason = f"{sym}: {reason}"

                if side in ("long", "short"):
                    await self.open_position_from_signal(
                        symbol=sym,
                        side=side,
                        strategy=strategy,
                        price=last_px,
                        atr=atr,
                    )

            self.persist_state()

    async def _trading_loop(self) -> None:
        await self.initial_one_time_load()
        while True:
            try:
                if not self.running:
                    await asyncio.sleep(3.0)
                    continue
                await self.run_scan_cycle()
                await asyncio.sleep(self.loop_interval_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if _is_rate_limit_or_ip_ban(exc):
                    self._trigger_api_cooldown(exc, base_sec=75.0)
                self._append_log(
                    f"Loop warning ({exc}) — keeping trades on TP/SL target"
                )
                self.persist_state()
                await asyncio.sleep(8.0)

    def start_background_tasks(self) -> None:
        if not self._stream_tasks:
            for sym in self.symbols:
                task = asyncio.create_task(self._symbol_live_stream_worker(sym))
                self._stream_tasks.append(task)
        if self._trade_task is None or self._trade_task.done():
            self._trade_task = asyncio.create_task(self._trading_loop())

    async def stop_background_tasks(self) -> None:
        all_tasks = list(self._stream_tasks)
        if self._trade_task:
            all_tasks.append(self._trade_task)
        for t in all_tasks:
            if not t.done():
                t.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        self._stream_tasks.clear()

    async def start_engine(
        self, start_cap: Optional[float] = None, goal: Optional[float] = None
    ) -> str:
        self.risk_manager.update_target(
            goal=goal if goal is not None and goal > 0 else self.risk_manager.target_goal,
            start_cap=start_cap if start_cap is not None and start_cap > 0 else None,
        )
        if not self._has_real_credentials():
            locked_margin = sum(
                max(0.0, float(p.initial_margin)) for p in self.positions.values()
            )
            self.equity = round(
                self.risk_manager.start_capital + self.risk_manager.net_realized_pnl,
                6,
            )
            self.free_usdt = round(max(0.0, self.equity - locked_margin), 6)
        self.running = True
        self.allow_new_trades = True
        self.start_background_tasks()
        tier = self.risk_manager.get_tier_profile(self._get_confirmed_equity())
        self._append_log(
            f"STARTED [{tier['tier_name']}] -> Start: ${self.risk_manager.start_capital:.2f}, Goal: ${self.risk_manager.target_goal:.2f}"
        )
        self.persist_state()
        asyncio.create_task(self.run_scan_cycle())
        return (
            f"RUNNING ({tier['tier_name']}) | Start: ${self.risk_manager.start_capital:.2f} -> "
            f"Goal: ${self.risk_manager.target_goal:.2f}"
        )

    async def stop_new_trades(self) -> str:
        self.allow_new_trades = False
        self.last_trade_status = (
            f"NEW TRADES OFF ({len(self.positions)} trade(s) kept until TP/SL target)"
        )
        self._append_log(self.last_trade_status)
        self.persist_state()
        return self.last_trade_status

    async def full_shutdown_all(self, reason: str = "FULL_STOP_KEEP_TARGETS") -> str:
        self.allow_new_trades = False
        self.running = False
        self.persist_state()
        await self.stop_background_tasks()
        self.last_trade_status = (
            f"STOPPED ({reason}) | {len(self.positions)} trade(s) saved with TP/SL targets"
        )
        self._append_log(self.last_trade_status)
        self.persist_state()
        return self.last_trade_status

    def _build_detail_report(self) -> str:
        confirmed_eq = self._get_confirmed_equity()
        tier = self.risk_manager.get_tier_profile(confirmed_eq)
        reached, prog = self.risk_manager.check_target_status(confirmed_eq)
        free_str = f"${self.free_usdt:.2f}" if self.free_usdt is not None else "N/A"
        mode_str = "LIVE_ORDERS" if self._has_real_credentials() else "SIM_MODE"
        pos_list = (
            ", ".join(
                f"{p.symbol} {p.side.upper()} entry={p.entry_price} TP={p.tp_price} SL={p.sl_price}"
                for p in self.positions.values()
            )
            or "Koi khuli trade nahi"
        )
        return (
            f"Mode: {mode_str} | Status: {'RUNNING' if self.running else 'STOPPED'} | New Trades: {'ON' if (self.running and self.allow_new_trades) else 'OFF'}. "
            f"Tier: {tier['tier_name']} | Start: ${self.risk_manager.start_capital:.2f} -> Goal: ${self.risk_manager.target_goal:.2f} "
            f"(Confirmed Equity: ${confirmed_eq:.2f}, Progress: {prog:.1f}%, Target Complete: {'YES' if reached else 'NO'}). "
            f"Net Realized PnL: ${self.risk_manager.net_realized_pnl:+.4f}, Total Fees Deducted: ${self.risk_manager.total_fees_paid:.4f}, Free USDT: {free_str}. "
            f"Regime: {self.risk_manager.last_regime_seen}, Sentiment: {self.last_sentiment} ({self.last_news_summary}). "
            f"Open Trades: {pos_list}. "
            f"Last Action: {self.current_action} | Reason: {self.last_reason} | Last Trade: {self.last_trade_status}."
        )

    async def handle_user_command_and_talk(self, message: str) -> str:
        text = (message or "").strip()
        if not text:
            return "Koi message ya command nahi mila. Batayein kya detail chahiye ya kya karna hai?"

        low = text.lower()
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]

        action_note: Optional[str] = None
        if re.search(r"\b(stop all|shutdown|full stop|khatam)\b", low) or "band kar" in low:
            action_note = await self.full_shutdown_all("USER_CHAT_COMMAND")
        elif re.search(r"\b(stop|pause)\b", low) and "mat" not in low:
            action_note = await self.stop_new_trades()
        elif re.search(r"\b(start|run|target|goal)\b", low) or any(
            k in low for k in ("shuru", "chalu", "1000")
        ):
            cap = nums[0] if len(nums) >= 1 else None
            goal = (
                nums[1]
                if len(nums) >= 2
                else (1000.0 if "1000" in low else (100.0 if "100" in low else None))
            )
            action_note = await self.start_engine(start_cap=cap, goal=goal)

        detail_snapshot = self._build_detail_report()

        if _openai_client is not None:
            try:
                system_prompt = (
                    "You are the friendly, clear voice & chat assistant inside Bilal's Enterprise Trading Bot. "
                    "Reply in the same language/style the user uses (Roman Urdu, Hindi, Urdu, or English). "
                    "Explain clearly what is happening right now, net profit after fees, total fees deducted, "
                    "confirmed equity vs target ($6->$100 or $100->$1000), whether target is actually complete or not, "
                    "open positions with TP/SL targets, and any action taken. "
                    "Keep it natural, accurate, and easy to listen to when spoken aloud."
                )
                context_msg = (
                    f"LIVE BOT DATA: {detail_snapshot}\n"
                    f"ACTION TAKEN: {action_note or 'None'}\n"
                    f"USER SAYS: {text}"
                )
                reply = await _generate_llm_text(system_prompt, context_msg)
                if reply:
                    self.conversation_history.append({"user": text, "assistant": reply})
                    self.conversation_history = self.conversation_history[-10:]
                    return reply
            except Exception as exc:
                logger.warning(f"Chat LLM fallback: {exc}")

        fallback = f"{action_note + ' | ' if action_note else ''}{detail_snapshot}"
        self.conversation_history.append({"user": text, "assistant": fallback})
        self.conversation_history = self.conversation_history[-10:]
        return fallback

    def synthesize_voice_reply(self, text: str) -> Tuple[Optional[str], str]:
        if _openai_client is None or not text.strip():
            return None, "audio/mpeg"
        try:
            speech = _openai_client.audio.speech.create(
                model=OPENAI_TTS_MODEL,
                voice=OPENAI_TTS_VOICE,
                input=text[:1500],
            )
            audio_bytes = speech.read() if hasattr(speech, "read") else bytes(speech)
            if audio_bytes:
                return base64.b64encode(audio_bytes).decode("utf-8"), "audio/mpeg"
        except Exception as exc:
            logger.warning(f"Voice TTS synthesis warning: {exc}")
        return None, "audio/mpeg"

    async def transcribe_voice_audio(
        self, audio_bytes: bytes, filename: str = "voice.webm"
    ) -> str:
        if _openai_client is None:
            raise RuntimeError("OPENAI_API_KEY is required for voice transcription.")
        bio = io.BytesIO(audio_bytes)
        bio.name = filename or "voice.webm"
        transcript = await asyncio.to_thread(
            _openai_client.audio.transcriptions.create,
            model=OPENAI_TRANSCRIBE_MODEL,
            file=bio,
        )
        return (getattr(transcript, "text", "") or "").strip()


def build_exchange_from_env() -> Optional[Any]:
    exchange_id = os.getenv("EXCHANGE_ID", "binanceusdm").strip().lower()
    api_key = (
        os.getenv("EXCHANGE_API_KEY")
        or os.getenv("BINANCE_API_KEY")
        or os.getenv("API_KEY")
        or ""
    ).strip()
    secret = (
        os.getenv("EXCHANGE_SECRET")
        or os.getenv("BINANCE_SECRET_KEY")
        or os.getenv("BINANCE_API_SECRET")
        or os.getenv("API_SECRET")
        or ""
    ).strip()
    if not hasattr(ccxt_pro, exchange_id):
        logger.warning(
            f"Exchange '{exchange_id}' not found in ccxt.pro; running in scan mode."
        )
        return None
    ex_cls = getattr(ccxt_pro, exchange_id)
    params: Dict[str, Any] = {"enableRateLimit": True}
    if api_key:
        params["apiKey"] = api_key
    if secret:
        params["secret"] = secret
    if os.getenv("EXCHANGE_SANDBOX", "false").lower() == "true":
        params["sandboxMode"] = True
    return ex_cls(params)


risk_manager = EnterpriseRiskManager()
exchange_client = build_exchange_from_env()
engine = EnterpriseAutonomousEngine(
    exchange=exchange_client,
    risk_manager=risk_manager,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_background_tasks()
    try:
        yield
    finally:
        engine.persist_state()
        await engine.stop_background_tasks()
        if exchange_client is not None and hasattr(exchange_client, "close"):
            try:
                await exchange_client.close()
            except Exception:
                pass
        await close_http_client()


app = FastAPI(title="Enterprise Trading Board", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/manifest.json")
async def pwa_manifest():
    return JSONResponse(
        {
            "name": "Enterprise AI Trading Board",
            "short_name": "TradingBoard",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0b0e11",
            "theme_color": "#0b0e11",
            "icons": [],
        }
    )


@app.get("/health")
async def health_check():
    confirmed_eq = engine._get_confirmed_equity()
    reached, _ = risk_manager.check_target_status(confirmed_eq)
    return {
        "ok": True,
        "service": "trading-bot",
        "status": "RUNNING" if engine.running else "STOPPED",
        "execution_mode": "LIVE_ORDERS" if engine._has_real_credentials() else "PAPER_SIM_LIVE_FEED",
        "feed_mode": "BINANCE_LIVE_WEBSOCKET",
        "new_trades_allowed": bool(engine.running and engine.allow_new_trades),
        "active_positions": len(engine.positions),
        "confirmed_equity": confirmed_eq,
        "target_goal": risk_manager.target_goal,
        "target_reached": reached,
        "net_realized_pnl": risk_manager.net_realized_pnl,
        "total_fees_paid": risk_manager.total_fees_paid,
        "regime": engine.risk_manager.last_regime_seen,
        "sentiment": engine.last_sentiment,
    }


@app.api_route("/status", methods=["GET", "POST"])
@app.api_route("/api/status", methods=["GET", "POST"])
async def get_status(x_board_key: Optional[str] = Header(default=None)):
    _verify_board_key(x_board_key)
    engine.persist_state()
    confirmed_eq = engine._get_confirmed_equity()
    tier = risk_manager.get_tier_profile(confirmed_eq)
    reached, prog = risk_manager.check_target_status(confirmed_eq)
    return JSONResponse(
        {
            "ok": True,
            "status": "RUNNING" if engine.running else "STOPPED",
            "execution_mode": "LIVE_ORDERS" if engine._has_real_credentials() else "PAPER_SIM_LIVE_FEED",
            "feed_mode": "BINANCE_LIVE_WEBSOCKET",
            "streams_connected": engine.stream_connected,
            "live_prices": engine.live_prices,
            "tier_profile": tier["tier_name"],
            "new_trades_status": "ON"
            if (engine.running and engine.allow_new_trades)
            else "OFF",
            "start_capital": risk_manager.start_capital,
            "target_goal": risk_manager.target_goal,
            "target_reached": reached,
            "target_progress_pct": round(prog, 2),
            "total_fees_paid": risk_manager.total_fees_paid,
            "net_realized_pnl": risk_manager.net_realized_pnl,
            "equity": engine.equity,
            "confirmed_equity": confirmed_eq,
            "free_usdt": engine.free_usdt,
            "active_positions": len(engine.positions),
            "positions": {k: asdict(v) for k, v in engine.positions.items()},
            "regime": risk_manager.last_regime_seen,
            "vol_threshold": risk_manager.adaptive_vol_threshold,
            "sentiment": engine.last_sentiment,
            "extreme_news_shock": engine.extreme_news_shock,
            "news_summary": engine.last_news_summary,
            "latest_headlines": engine.latest_headlines[:5],
            "current_action": engine.current_action,
            "last_reason": engine.last_reason,
            "last_trade_status": engine.last_trade_status,
            "recent_logs": engine.recent_logs[-8:],
        }
    )


@app.api_route("/api/start", methods=["GET", "POST"])
async def api_start_board(
    request: Request, x_board_key: Optional[str] = Header(default=None)
):
    _verify_board_key(x_board_key)
    start_cap: Optional[float] = None
    goal: Optional[float] = None
    try:
        if request.method == "POST":
            body = await request.json()
            if isinstance(body, dict):
                raw_cap = (
                    body.get("start_capital")
                    or body.get("startCapital")
                    or body.get("capital")
                )
                raw_goal = (
                    body.get("target_goal")
                    or body.get("targetGoal")
                    or body.get("goal")
                )
                if raw_cap is not None and float(raw_cap) > 0:
                    start_cap = float(raw_cap)
                if raw_goal is not None and float(raw_goal) > 0:
                    goal = float(raw_goal)
                raw_text = (
                    body.get("text")
                    or body.get("message")
                    or body.get("command")
                    or ""
                )
                if raw_text and (start_cap is None or goal is None):
                    nums = [
                        float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(raw_text))
                    ]
                    if start_cap is None and len(nums) >= 1 and nums[0] > 0:
                        start_cap = nums[0]
                    if goal is None and len(nums) >= 2 and nums[1] > 0:
                        goal = nums[1]
    except Exception:
        pass

    reply_text = await engine.start_engine(start_cap=start_cap, goal=goal)
    return JSONResponse(
        {
            "ok": True,
            "status": "RUNNING",
            "new_trades_status": "ON",
            "start_capital": risk_manager.start_capital,
            "target_goal": risk_manager.target_goal,
            "reply": reply_text,
        }
    )


@app.api_route("/api/stop", methods=["GET", "POST"])
async def api_stop_board(
    request: Request, x_board_key: Optional[str] = Header(default=None)
):
    _verify_board_key(x_board_key)
    kill_all = False
    try:
        if request.method == "POST":
            body = await request.json()
            if isinstance(body, dict):
                kill_all = bool(
                    body.get("kill_all")
                    or body.get("shutdown")
                    or body.get("stop_engine")
                )
    except Exception:
        pass

    if kill_all:
        reply_text = await engine.full_shutdown_all("USER_FULL_STOP")
        return JSONResponse(
            {
                "ok": True,
                "status": "STOPPED",
                "new_trades_status": "OFF",
                "active_positions": len(engine.positions),
                "reply": reply_text,
            }
        )

    reply_text = await engine.stop_new_trades()
    return JSONResponse(
        {
            "ok": True,
            "status": "RUNNING" if engine.running else "STOPPED",
            "new_trades_status": "OFF",
            "reply": reply_text,
        }
    )


@app.api_route("/api/kill", methods=["GET", "POST"])
@app.api_route("/api/shutdown", methods=["GET", "POST"])
async def api_kill_all(x_board_key: Optional[str] = Header(default=None)):
    _verify_board_key(x_board_key)
    reply_text = await engine.full_shutdown_all("USER_SHUTDOWN_KEEP_TARGETS")
    return JSONResponse(
        {
            "ok": True,
            "status": "STOPPED",
            "new_trades_status": "OFF",
            "active_positions": len(engine.positions),
            "reply": reply_text,
        }
    )


@app.post("/api/chat")
async def api_chat_with_bot(
    request: Request, x_board_key: Optional[str] = Header(default=None)
):
    _verify_board_key(x_board_key)
    body = (
        await request.json()
        if request.headers.get("content-type", "").startswith("application/json")
        else {}
    )
    msg = (body.get("message") or body.get("text") or body.get("prompt") or "").strip()
    want_audio = bool(body.get("speak", False) or body.get("voice_reply", False))
    reply_text = await engine.handle_user_command_and_talk(msg)
    audio_b64, mime = (
        engine.synthesize_voice_reply(reply_text) if want_audio else (None, "audio/mpeg")
    )
    return JSONResponse(
        {
            "ok": True,
            "reply": reply_text,
            "audio_base64": audio_b64,
            "audio_mime": mime,
            "status": "RUNNING" if engine.running else "STOPPED",
            "start_capital": risk_manager.start_capital,
            "target_goal": risk_manager.target_goal,
        }
    )


@app.post("/api/voice")
async def api_voice_command(
    request: Request,
    audio: Optional[UploadFile] = File(default=None),
    message: Optional[str] = Form(default=None),
    x_board_key: Optional[str] = Header(default=None),
):
    _verify_board_key(x_board_key)
    transcript = (message or "").strip()

    if audio is not None:
        raw_bytes = await audio.read()
        if raw_bytes:
            transcript = await engine.transcribe_voice_audio(
                raw_bytes, filename=audio.filename or "voice.webm"
            )
    elif not transcript:
        try:
            body = await request.json()
            if isinstance(body, dict):
                transcript = str(body.get("text") or body.get("message") or "").strip()
                b64_audio = body.get("audio_base64")
                if b64_audio:
                    raw_bytes = base64.b64decode(b64_audio)
                    transcript = await engine.transcribe_voice_audio(
                        raw_bytes, filename=body.get("filename") or "voice.mp3"
                    )
        except Exception:
            pass

    if not transcript:
        raise HTTPException(
            status_code=400, detail="Provide 'audio' file or 'text' voice transcript"
        )

    reply_text = await engine.handle_user_command_and_talk(transcript)
    audio_b64, mime = engine.synthesize_voice_reply(reply_text)
    return JSONResponse(
        {
            "ok": True,
            "transcript": transcript,
            "reply": reply_text,
            "audio_base64": audio_b64,
            "audio_mime": mime,
            "status": "RUNNING" if engine.running else "STOPPED",
            "start_capital": risk_manager.start_capital,
            "target_goal": risk_manager.target_goal,
        }
    )


@app.api_route("/news/refresh", methods=["GET", "POST"])
async def refresh_live_news(x_board_key: Optional[str] = Header(default=None)):
    _verify_board_key(x_board_key)
    sentiment, shock = await engine.update_news_sentiment(force=True)
    engine.persist_state()
    return {
        "ok": True,
        "sentiment": sentiment,
        "extreme_shock": shock,
        "summary": engine.last_news_summary,
        "headlines": engine.latest_headlines[:8],
    }


@app.post("/news")
async def push_news(
    request: Request, x_board_key: Optional[str] = Header(default=None)
):
    _verify_board_key(x_board_key)
    body = await request.json()
    headlines = body.get("headlines") or []
    if isinstance(headlines, list) and headlines:
        sentiment, shock = await engine.update_news_sentiment(
            custom_headlines=headlines, force=True
        )
        engine.persist_state()
        return {
            "ok": True,
            "sentiment": sentiment,
            "extreme_shock": shock,
            "summary": engine.last_news_summary,
        }
    return {"ok": False, "detail": "Provide 'headlines' list"}


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return """
    <!DOCTYPE html>
    <html lang="hi">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <meta name="theme-color" content="#0b0e11">
      <link rel="manifest" href="/manifest.json">
      <title>Enterprise AI Trading Board</title>
      <style>
        body { font-family: Arial, sans-serif; background: #0b0e11; color: #eaecef; margin: 0; padding: 16px; }
        .wrap { max-width: 960px; margin: auto; }
        .card { background: #1e2329; padding: 16px; border-radius: 12px; margin-bottom: 14px; border: 1px solid #2b3139; }
        h2 { color: #f0b90b; margin-top: 0; font-size: 20px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
        .metric { background: #2b3139; padding: 12px; border-radius: 8px; }
        .metric small { color: #848e9c; display: block; font-size: 12px; }
        .metric b { font-size: 17px; color: #0ecb81; }
        .btns { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
        button { padding: 11px 15px; border: none; border-radius: 8px; font-weight: bold; cursor: pointer; font-size: 14px; }
        .btn-start { background: #0ecb81; color: #0b0e11; }
        .btn-pause { background: #f0b90b; color: #0b0e11; }
        .btn-stop { background: #f6465d; color: #fff; }
        .btn-mic { background: #3861fb; color: #fff; }
        input { padding: 10px; border-radius: 8px; border: 1px solid #474d57; background: #2b3139; color: #fff; font-size: 14px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }
        th, td { border: 1px solid #2b3139; padding: 8px; text-align: left; }
        th { background: #2b3139; color: #f0b90b; }
        .logs { background: #0b0e11; padding: 10px; border-radius: 8px; font-family: monospace; font-size: 12px; max-height: 180px; overflow-y: auto; }
        #chatReply { background: #2b3139; padding: 12px; border-radius: 8px; margin-top: 10px; min-height: 24px; color: #eaecef; line-height: 1.5; }
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="card">
          <h2>⚡ TradingBoard Mobile App</h2>
          <div class="grid">
            <div class="metric"><small>Status / Mode</small><b id="stStatus">--</b></div>
            <div class="metric"><small>Confirmed Equity</small><b id="stEq">$0.00</b></div>
            <div class="metric"><small>Target ($6 → $100)</small><b id="stTarget">--</b></div>
            <div class="metric"><small>Net PnL / Fees</small><b id="stPnl">$0.00</b></div>
          </div>
          <p style="margin-top:12px;"><b>Live Prices:</b> <span id="stPrices">Connecting...</span></p>
          <p><b>Regime & News:</b> <span id="stRegime">--</span></p>
          <p><b>Action:</b> <span id="stAction">--</span></p>
          <div class="btns">
            <input type="number" id="inCap" value="6" step="1" style="width:80px" title="Start Capital">
            <input type="number" id="inGoal" value="100" step="1" style="width:90px" title="Target Goal">
            <button class="btn-start" onclick="startBot()">▶ Start ($6 → $100)</button>
            <button class="btn-pause" onclick="stopNew()">⏸ Stop New Trades</button>
            <button class="btn-stop" onclick="killAll()">⏹ Full Stop</button>
          </div>
        </div>

        <div class="card">
          <h3>🗣️ Voice & Chat Command</h3>
          <div style="display:flex; gap:10px; flex-wrap:wrap;">
            <input type="text" id="chatInput" placeholder="लिखें या बोलें: '6 se 100 shuru karo' या 'abhi kya haal hai?'" style="flex:1; min-width:220px;">
            <button class="btn-start" onclick="sendChat()">Send</button>
            <button class="btn-mic" id="micBtn" onclick="startVoice()">🎤 Speak</button>
          </div>
          <div id="chatReply">यहाँ बॉट का जवाब दिखेगा और सुनाई देगा...</div>
        </div>

        <div class="card">
          <h3>📊 Active Positions</h3>
          <table>
            <thead><tr><th>Symbol</th><th>Side</th><th>Entry</th><th>SL</th><th>TP</th></tr></thead>
            <tbody id="posBody"><tr><td colspan="5">No active trades</td></tr></tbody>
          </table>
        </div>

        <div class="card">
          <h3>📜 Live Logs</h3>
          <div class="logs" id="logBox">Loading...</div>
        </div>
      </div>

      <script>
        function speakBrowser(text) {
          if ('speechSynthesis' in window && text) {
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance(text);
            u.lang = 'hi-IN';
            window.speechSynthesis.speak(u);
          }
        }

        function playResponse(data) {
          document.getElementById('chatReply').innerText = data.reply || '';
          if (data.audio_base64) {
            const audio = new Audio("data:" + (data.audio_mime || "audio/mpeg") + ";base64," + data.audio_base64);
            audio.play().catch(() => speakBrowser(data.reply));
          } else {
            speakBrowser(data.reply);
          }
          refreshStatus();
        }

        async function startBot() {
          const cap = parseFloat(document.getElementById('inCap').value || '6');
          const goal = parseFloat(document.getElementById('inGoal').value || '100');
          const r = await fetch('/api/start', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({start_capital: cap, target_goal: goal})
          });
          playResponse(await r.json());
        }

        async function stopNew() {
          const r = await fetch('/api/stop', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' });
          playResponse(await r.json());
        }

        async function killAll() {
          const r = await fetch('/api/kill', { method: 'POST' });
          playResponse(await r.json());
        }

        async function sendChat(customMsg) {
          const inp = document.getElementById('chatInput');
          const msg = (customMsg !== undefined ? customMsg : inp.value).trim();
          if (!msg) return;
          if (customMsg === undefined) inp.value = '';
          document.getElementById('chatReply').innerText = "सोच रहा हूँ...";
          const r = await fetch('/api/chat', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({message: msg, speak: true})
          });
          playResponse(await r.json());
        }

        function startVoice() {
          const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
          if (!SpeechRec) {
            alert("आपका ब्राउज़र डायरेक्ट स्पीच रिकग्निशन सपोर्ट नहीं करता। कृपया चैट बॉक्स का उपयोग करें।");
            return;
          }
          const rec = new SpeechRec();
          rec.lang = 'hi-IN';
          const btn = document.getElementById('micBtn');
          btn.innerText = "🔴 Listening...";
          rec.onresult = (e) => {
            const said = e.results[0][0].transcript;
            document.getElementById('chatInput').value = said;
            sendChat(said);
          };
          rec.onend = () => { btn.innerText = "🎤 Speak"; };
          rec.start();
        }

        async function refreshStatus() {
          try {
            const r = await fetch('/api/status');
            const d = await r.json();
            document.getElementById('stStatus').innerText = `${d.status} (${d.execution_mode})`;
            document.getElementById('stEq').innerText = `$${Number(d.confirmed_equity || 0).toFixed(2)}`;
            document.getElementById('stTarget').innerText = `$${d.start_capital} → $${d.target_goal} (${d.target_progress_pct}%)`;
            document.getElementById('stPnl').innerText = `$${Number(d.net_realized_pnl || 0).toFixed(3)} / Fee $${Number(d.total_fees_paid || 0).toFixed(3)}`;
            const prices = Object.entries(d.live_prices || {}).map(([k,v]) => `${k}: $${v}`).join(' | ');
            document.getElementById('stPrices').innerText = prices || 'Connecting to Binance...';
            document.getElementById('stRegime').innerText = `${d.regime} | Sentiment: ${d.sentiment} (${d.news_summary})`;
            document.getElementById('stAction').innerText = `${d.current_action} — ${d.last_trade_status}`;
            const pos = Object.values(d.positions || {});
            document.getElementById('posBody').innerHTML = pos.length
              ? pos.map(p => `<tr><td>${p.symbol}</td><td>${p.side.toUpperCase()}</td><td>${p.entry_price}</td><td>${p.sl_price}</td><td>${p.tp_price}</td></tr>`).join('')
              : '<tr><td colspan="5">No active trades</td></tr>';
            document.getElementById('logBox').innerHTML = (d.recent_logs || []).join('<br>') || 'No logs yet';
          } catch (e) {}
        }

        refreshStatus();
        setInterval(refreshStatus, 4000);
      </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=APP_PORT)

