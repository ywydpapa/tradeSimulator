from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Dict, Iterable, List, Optional, Tuple

import httpx


SUPPORTED_ENGINE_VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
STAGNANT_DEFAULT_MINUTES = 60
STAGNANT_DEFAULT_MAX_BUY_COUNT = 3
_KST = timezone(timedelta(hours=9))

DEFAULT_VERSION_STRATEGY_PARAMS: Dict[int, Dict[str, Any]] = {
    1: {
        "tp1Pct": 0.60,
        "tp2Pct": 1.10,
        "tpSplitCount": 5,
        "maxAddBuys": 2,
        "waterStepPct": -1.40,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.30,
        "reserveRatioPct": 15.0,
        "pyramidingPct": 0.0,
    },
    2: {
        "tp1Pct": 0.60,
        "tp2Pct": 1.10,
        "tpSplitCount": 5,
        "maxAddBuys": 2,
        "waterStepPct": -1.40,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.30,
        "reserveRatioPct": 15.0,
        "pyramidingPct": 0.0,
    },
    3: {
        "tp1Pct": 0.50,
        "tp2Pct": 1.00,
        "tpSplitCount": 5,
        "maxAddBuys": 2,
        "waterStepPct": -1.50,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.30,
        "reserveRatioPct": 15.0,
        "pyramidingPct": 0.0,
    },
    4: {
        "tp1Pct": 0.60,
        "tp2Pct": 1.10,
        "tpSplitCount": 5,
        "maxAddBuys": 1,
        "waterStepPct": -1.40,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.15,
        "reserveRatioPct": 15.0,
        "pyramidingPct": 0.0,
    },
    5: {
        "tp1Pct": 0.50,
        "tp2Pct": 1.00,
        "tpSplitCount": 3,
        "maxAddBuys": 4,
        "waterStepPct": -0.50,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.30,
        "reserveRatioPct": 30.0,
        "pyramidingPct": 0.0,
    },
    6: {
        "tp1Pct": 0.50,
        "tp2Pct": 1.20,
        "tpSplitCount": 3,
        "maxAddBuys": 4,
        "waterStepPct": -0.50,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.30,
        "reserveRatioPct": 30.0,
        "pyramidingPct": 0.80,
    },
    7: {
        "tp1Pct": 0.55,
        "tp2Pct": 1.10,
        "tpSplitCount": 2,
        "maxAddBuys": 2,
        "waterStepPct": -3.50,
        "rescueEnabled": "Y",
        "rescueProfitPct": 0.08,
        "reserveRatioPct": 25.0,
        "pyramidingPct": 0.0,
    },
    8: {
        "tp1Pct": 0.20,
        "tp2Pct": 0.45,
        "tpSplitCount": 1,
        "maxAddBuys": 4,
        "waterStepPct": -1.50,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.20,
        "reserveRatioPct": 20.0,
        "pyramidingPct": 0.0,
    },
    9: {
        "tp1Pct": 0.20,
        "tp2Pct": 0.45,
        "tpSplitCount": 1,
        "maxAddBuys": 3,
        "waterStepPct": -0.45,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.20,
        "reserveRatioPct": 50.0,
        "pyramidingPct": 0.0,
    },
    10: {
        "tp1Pct": 0.20,
        "tp2Pct": 0.45,
        "tpSplitCount": 1,
        "maxAddBuys": 2,
        "waterStepPct": -0.45,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.20,
        "reserveRatioPct": 20.0,
        "pyramidingPct": 0.0,
    },
    11: {
        "tp1Pct": 0.20,
        "tp2Pct": 0.45,
        "tpSplitCount": 1,
        "maxAddBuys": 2,
        "waterStepPct": -0.45,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.20,
        "reserveRatioPct": 20.0,
        "pyramidingPct": 0.0,
        "stagnantMinutes": STAGNANT_DEFAULT_MINUTES,
    },
    12: {
        "tp1Pct": 0.20,
        "tp2Pct": 0.45,
        "tpSplitCount": 1,
        "maxAddBuys": 2,
        "waterStepPct": -0.45,
        "rescueEnabled": "N",
        "rescueProfitPct": 0.20,
        "reserveRatioPct": 20.0,
        "pyramidingPct": 0.0,
        "stagnantMinutes": STAGNANT_DEFAULT_MINUTES,
        "stagnantMaxBuyCount": STAGNANT_DEFAULT_MAX_BUY_COUNT,
    },
}


def get_strategy_params(engine_version: int, setup: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if engine_version not in SUPPORTED_ENGINE_VERSIONS:
        raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")
    params = dict(DEFAULT_VERSION_STRATEGY_PARAMS[engine_version])
    raw_custom = (setup or {}).get("strategyParams") if isinstance(setup, dict) else None
    if isinstance(raw_custom, dict):
        for key in (
            "tp1Pct",
            "tp2Pct",
            "tpSplitCount",
            "maxAddBuys",
            "waterStepPct",
            "rescueProfitPct",
            "reserveRatioPct",
            "pyramidingPct",
            "stagnantMinutes",
            "stagnantMaxBuyCount",
        ):
            val = raw_custom.get(key)
            if val is None or val == "":
                continue
            try:
                if key in ("tpSplitCount", "maxAddBuys", "stagnantMinutes", "stagnantMaxBuyCount"):
                    params[key] = int(val)
                else:
                    params[key] = float(val)
            except (TypeError, ValueError):
                continue
        if "rescueEnabled" in raw_custom and raw_custom["rescueEnabled"] is not None:
            params["rescueEnabled"] = (
                "Y" if str(raw_custom["rescueEnabled"]).strip().upper() in ("1", "Y", "TRUE", "ON") else "N"
            )

    params["tp1Pct"] = max(0.15, float(params["tp1Pct"]))
    params["tp2Pct"] = max(params["tp1Pct"], float(params["tp2Pct"]))
    params["tpSplitCount"] = max(1, min(10, int(params["tpSplitCount"])))
    params["maxAddBuys"] = max(0, min(10, int(params["maxAddBuys"])))
    params["waterStepPct"] = -abs(float(params["waterStepPct"]))
    params["rescueProfitPct"] = max(0.05, float(params["rescueProfitPct"]))
    params["reserveRatioPct"] = max(0.0, min(90.0, float(params["reserveRatioPct"])))
    params["pyramidingPct"] = max(0.0, float(params["pyramidingPct"]))
    if "stagnantMinutes" in params:
        params["stagnantMinutes"] = max(1, min(10080, int(params["stagnantMinutes"])))
    if "stagnantMaxBuyCount" in params:
        params["stagnantMaxBuyCount"] = max(1, min(50, int(params["stagnantMaxBuyCount"])))
    return params
MIN_ORDER_NOTIONAL_KRW = Decimal("5500")
BREAKEVEN_BUFFER_PCT = Decimal("0.08")
MIN_TICK_PROFIT_PCT = Decimal("0.20")
BB_PATTERNS_API_URL = os.getenv(
    "BB_PATTERNS_API_URL",
    "http://becog.iptime.org:8088/api/bb-patterns",
)
_ADVISOR_STATES_CACHE: Dict[str, Any] = {"ts": 0.0, "base": "", "data": None}
_ADVISOR_STATES_TTL = 3.0


def resolve_advisor_base_url() -> str:
    """Resolve the mtPond_advisor base URL from ADVISOR_API_BASE or BB_PATTERNS_API_URL."""
    explicit = os.getenv("ADVISOR_API_BASE", "").strip().rstrip("/")
    if explicit:
        return explicit
    if "/api/" in BB_PATTERNS_API_URL:
        return BB_PATTERNS_API_URL.split("/api/", 1)[0].rstrip("/")
    return BB_PATTERNS_API_URL.rstrip("/")


async def _fetch_advisor_market_states(
    client: httpx.AsyncClient,
) -> Optional[Dict[str, Any]]:
    base = resolve_advisor_base_url()
    if not base:
        return None
    now = time.time()
    cached = _ADVISOR_STATES_CACHE.get("data")
    if (
        cached is not None
        and _ADVISOR_STATES_CACHE.get("base") == base
        and (now - float(_ADVISOR_STATES_CACHE.get("ts", 0.0))) < _ADVISOR_STATES_TTL
    ):
        return cached
    try:
        response = await client.get(f"{base}/api/advisor/market-states")
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            _ADVISOR_STATES_CACHE["ts"] = now
            _ADVISOR_STATES_CACHE["base"] = base
            _ADVISOR_STATES_CACHE["data"] = payload
            return payload
    except Exception:
        return None
    return None


def _decimal(value: Any, default: str = "0") -> Decimal:
    if value is None:
        return Decimal(default)
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"유효하지 않은 Decimal 값: {value!r}") from exc
    if not parsed.is_finite():
        raise ValueError(f"유한한 숫자 값이 필요합니다: {value!r}")
    return parsed


def get_tick_unit(price: Decimal) -> Decimal:
    if price >= Decimal("2000000"):
        return Decimal("1000")
    if price >= Decimal("500000"):
        return Decimal("500")
    if price >= Decimal("100000"):
        return Decimal("100")
    if price >= Decimal("50000"):
        return Decimal("50")
    if price >= Decimal("10000"):
        return Decimal("10")
    if price >= Decimal("5000"):
        return Decimal("5")
    if price >= Decimal("100"):
        return Decimal("1")
    if price >= Decimal("10"):
        return Decimal("0.1")
    if price >= Decimal("1"):
        return Decimal("0.01")
    if price >= Decimal("0.1"):
        return Decimal("0.001")
    if price >= Decimal("0.01"):
        return Decimal("0.0001")
    return Decimal("0.00001")


def adjust_price_to_tick(price: Decimal, side: str = "ask") -> Decimal:
    tick = get_tick_unit(price)
    rounding = ROUND_CEILING if side == "ask" else ROUND_FLOOR
    return (price / tick).to_integral_value(rounding=rounding) * tick


def calculate_dynamic_stops(v30: float, max_drop_cap: float = 15.0) -> Dict[str, Decimal]:
    volatility = Decimal(str(max(1.0, float(v30))))
    cap = Decimal(str(abs(max_drop_cap)))
    rescue_min = -max(Decimal("3.0"), min(Decimal("4.5"), volatility))
    rescue_max = -max(Decimal("6.0"), min(Decimal("8.0"), volatility * Decimal("2.0")))
    if rescue_min <= rescue_max:
        rescue_max = rescue_min - Decimal("2.0")

    hard_stop = -max(Decimal("7.0"), min(Decimal("9.5"), volatility * Decimal("2.2")))
    if hard_stop >= rescue_max:
        hard_stop = rescue_max - Decimal("0.5")

    max_drop = -max(min(Decimal("14.0"), cap), min(cap, volatility * Decimal("4.2")))
    if max_drop >= hard_stop:
        max_drop = min(-cap, hard_stop - Decimal("2.0"))

    return {
        "hard_stop": hard_stop,
        "rescue_min_drop": rescue_min,
        "rescue_max_drop": rescue_max,
        "max_drop": max_drop,
    }


def calculate_engine7_targets(avg_price: Decimal) -> Tuple[Decimal, Decimal]:
    tick = get_tick_unit(avg_price)
    one_tick_pct = tick / avg_price * Decimal("100")
    target_one_pct = max(Decimal("0.45"), min(Decimal("0.65"), one_tick_pct * Decimal("4")))
    target_one = adjust_price_to_tick(
        avg_price * (Decimal("1") + target_one_pct / Decimal("100"))
    )
    if target_one <= avg_price + tick:
        target_one = avg_price + tick * Decimal("2")

    target_two_pct = max(Decimal("0.95"), min(Decimal("1.40"), target_one_pct * Decimal("2")))
    target_two = adjust_price_to_tick(
        avg_price * (Decimal("1") + target_two_pct / Decimal("100"))
    )
    if target_two <= target_one:
        target_two = target_one + tick * Decimal("2")
    return target_one, target_two


def calculate_engine8_target(avg_price: Decimal) -> Decimal:
    tick = get_tick_unit(avg_price)
    one_tick_pct = tick / avg_price * Decimal("100")
    if one_tick_pct >= Decimal("0.45"):
        target_ticks = 1
    elif one_tick_pct >= MIN_TICK_PROFIT_PCT:
        target_ticks = 2
    else:
        target_ticks = 3

    base_price = adjust_price_to_tick(avg_price, side="floor")
    target = adjust_price_to_tick(base_price + tick * target_ticks)
    if target <= avg_price:
        target = adjust_price_to_tick(avg_price + tick)
    while (target - avg_price) / avg_price * Decimal("100") < MIN_TICK_PROFIT_PCT:
        target += tick
    return target


def calculate_stop_loss_price(
    entry_price: Decimal,
    target_price: Decimal,
    stop_to_target_ratio: Decimal = Decimal("2.0"),
) -> Decimal:
    if entry_price <= 0 or target_price <= entry_price or stop_to_target_ratio <= 0:
        raise ValueError("Valid entry, target, and stop-to-target ratio are required")
    target_return = (target_price - entry_price) / entry_price
    stop_price = entry_price * (Decimal("1") - target_return * stop_to_target_ratio)
    if stop_price <= 0:
        return Decimal("0")
    return adjust_price_to_tick(stop_price, side="ask")


BEARISH_SIGNAL_LABELS = {
    "DOWN",
    "DOWNTREND",
    "BEAR",
    "BEARISH",
    "FALL",
    "FALLING",
    "SELL",
    "SHORT",
    "하락",
}
DOWNTREND_TIMEFRAMES = ("1m", "3m", "15m", "30m")


def _has_bearish_label(mapping: Dict[str, Any]) -> bool:
    for key in ("trend", "direction", "signal", "bias", "state", "change"):
        value = mapping.get(key)
        if isinstance(value, str) and value.strip().upper() in BEARISH_SIGNAL_LABELS:
            return True
    return False


def _has_negative_change(mapping: Dict[str, Any]) -> bool:
    for key in ("signed_change_rate", "change_rate", "change_pct", "price_change_pct"):
        raw = mapping.get(key)
        if raw is None:
            continue
        try:
            if _decimal(raw) < 0:
                return True
        except ValueError:
            continue
    return False


def is_downtrend_pattern(row: Dict[str, Any]) -> bool:
    """Return True when pattern metadata indicates a falling/bearish coin."""
    try:
        if row.get("overall_score") is not None and _decimal(row.get("overall_score")) < 0:
            return True
    except ValueError:
        pass

    if _has_bearish_label(row) or _has_negative_change(row):
        return True

    radar = row.get("volume_radar")
    if isinstance(radar, dict) and (_has_bearish_label(radar) or _has_negative_change(radar)):
        return True

    timeframes = row.get("timeframes")
    if isinstance(timeframes, dict):
        for tf in DOWNTREND_TIMEFRAMES:
            tf_data = timeframes.get(tf)
            if not isinstance(tf_data, dict):
                continue
            if _has_bearish_label(tf_data) or _has_negative_change(tf_data):
                return True
            slope = tf_data.get("slope")
            if slope is not None:
                try:
                    if _decimal(slope) < 0:
                        return True
                except ValueError:
                    continue
    return False


def filter_candidates(
    engine_version: int,
    rows: Iterable[Dict[str, Any]],
    excluded_markets: Iterable[str] = (),
    tradable_markets: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    if engine_version not in SUPPORTED_ENGINE_VERSIONS:
        raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")

    excluded = set(excluded_markets)
    tradable = set(tradable_markets) if tradable_markets is not None else set()
    candidates = []
    for row in rows:
        market = row.get("market")
        if not isinstance(market, str) or not market.startswith("KRW-"):
            continue
        if market in excluded or (tradable and market not in tradable):
            continue

        activity = row.get("trade_activity") or {}
        timeframes = row.get("timeframes") or {}
        try:
            price = Decimal(str(row.get("price", 0)))
            trades = int(activity.get("trade_count_10m", 0))
            score = int(row.get("overall_score", 0))
            v30 = float(timeframes.get("30m", {}).get("expected_volatility_pct", 0) or 0)
        except (AttributeError, ValueError, TypeError, ArithmeticError):
            continue

        if trades < 15:
            continue
        if engine_version in (1, 2, 3, 4, 5, 6, 7):
            if not Decimal("20") <= price <= Decimal("1500000"):
                continue
            if engine_version == 3 and v30 > 4.0:
                continue
        elif engine_version in (8, 10, 11, 12):
            if not Decimal("0.5") <= price <= Decimal("500"):
                continue
            three_tick_pct = get_tick_unit(price) * Decimal("3") / price * Decimal("100")
            if three_tick_pct < MIN_TICK_PROFIT_PCT:
                continue
        else:
            if not Decimal("0.5") <= price <= Decimal("1500000"):
                continue
            three_tick_pct = get_tick_unit(price) * Decimal("3") / price * Decimal("100")
            if three_tick_pct < MIN_TICK_PROFIT_PCT:
                continue

        candidates.append(
            {
                "market": market,
                "price": price,
                "trades": trades,
                "score": score,
                "v30": v30,
                "volume_radar": row.get("volume_radar")
                if isinstance(row.get("volume_radar"), dict)
                else None,
                "is_downtrend": is_downtrend_pattern(row),
            }
        )

    return sorted(candidates, key=lambda item: (item["trades"], item["score"]), reverse=True)


def select_volume_spike_candidates(
    candidates: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    ranked = []
    for candidate in candidates:
        if candidate.get("is_downtrend"):
            continue
        radar = candidate.get("volume_radar")
        if not isinstance(radar, dict):
            continue
        try:
            radar_score = _decimal(radar.get("score"))
            max_volume_pct = _decimal(radar.get("max_vol_pct"))
        except ValueError:
            continue
        if radar_score <= 0 or max_volume_pct <= 0:
            continue
        ranked.append((candidate, radar_score, max_volume_pct))

    ranked.sort(
        key=lambda item: (
            item[1],
            item[2],
            item[0]["trades"],
            item[0]["score"],
        ),
        reverse=True,
    )
    return [item[0] for item in ranked]


def evaluate_15m_uptrend(candles: List[Dict[str, Any]]) -> Tuple[bool, str]:
    if not candles or len(candles) < 20:
        return True, "15M_DATA_INSUFFICIENT_SKIP"
    try:
        current = _decimal(candles[0]["trade_price"])
        previous_hour = _decimal(candles[4]["trade_price"])
        ma20 = sum((_decimal(row["trade_price"]) for row in candles[:20]), Decimal("0")) / 20
        if previous_hour <= 0:
            return False, "INVALID_15M_REFERENCE_PRICE"
        pnl = (current - previous_hour) / previous_hour * Decimal("100")
        if pnl <= Decimal("-2.5"):
            return False, "15M_1H_DRAWDOWN"
        if current < ma20 * Decimal("0.985"):
            return False, "15M_MA20_BREAKDOWN"
        return True, "15M_TREND_OK"
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return False, "INVALID_15M_CANDLES"


def evaluate_3m_reversal(candles: List[Dict[str, Any]]) -> Tuple[bool, str]:
    if not candles or len(candles) < 5:
        return False, "CANDLE_DATA_UNAVAILABLE"
    try:
        current_close = _decimal(candles[0]["trade_price"])
        current_open = _decimal(candles[0]["opening_price"])
        previous_close = _decimal(candles[1]["trade_price"])
        previous_open = _decimal(candles[1]["opening_price"])
        previous_high = _decimal(candles[1].get("high_price", candles[1]["trade_price"]))
        third_close = _decimal(candles[2]["trade_price"])

        if current_close <= current_open:
            return False, "CURRENT_CANDLE_NOT_BULLISH"
        if previous_close < previous_open and current_close < previous_open:
            return False, "PREVIOUS_BEARISH_BODY_NOT_BROKEN"
        if current_close <= (current_close + previous_close + third_close) / 3:
            return False, "THREE_CANDLE_AVERAGE_NOT_BROKEN"

        recent_reds = sum(
            1
            for candle in candles[1:6]
            if _decimal(candle["trade_price"]) < _decimal(candle["opening_price"])
        )
        if recent_reds >= 4 and current_close <= previous_high:
            return False, "SELLING_PRESSURE_NOT_BROKEN"
        return True, "THREE_MINUTE_REVERSAL"
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return False, "INVALID_3M_CANDLES"


def evaluate_btc_health(candles: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Decimal]]:
    if not candles or len(candles) < 20:
        return "UNKNOWN", {}
    try:
        current = _decimal(candles[0]["trade_price"])
        previous_hour = _decimal(candles[1]["trade_price"])
        previous_four_hours = _decimal(candles[4]["trade_price"])
        if previous_hour <= 0 or previous_four_hours <= 0:
            return "UNKNOWN", {}
        pnl_1h = (current - previous_hour) / previous_hour * Decimal("100")
        pnl_4h = (current - previous_four_hours) / previous_four_hours * Decimal("100")
        ma20 = sum((_decimal(row["trade_price"]) for row in candles[:20]), Decimal("0")) / 20
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return "UNKNOWN", {}

    result = {"pnl_1h": pnl_1h, "pnl_4h": pnl_4h}
    if pnl_1h <= Decimal("-1.5") or pnl_4h <= Decimal("-3.0") or current < ma20 * Decimal("0.985"):
        return "EMERGENCY", result
    if pnl_1h <= Decimal("-0.7") or current < ma20:
        return "CAUTION", result
    return "NORMAL", result


def calculate_engine9_coin_budget(setup: Dict[str, Any]) -> Decimal:
    limit_amount = _decimal(setup.get("limitAmt"))
    initial_capital = _decimal(setup.get("initialCapital"))
    max_coins = max(1, int(setup.get("maxCoincnt", 5) or 5))
    if initial_capital > 0:
        allocated = initial_capital / Decimal(str(max_coins))
        return min(limit_amount, allocated) if limit_amount > 0 else allocated
    return limit_amount


def calculate_engine9_next_buy_amount(setup: Dict[str, Any], buy_count: int) -> Decimal:
    init_amount = _decimal(setup.get("initAmt"))
    if init_amount <= 0:
        return Decimal("0")
    return init_amount * (Decimal("2") ** max(1, buy_count))


def create_position_state(
    engine_version: int,
    market: str,
    avg_price: Decimal,
    volume: Decimal,
    timestamp: float,
    setup: Optional[Dict[str, Any]] = None,
    entry_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if 1 <= engine_version <= 6:
        params = get_strategy_params(engine_version, setup)
        tp1_pct = Decimal(str(params["tp1Pct"]))
        tp2_pct = Decimal(str(params["tp2Pct"]))
        split_count = int(params["tpSplitCount"])
        rescue_pct = Decimal(str(params["rescueProfitPct"]))

        target_one = adjust_price_to_tick(avg_price * (Decimal("1") + tp1_pct / Decimal("100")))
        if target_one <= avg_price:
            target_one = adjust_price_to_tick(avg_price + get_tick_unit(avg_price))
        target_two = adjust_price_to_tick(avg_price * (Decimal("1") + tp2_pct / Decimal("100")))
        if target_two <= target_one:
            target_two = adjust_price_to_tick(target_one + get_tick_unit(target_one))

        if split_count <= 1 or entry_mode == "GRID":
            first_volume, second_volume = volume, Decimal("0")
        else:
            first_ratio = Decimal("1") / Decimal(str(split_count))
            first_volume = (volume * first_ratio).quantize(Decimal("0.00000001"), rounding=ROUND_FLOOR)
            second_volume = volume - first_volume
            if (
                first_volume * target_one < MIN_ORDER_NOTIONAL_KRW
                or second_volume * target_two < MIN_ORDER_NOTIONAL_KRW
            ):
                first_volume, second_volume = volume, Decimal("0")

        mode = entry_mode or ("GRID" if engine_version == 3 else "TREND")
        return {
            "market": market,
            "entry_ts": timestamp,
            "last_buy_ts": timestamp,
            "buy_count": 1,
            "pyramid_count": 0,
            "mode": mode,
            "defense_mode": False,
            "rescue_active": False,
            "tier1_done": False,
            "tier1_target": str(target_one),
            "tier2_target": str(target_two),
            "tier1_volume": str(first_volume),
            "tier2_volume": str(second_volume),
            "rescue_target": str(
                adjust_price_to_tick(avg_price * (Decimal("1") + rescue_pct / Decimal("100")))
            ),
        }
    if engine_version == 7:
        target_one, target_two = calculate_engine7_targets(avg_price)
        first_volume = (volume * Decimal("0.60")).quantize(Decimal("0.00000001"), rounding=ROUND_FLOOR)
        second_volume = volume - first_volume
        if (
            first_volume * target_one < MIN_ORDER_NOTIONAL_KRW
            or second_volume * target_two < MIN_ORDER_NOTIONAL_KRW
        ):
            first_volume, second_volume = volume, Decimal("0")
        return {
            "market": market,
            "entry_ts": timestamp,
            "buy_count": 1,
            "tier1_done": False,
            "tier1_target": str(target_one),
            "tier2_target": str(target_two),
            "tier1_volume": str(first_volume),
            "tier2_volume": str(second_volume),
            "breakeven_target": str(
                adjust_price_to_tick(
                    avg_price * (Decimal("1") + BREAKEVEN_BUFFER_PCT / Decimal("100")),
                    side="bid",
                )
            ),
        }
    if engine_version == 8:
        target = calculate_engine8_target(avg_price)
        return {
            "market": market,
            "entry_ts": timestamp,
            "last_buy_ts": timestamp,
            "last_buy_price": str(avg_price),
            "buy_count": 1,
            "tranches": [
                {
                    "id": 1,
                    "buy_price": str(avg_price),
                    "volume": str(volume),
                    "target_price": str(target),
                    "status": "WAITING_SELL",
                }
            ],
        }
    if engine_version in (9, 10, 11, 12):
        target = calculate_engine8_target(avg_price)
        return {
            "market": market,
            "entry_ts": timestamp,
            "last_buy_ts": timestamp,
            "last_buy_price": str(avg_price),
            "buy_count": 1,
            "target_price": str(target),
        }
    raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")


def evaluate_exit(
    engine_version: int,
    state: Dict[str, Any],
    current_price: Decimal,
    average_price: Decimal,
    volume: Decimal,
    setup: Dict[str, Any],
    v30: float = 3.28,
) -> Optional[Dict[str, Any]]:
    if current_price <= 0 or average_price <= 0 or volume <= 0:
        return None

    stop_enabled = str(setup.get("stopYN", "N")).strip().upper() in ("1", "Y", "TRUE", "ON")
    if 1 <= engine_version <= 6:
        params = get_strategy_params(engine_version, setup)
        pnl = (current_price - average_price) / average_price * Decimal("100")
        stops = calculate_dynamic_stops(v30)
        buy_count = int(state.get("buy_count", 1))
        max_total_buys = 1 + int(params["maxAddBuys"])
        if stop_enabled:
            if pnl <= stops["max_drop"]:
                return {"action": "SELL", "volume": volume, "reason": "MAX_DROP_SAFETY_STOP"}
            if buy_count >= max_total_buys and pnl <= stops["hard_stop"]:
                return {"action": "SELL", "volume": volume, "reason": "HARD_STOP"}

        if state.get("defense_mode") or state.get("rescue_active"):
            rescue_target = _decimal(state.get("rescue_target"))
            if rescue_target > 0 and current_price >= rescue_target:
                reason = "DEFENSE_EXIT" if state.get("defense_mode") else "RESCUE_EXIT"
                return {"action": "SELL", "volume": volume, "reason": reason}

        tier1_target = _decimal(state.get("tier1_target"))
        tier2_target = _decimal(state.get("tier2_target"))
        tier2_volume = _decimal(state.get("tier2_volume"))
        if state.get("mode") == "GRID" or tier2_volume <= 0:
            if tier1_target > 0 and current_price >= tier1_target:
                reason = "GRID_TAKE_PROFIT" if state.get("mode") == "GRID" else "LADDER_TP1"
                return {"action": "SELL", "volume": volume, "reason": reason}
            return None

        if not state.get("tier1_done") and tier1_target > 0 and current_price >= tier1_target:
            first_volume = min(volume, _decimal(state.get("tier1_volume")))
            return {"action": "SELL", "volume": first_volume, "reason": "LADDER_TP1"}
        if state.get("tier1_done") and tier2_target > 0 and current_price >= tier2_target:
            return {"action": "SELL", "volume": volume, "reason": "LADDER_TP2"}
        return None
    if engine_version == 8:
        for tranche in state.get("tranches", []):
            if tranche.get("status") != "WAITING_SELL":
                continue
            tranche_entry = _decimal(tranche.get("buy_price"))
            tranche_target = _decimal(tranche.get("target_price"))
            tranche_volume = _decimal(tranche.get("volume"))
            if stop_enabled:
                stop_price = calculate_stop_loss_price(tranche_entry, tranche_target)
                if current_price <= stop_price:
                    return {
                        "action": "SELL",
                        "volume": min(volume, tranche_volume),
                        "reason": "TARGET_RATIO_STOP",
                        "tranche_id": tranche.get("id"),
                    }
            if current_price >= tranche_target:
                return {
                    "action": "SELL",
                    "volume": min(volume, tranche_volume),
                    "reason": "TRANCHE_TAKE_PROFIT",
                    "tranche_id": tranche.get("id"),
                }
        return None

    if engine_version == 7:
        target_one, _ = calculate_engine7_targets(average_price)
        if stop_enabled and current_price <= calculate_stop_loss_price(average_price, target_one):
            return {"action": "SELL", "volume": volume, "reason": "TARGET_RATIO_STOP"}
        if not state.get("tier1_done") and current_price >= _decimal(state.get("tier1_target")):
            first_volume = min(volume, _decimal(state.get("tier1_volume")))
            return {"action": "SELL", "volume": first_volume, "reason": "TIER1_TAKE_PROFIT"}
        if state.get("tier1_done"):
            if current_price <= _decimal(state.get("breakeven_target")):
                return {"action": "SELL", "volume": volume, "reason": "BREAKEVEN_EXIT"}
            if current_price >= _decimal(state.get("tier2_target")):
                return {"action": "SELL", "volume": volume, "reason": "TIER2_TAKE_PROFIT"}
        return None

    if engine_version in (9, 10, 11, 12):
        target_price = _decimal(state.get("target_price"))
        if target_price <= 0:
            target_price = calculate_engine8_target(average_price)
        if current_price >= target_price:
            return {
                "action": "SELL",
                "volume": volume,
                "reason": "MARTINGALE_TAKE_PROFIT",
            }
        return None

    raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")


def should_add_buy(
    engine_version: int,
    state: Dict[str, Any],
    current_price: Decimal,
    average_price: Decimal,
    volume: Decimal,
    setup: Dict[str, Any],
    btc_status: str,
    rebound_confirmed: bool,
    timestamp: float,
    v30: float = 3.28,
) -> bool:
    if current_price <= 0 or average_price <= 0 or volume <= 0 or btc_status != "NORMAL":
        return False
    if not rebound_confirmed:
        return False

    buy_count = int(state.get("buy_count", 1))
    if 1 <= engine_version <= 6:
        params = get_strategy_params(engine_version, setup)
        max_add_buys = int(params["maxAddBuys"])
        if buy_count > max_add_buys or state.get("tier1_done"):
            return False
        pnl = (current_price - average_price) / average_price * Decimal("100")
        water_step = Decimal(str(params["waterStepPct"]))
        last_buy_ts = float(state.get("last_buy_ts", state.get("entry_ts", timestamp)))
        if timestamp - last_buy_ts < 60:
            return False
        if state.get("mode") == "GRID" or engine_version in (5, 6):
            return pnl <= water_step
        if params["rescueEnabled"] == "Y":
            stops = calculate_dynamic_stops(v30)
            if stops["rescue_max_drop"] <= pnl <= stops["rescue_min_drop"]:
                return True
        return pnl <= water_step * Decimal(str(buy_count))

    if engine_version == 7:
        stops = calculate_dynamic_stops(v30)
        pnl = (current_price - average_price) / average_price * Decimal("100")
        return (
            not state.get("tier1_done")
            and buy_count <= 2
            and pnl <= stops["rescue_min_drop"]
        )

    if engine_version in (9, 10, 11, 12):
        params = get_strategy_params(engine_version, setup)
        next_amount = calculate_engine9_next_buy_amount(setup, buy_count)
        coin_budget = calculate_engine9_coin_budget(setup)
        invested = average_price * volume
        lowest_buy_price = _decimal(state.get("last_buy_price", average_price))
        tick = get_tick_unit(current_price)
        drop_from_avg_ticks = (average_price - current_price) / tick
        drop_from_avg_pct = (average_price - current_price) / average_price * Decimal("100")
        min_drop_pct = Decimal(str(abs(params["waterStepPct"])))
        last_buy_ts = float(state.get("last_buy_ts", state.get("entry_ts", timestamp)))
        return (
            buy_count <= int(params["maxAddBuys"])
            and next_amount > 0
            and coin_budget > 0
            and invested + next_amount <= coin_budget
            and current_price < lowest_buy_price
            and drop_from_avg_ticks >= Decimal("3")
            and drop_from_avg_pct >= min_drop_pct
            and timestamp - last_buy_ts >= 60
        )

    if engine_version != 8:
        raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")

    tranches = [
        tranche
        for tranche in state.get("tranches", [])
        if tranche.get("status") == "WAITING_SELL"
    ]
    if not tranches:
        return False
    buy_prices = [_decimal(tranche.get("buy_price")) for tranche in tranches]
    lowest_buy_price = min(buy_prices)
    tick = get_tick_unit(current_price)
    drop_ticks = (lowest_buy_price - current_price) / tick
    drop_pct = (
        (lowest_buy_price - current_price) / lowest_buy_price * Decimal("100")
        if lowest_buy_price > 0
        else Decimal("0")
    )
    initial_amount = _decimal(setup.get("initAmt"))
    additional_amount = _decimal(setup.get("addAmt"))
    limit_amount = _decimal(setup.get("limitAmt"))
    max_additional_buys = 4
    if additional_amount > 0 and limit_amount > initial_amount:
        calculated_buys = int((limit_amount - initial_amount) // additional_amount)
        if calculated_buys > 0:
            max_additional_buys = min(max_additional_buys, calculated_buys)

    invested = average_price * volume
    under_limit = invested + additional_amount <= limit_amount * Decimal("1.05")
    last_buy_ts = float(state.get("last_buy_ts", state.get("entry_ts", timestamp)))
    return (
        buy_count <= max_additional_buys
        and under_limit
        and additional_amount > 0
        and drop_ticks >= Decimal("4")
        and drop_pct >= Decimal("1.5")
        and timestamp - last_buy_ts >= 60
        and current_price < lowest_buy_price
        and current_price not in buy_prices
    )


async def fetch_pattern_rows(client: httpx.AsyncClient) -> List[Dict[str, Any]]:
    response = await client.get(BB_PATTERNS_API_URL)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict):
        rows = payload.get("coins")
        if not isinstance(rows, list):
            raise ValueError("BB patterns API 응답의 'coins' 필드가 목록 형식이 아닙니다.")
    else:
        rows = payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("BB patterns API 응답이 목록 형식이 아닙니다.")
    return rows


async def fetch_tradable_markets(client: httpx.AsyncClient) -> set[str]:
    advisor_states = await _fetch_advisor_market_states(client)
    if isinstance(advisor_states, dict):
        advisor_markets = advisor_states.get("tradable_markets")
        if isinstance(advisor_markets, list) and advisor_markets:
            parsed = {
                market
                for market in advisor_markets
                if isinstance(market, str) and market.startswith("KRW-")
            }
            if parsed:
                return parsed

    response = await client.get(
        "https://api.upbit.com/v1/market/all",
        params={"isDetails": "true"},
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError("Upbit 마켓 목록 응답이 목록 형식이 아닙니다.")
    return {
        row["market"]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("market"), str)
        and row["market"].startswith("KRW-")
        and row.get("market_warning") != "DELISTING"
    }


async def fetch_prices(
    client: httpx.AsyncClient,
    markets: Iterable[str],
) -> Dict[str, Decimal]:
    market_list = sorted(set(markets))
    if not market_list:
        return {}

    prices: Dict[str, Decimal] = {}
    advisor_states = await _fetch_advisor_market_states(client)
    if isinstance(advisor_states, dict):
        advisor_prices = advisor_states.get("prices")
        if isinstance(advisor_prices, dict):
            for market in market_list:
                raw_price = advisor_prices.get(market)
                if raw_price is None:
                    continue
                try:
                    price = _decimal(raw_price)
                    if price > 0:
                        prices[market] = price
                except ValueError:
                    continue

    missing_markets = [market for market in market_list if market not in prices]
    for offset in range(0, len(missing_markets), 100):
        batch = missing_markets[offset : offset + 100]
        if not batch:
            continue
        response = await client.get(
            "https://api.upbit.com/v1/ticker",
            params={"markets": ",".join(batch)},
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("Upbit ticker 응답이 목록 형식이 아닙니다.")
        for row in rows:
            if isinstance(row, dict) and row.get("market"):
                price = _decimal(row.get("trade_price"))
                if price > 0:
                    prices[row["market"]] = price
    return prices


async def fetch_candles(
    client: httpx.AsyncClient,
    market: str,
    interval: int,
    count: int,
) -> List[Dict[str, Any]]:
    base = resolve_advisor_base_url()
    if base:
        try:
            response = await client.get(
                f"{base}/api/advisor/candles/{interval}/{market}",
                params={"count": count},
            )
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                candles = payload.get("candles")
                if isinstance(candles, list) and candles:
                    return candles[:count]
        except Exception:
            pass

    response = await client.get(
        f"https://api.upbit.com/v1/candles/minutes/{interval}",
        params={"market": market, "count": count},
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError(f"{interval}분봉 응답이 목록 형식이 아닙니다.")
    return rows


async def evaluate_market_signal(
    engine_version: int,
    market: str,
    client: httpx.AsyncClient,
    excluded_markets: Iterable[str] = (),
) -> Dict[str, str]:
    if engine_version not in SUPPORTED_ENGINE_VERSIONS:
        raise ValueError(f"지원하지 않는 시뮬레이션 엔진: {engine_version}")
    if not isinstance(market, str) or not market.startswith("KRW-"):
        return {"action": "HOLD", "reason": "INVALID_MARKET"}

    patterns = await fetch_pattern_rows(client)
    tradable_markets = await fetch_tradable_markets(client)
    candidates = filter_candidates(
        engine_version,
        patterns,
        excluded_markets=excluded_markets,
        tradable_markets=tradable_markets,
    )
    volume_spike_candidates = select_volume_spike_candidates(candidates)
    candidate = next((row for row in candidates if row["market"] == market), None)
    if candidate is None:
        return {"action": "HOLD", "reason": "CANDIDATE_FILTER"}
    if candidate.get("is_downtrend") and isinstance(candidate.get("volume_radar"), dict):
        return {"action": "HOLD", "reason": "DOWNTREND_VOLUME_SPIKE"}
    if not any(row["market"] == market for row in volume_spike_candidates):
        return {"action": "HOLD", "reason": "NO_VOLUME_SPIKE"}

    if market not in await fetch_prices(client, [market]):
        return {"action": "HOLD", "reason": "MARKET_PRICE_UNAVAILABLE"}

    if engine_version == 9:
        trend_candles = await fetch_candles(client, market, 15, 22)
        trend_ok, trend_reason = evaluate_15m_uptrend(trend_candles)
        if not trend_ok:
            return {"action": "HOLD", "reason": trend_reason}
        rebound_candles = await fetch_candles(client, market, 3, 8)
        rebound_ok, rebound_reason = evaluate_3m_reversal(rebound_candles)
        if not rebound_ok:
            return {"action": "HOLD", "reason": rebound_reason}

    return {"action": "BUY", "reason": "VOLUME_SPIKE_EXPERIMENT"}


def _balances(wallet_rows: List[Tuple[Any, ...]]) -> Dict[str, Decimal]:
    return {
        row[5]: _decimal(row[9])
        for row in wallet_rows
        if len(row) > 9 and row[5] and _decimal(row[9]) > 0
    }


def _engine_reserve_ratio(engine_version: int, setup: Optional[Dict[str, Any]] = None) -> Decimal:
    params = get_strategy_params(engine_version, setup)
    return Decimal(str(params["reserveRatioPct"])) / Decimal("100")


COOLDOWN_TP_SEC = 90
COOLDOWN_SL_SEC = 600
_paper_cooldowns: Dict[Tuple[int, int, str], float] = {}
_paper_last_trade_ts: Dict[Tuple[int, int], float] = {}


def _parse_ledger_ts(raw_date: Any) -> Optional[float]:
    if not raw_date:
        return None
    text = str(raw_date).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt).replace(tzinfo=_KST)
            return dt.timestamp()
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_KST)
        return dt.timestamp()
    except ValueError:
        return None


async def _get_last_trade_timestamp(
    store: Any,
    user_no: int,
    engine_version: int,
    states: Dict[str, Dict[str, Any]],
) -> Optional[float]:
    candidates: List[float] = []
    cached = _paper_last_trade_ts.get((user_no, engine_version))
    if cached is not None:
        candidates.append(float(cached))
    for st in states.values():
        if not isinstance(st, dict):
            continue
        ts_val = st.get("last_buy_ts") or st.get("entry_ts")
        if ts_val is not None:
            try:
                candidates.append(float(ts_val))
            except (TypeError, ValueError):
                pass
    if hasattr(store, "get_ledger"):
        try:
            ledger = await store.get_ledger(user_no)
        except Exception:
            ledger = []
        for row in reversed(ledger or []):
            change_type = str(row.get("changeType") or "")
            if change_type.startswith(("BUY-", "SELL-", "CUT-")):
                parsed = _parse_ledger_ts(row.get("regDate"))
                if parsed is not None:
                    candidates.append(parsed)
                break
    return max(candidates) if candidates else None


async def process_paper_cycle(
    store: Any,
    user_no: int,
    setup: Dict[str, Any],
    client: httpx.AsyncClient,
    timestamp: Optional[float] = None,
    excluded_markets: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    engine_version = int(setup["activeVer"])
    if engine_version not in SUPPORTED_ENGINE_VERSIONS:
        raise ValueError(
            f"시뮬레이터는 mtpond1~11만 지원합니다: activeVer={engine_version}"
        )
    now = time.time() if timestamp is None else timestamp
    events: List[Dict[str, Any]] = []
    exited_markets_this_cycle: set[str] = set()
    wallet_rows = await store.get_wallet(user_no)
    balances = _balances(wallet_rows)
    holdings = {
        market: volume
        for market, volume in balances.items()
        if market != "KRW" and volume > 0
    }
    average_prices = await store.get_average_prices(user_no)

    btc_candles = await fetch_candles(client, "KRW-BTC", 60, 25)
    btc_status, _ = evaluate_btc_health(btc_candles)
    patterns = await fetch_pattern_rows(client)
    tradable_markets = await fetch_tradable_markets(client)
    candidates = filter_candidates(
        engine_version,
        patterns,
        excluded_markets=excluded_markets,
        tradable_markets=tradable_markets,
    )
    volume_spike_candidates = select_volume_spike_candidates(candidates)
    prices = await fetch_prices(
        client,
        set(holdings) | {candidate["market"] for candidate in candidates},
    )
    states = await store.get_strategy_states(user_no, engine_version)
    candidate_volatility = {
        candidate["market"]: candidate["v30"] for candidate in candidates
    }

    for market, volume in list(holdings.items()):
        price = prices.get(market)
        average = _decimal(average_prices.get(market))
        if price is None or average <= 0:
            continue
        state = states.get(market)
        if state is None:
            entry_mode = "GRID" if (engine_version in (5, 6) and 1.2 <= candidate_volatility.get(market, 3.28) <= 3.0) else None
            state = create_position_state(
                engine_version,
                market,
                average,
                volume,
                now,
                setup=setup,
                entry_mode=entry_mode,
            )
            await store.save_strategy_state(user_no, engine_version, market, state)

        v30 = candidate_volatility.get(market, 3.28)
        if engine_version == 4 and not state.get("defense_mode"):
            v4_params = get_strategy_params(4, setup)
            pnl_pct = (price - average) / average * Decimal("100")
            if pnl_pct <= Decimal(str(v4_params["waterStepPct"])):
                state["defense_mode"] = True
                await store.save_strategy_state(user_no, engine_version, market, state)

        exit_action = evaluate_exit(
            engine_version,
            state,
            price,
            average,
            volume,
            setup,
            v30=v30,
        )
        if exit_action:
            executed = await store.execute_trade(
                user_no,
                market,
                float(price),
                float(exit_action["volume"]),
                exit_action["action"],
            )
            if executed:
                exited_markets_this_cycle.add(market)
                cooldown_sec = (
                    COOLDOWN_SL_SEC
                    if "STOP" in str(exit_action["reason"])
                    else COOLDOWN_TP_SEC
                )
                _paper_cooldowns[(user_no, engine_version, market)] = now + cooldown_sec
                events.append(
                    {
                        "market": market,
                        "action": "SELL",
                        "reason": exit_action["reason"],
                    }
                )
                if (engine_version == 7 and exit_action["reason"] == "TIER1_TAKE_PROFIT") or (
                    1 <= engine_version <= 6 and exit_action["reason"] == "LADDER_TP1"
                ):
                    state["tier1_done"] = True
                    await store.save_strategy_state(user_no, engine_version, market, state)
                elif engine_version == 8 and exit_action.get("tranche_id") is not None:
                    for tranche in state.get("tranches", []):
                        if tranche.get("id") == exit_action["tranche_id"]:
                            tranche["status"] = "DONE"
                            tranche["done_ts"] = now

                refreshed = _balances(await store.get_wallet(user_no))
                if refreshed.get(market, Decimal("0")) <= Decimal("0.00000001"):
                    await store.delete_strategy_state(user_no, engine_version, market)
                else:
                    await store.save_strategy_state(user_no, engine_version, market, state)
                continue

        if engine_version == 6 and int(state.get("pyramid_count", 0)) < 1:
            v6_params = get_strategy_params(6, setup)
            pnl_pct = (price - average) / average * Decimal("100")
            pyramid_pct = Decimal(str(v6_params["pyramidingPct"]))
            if pyramid_pct > 0 and pnl_pct >= pyramid_pct:
                pyr_amount = _decimal(setup.get("initAmt")) * Decimal("0.5")
                wallet_now = _balances(await store.get_wallet(user_no))
                krw_now = wallet_now.get("KRW", Decimal("0"))
                eq_now = krw_now + sum(
                    (amt * prices.get(c, Decimal("0")) for c, amt in wallet_now.items() if c != "KRW"),
                    Decimal("0"),
                )
                if pyr_amount > 0 and krw_now - eq_now * _engine_reserve_ratio(6, setup) >= pyr_amount:
                    if await store.execute_trade(user_no, market, float(price), float(pyr_amount / price), "BUY"):
                        upd_wallet = _balances(await store.get_wallet(user_no))
                        upd_vol = upd_wallet.get(market, Decimal("0"))
                        upd_avg = _decimal((await store.get_average_prices(user_no)).get(market))
                        entry_ts = float(state.get("entry_ts", now))
                        state = create_position_state(6, market, upd_avg, upd_vol, now, setup=setup, entry_mode=state.get("mode"))
                        state["entry_ts"] = entry_ts
                        state["pyramid_count"] = 1
                        await store.save_strategy_state(user_no, engine_version, market, state)
                        events.append({"market": market, "action": "BUY", "reason": "PYRAMID_ADD"})
                        continue

        should_probe_rebound = should_add_buy(
            engine_version,
            state,
            price,
            average,
            volume,
            setup,
            btc_status,
            rebound_confirmed=True,
            timestamp=now,
            v30=v30,
        )
        if not should_probe_rebound:
            continue
        if engine_version in (1, 2, 3, 4, 7, 9, 10, 11, 12):
            trend_candles = await fetch_candles(client, market, 15, 22)
            trend_ok, _ = evaluate_15m_uptrend(trend_candles)
            if not trend_ok:
                continue
        rebound_candles = await fetch_candles(client, market, 3, 8)
        rebound_ok, _ = evaluate_3m_reversal(rebound_candles)
        if not rebound_ok:
            continue

        add_amount = (
            calculate_engine9_next_buy_amount(setup, int(state.get("buy_count", 1)))
            if engine_version in (9, 10, 11, 12)
            else _decimal(setup.get("addAmt"))
        )
        wallet = _balances(await store.get_wallet(user_no))
        krw_balance = wallet.get("KRW", Decimal("0"))
        total_equity = krw_balance + sum(
            (amount * prices.get(coin, Decimal("0")) for coin, amount in wallet.items() if coin != "KRW"),
            Decimal("0"),
        )
        reserve_ratio = _engine_reserve_ratio(engine_version, setup)
        if add_amount <= 0 or krw_balance - total_equity * reserve_ratio < add_amount:
            continue

        old_volume = volume
        if not await store.execute_trade(
            user_no,
            market,
            float(price),
            float(add_amount / price),
            "BUY",
        ):
            continue
        updated_wallet = _balances(await store.get_wallet(user_no))
        updated_volume = updated_wallet.get(market, Decimal("0"))
        updated_average = _decimal((await store.get_average_prices(user_no)).get(market))
        buy_count = int(state.get("buy_count", 1)) + 1
        if 1 <= engine_version <= 6:
            entry_ts = float(state.get("entry_ts", now))
            v_params = get_strategy_params(engine_version, setup)
            was_defense = bool(state.get("defense_mode"))
            was_pyramid = int(state.get("pyramid_count", 0))
            state = create_position_state(
                engine_version,
                market,
                updated_average,
                updated_volume,
                now,
                setup=setup,
                entry_mode=state.get("mode"),
            )
            state["entry_ts"] = entry_ts
            state["buy_count"] = buy_count
            state["defense_mode"] = was_defense
            state["pyramid_count"] = was_pyramid
            if engine_version in (2, 3, 4) and v_params["rescueEnabled"] == "Y":
                state["rescue_active"] = True
        elif engine_version == 7:
            state = create_position_state(
                engine_version,
                market,
                updated_average,
                updated_volume,
                now,
            )
            state["buy_count"] = buy_count
        elif engine_version in (9, 10, 11, 12):
            entry_ts = float(state.get("entry_ts", now))
            state = create_position_state(
                engine_version,
                market,
                updated_average,
                updated_volume,
                now,
            )
            state["entry_ts"] = entry_ts
            state["buy_count"] = buy_count
            state["last_buy_price"] = str(price)
            state["last_buy_ts"] = now
        else:
            tranche = create_position_state(
                engine_version,
                market,
                price,
                updated_volume - old_volume,
                now,
            )["tranches"][0]
            tranche["id"] = max(
                (int(item.get("id", 0)) for item in state.get("tranches", [])),
                default=0,
            ) + 1
            state.setdefault("tranches", []).append(tranche)
            state["buy_count"] = buy_count
            state["last_buy_price"] = str(price)
            state["last_buy_ts"] = now
        await store.save_strategy_state(user_no, engine_version, market, state)
        events.append({"market": market, "action": "BUY", "reason": "STRATEGY_ADD"})

    wallet = _balances(await store.get_wallet(user_no))
    holdings = {
        market: volume
        for market, volume in wallet.items()
        if market != "KRW" and volume > 0
    }
    max_coins = int(setup.get("maxCoincnt", 5))
    init_amount = _decimal(setup.get("initAmt"))
    krw_balance = wallet.get("KRW", Decimal("0"))
    total_equity = krw_balance + sum(
        (amount * prices.get(market, Decimal("0")) for market, amount in holdings.items()),
        Decimal("0"),
    )
    reserve_ratio = _engine_reserve_ratio(engine_version, setup)
    spendable = max(Decimal("0"), krw_balance - total_equity * reserve_ratio)
    can_enter_new = engine_version not in (1, 4, 5, 6, 9) or btc_status == "NORMAL"

    entry_candidates = (
        volume_spike_candidates
        if (volume_spike_candidates or engine_version not in (1, 3, 4, 5, 6))
        else candidates
    )

    if can_enter_new and len(holdings) < max_coins and spendable >= init_amount:
        for candidate in entry_candidates:
            market = candidate["market"]
            price = prices.get(market)
            if (
                price is None
                or market in holdings
                or market in exited_markets_this_cycle
                or _paper_cooldowns.get((user_no, engine_version, market), 0.0) > now
            ):
                continue
            if engine_version in (1, 4, 5, 6, 9):
                trend_candles = await fetch_candles(client, market, 15, 22)
                trend_ok, _ = evaluate_15m_uptrend(trend_candles)
                if not trend_ok:
                    continue
                rebound_candles = await fetch_candles(client, market, 3, 8)
                rebound_ok, _ = evaluate_3m_reversal(rebound_candles)
                if not rebound_ok:
                    continue
            volume = init_amount / price
            if not await store.execute_trade(
                user_no,
                market,
                float(price),
                float(volume),
                "BUY",
            ):
                continue
            updated_wallet = _balances(await store.get_wallet(user_no))
            actual_volume = updated_wallet.get(market, Decimal("0"))
            average = _decimal((await store.get_average_prices(user_no)).get(market))
            entry_mode = (
                "GRID"
                if (engine_version in (5, 6) and 1.2 <= candidate.get("v30", 3.28) <= 3.0)
                else None
            )
            state = create_position_state(
                engine_version,
                market,
                average,
                actual_volume,
                now,
                setup=setup,
                entry_mode=entry_mode,
            )
            await store.save_strategy_state(user_no, engine_version, market, state)
            events.append(
                {
                    "market": market,
                    "action": "BUY",
                    "reason": "VOLUME_SPIKE_EXPERIMENT",
                }
            )
            break

    if engine_version in (11, 12) and not events:
        v_params = get_strategy_params(engine_version, setup)
        stagnant_sec = float(v_params.get("stagnantMinutes", STAGNANT_DEFAULT_MINUTES)) * 60.0
        max_extra_buys = (
            max(1, int(v_params.get("stagnantMaxBuyCount", STAGNANT_DEFAULT_MAX_BUY_COUNT)))
            if engine_version == 12
            else None
        )
        last_trade_ts = await _get_last_trade_timestamp(store, user_no, engine_version, states)
        if last_trade_ts is not None and (now - last_trade_ts) >= stagnant_sec:
            min_reserve_ratio = max(Decimal("0.20"), _engine_reserve_ratio(engine_version, setup))
            wallet = _balances(await store.get_wallet(user_no))
            holdings = {
                market: volume
                for market, volume in wallet.items()
                if market != "KRW" and volume > 0
            }
            krw_balance = wallet.get("KRW", Decimal("0"))
            total_equity = krw_balance + sum(
                (amount * prices.get(market, Decimal("0")) for market, amount in holdings.items()),
                Decimal("0"),
            )
            spendable = max(Decimal("0"), krw_balance - total_equity * min_reserve_ratio)
            if init_amount > 0 and spendable >= init_amount:
                bought_count = 0
                for candidate in candidates:
                    if max_extra_buys is not None and bought_count >= max_extra_buys:
                        break
                    if spendable < init_amount:
                        break
                    market = candidate["market"]
                    price = prices.get(market)
                    if (
                        price is None
                        or price <= 0
                        or market in holdings
                        or market in exited_markets_this_cycle
                        or _paper_cooldowns.get((user_no, engine_version, market), 0.0) > now
                    ):
                        continue
                    volume = init_amount / price
                    if not await store.execute_trade(
                        user_no,
                        market,
                        float(price),
                        float(volume),
                        "BUY",
                    ):
                        continue
                    updated_wallet = _balances(await store.get_wallet(user_no))
                    actual_volume = updated_wallet.get(market, Decimal("0"))
                    average = _decimal((await store.get_average_prices(user_no)).get(market))
                    state = create_position_state(
                        engine_version,
                        market,
                        average,
                        actual_volume,
                        now,
                        setup=setup,
                    )
                    await store.save_strategy_state(user_no, engine_version, market, state)
                    events.append(
                        {
                            "market": market,
                            "action": "BUY",
                            "reason": "STAGNANT_RESERVE_BUY",
                        }
                    )
                    bought_count += 1
                    holdings = {
                        c: v for c, v in updated_wallet.items() if c != "KRW" and v > 0
                    }
                    krw_balance = updated_wallet.get("KRW", Decimal("0"))
                    total_equity = krw_balance + sum(
                        (amount * prices.get(c, Decimal("0")) for c, amount in holdings.items()),
                        Decimal("0"),
                    )
                    spendable = max(Decimal("0"), krw_balance - total_equity * min_reserve_ratio)

    if events:
        _paper_last_trade_ts[(user_no, engine_version)] = now
    return events
