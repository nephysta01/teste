import os
import time
import logging
from datetime import datetime, timezone

import ccxt
import pandas as pd

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

TIMEFRAMES_CONTEXT = ["1M", "1w", "1d", "4h", "1h"]
ENTRY_TIMEFRAME = "15m"
SYMBOL = os.getenv("BINANCE_SYMBOL", "BTC/USDT")
RISK_PCT = 0.02


def create_exchange() -> ccxt.binance:
    return ccxt.binance({
        "apiKey": os.getenv("BINANCE_API_KEY"),
        "secret": os.getenv("BINANCE_API_SECRET"),
        "enableRateLimit": True,
        "options": {
            "defaultType": "future",
            "adjustForTimeDifference": True,
        },
    })


def get_ohlcv(exchange: ccxt.Exchange, symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
    for attempt in range(3):
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df
        except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
            logging.warning("fetch_ohlcv failed (%s/%s): %s", attempt + 1, 3, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch OHLCV for {symbol} {timeframe}")


def find_pivots(df: pd.DataFrame, window: int = 5) -> tuple[list[int], list[int]]:
    highs = []
    lows = []
    half = window // 2
    for idx in range(half, len(df) - half):
        window_slice = df.iloc[idx - half : idx + half + 1]
        high = df.loc[idx, "high"]
        low = df.loc[idx, "low"]
        if high == window_slice["high"].max():
            highs.append(idx)
        if low == window_slice["low"].min():
            lows.append(idx)
    return highs, lows


def _line_value(m: float, c: float, x: int) -> float:
    return (m * x) + c


def _validate_line(df: pd.DataFrame, start: int, end: int, m: float, c: float, kind: str) -> bool:
    for idx in range(start + 1, end):
        line_val = _line_value(m, c, idx)
        body_high = max(df.loc[idx, "open"], df.loc[idx, "close"])
        body_low = min(df.loc[idx, "open"], df.loc[idx, "close"])
        if kind == "resistance" and body_high > line_val:
            return False
        if kind == "support" and body_low < line_val:
            return False
    return True


def generate_ray_trendlines(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pivot_highs, pivot_lows = find_pivots(df)
    action_line = None
    safety_line = None

    for idx in range(len(pivot_highs) - 1, 0, -1):
        recent = pivot_highs[idx]
        for prev_idx in range(idx - 1, -1, -1):
            previous = pivot_highs[prev_idx]
            if recent == previous:
                continue
            m = (df.loc[recent, "high"] - df.loc[previous, "high"]) / (recent - previous)
            if m >= 0:
                continue
            c = df.loc[recent, "high"] - (m * recent)
            if _validate_line(df, previous, recent, m, c, "resistance"):
                action_line = (m, c)
                break
        if action_line:
            break

    for idx in range(len(pivot_lows) - 1, 0, -1):
        recent = pivot_lows[idx]
        for prev_idx in range(idx - 1, -1, -1):
            previous = pivot_lows[prev_idx]
            if recent == previous:
                continue
            m = (df.loc[recent, "low"] - df.loc[previous, "low"]) / (recent - previous)
            if m <= 0:
                continue
            c = df.loc[recent, "low"] - (m * recent)
            if _validate_line(df, previous, recent, m, c, "support"):
                safety_line = (m, c)
                break
        if safety_line:
            break

    if not action_line or not safety_line:
        raise RuntimeError("Unable to generate valid trendlines")

    return {"action": action_line, "safety": safety_line}


def calculate_position_size(balance: float, entry_price: float, stop_price: float) -> float:
    risk_per_unit = entry_price - stop_price
    if risk_per_unit <= 0:
        raise ValueError("Invalid risk per unit; stop price must be below entry price")
    position_size = (balance * RISK_PCT) / risk_per_unit
    return max(position_size, 0.0)


def execute_trade(exchange: ccxt.Exchange, symbol: str, side: str, amount: float) -> dict:
    for attempt in range(3):
        try:
            return exchange.create_market_order(symbol, side, amount)
        except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
            logging.warning("order placement failed (%s/%s): %s", attempt + 1, 3, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError("Failed to execute trade")


def place_stop_loss(exchange: ccxt.Exchange, symbol: str, side: str, stop_price: float, amount: float) -> dict:
    params = {
        "stopPrice": exchange.price_to_precision(symbol, stop_price),
        "closePosition": False,
        "workingType": "MARK_PRICE",
    }
    return exchange.create_order(symbol, "STOP_MARKET", side, amount, None, params)


def cancel_order(exchange: ccxt.Exchange, order_id: str, symbol: str) -> None:
    try:
        exchange.cancel_order(order_id, symbol)
    except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
        logging.warning("cancel order failed: %s", exc)


def log_context_trends(exchange: ccxt.Exchange, symbol: str) -> None:
    for timeframe in TIMEFRAMES_CONTEXT:
        df = get_ohlcv(exchange, symbol, timeframe, limit=300)
        trends = generate_ray_trendlines(df)
        action_m, _ = trends["action"]
        safety_m, _ = trends["safety"]
        logging.info(
            "Context %s trend slopes | action: %.6f | safety: %.6f",
            timeframe,
            action_m,
            safety_m,
        )


def seconds_until_next_bar(interval_minutes: int = 15) -> int:
    now = datetime.now(timezone.utc)
    total_seconds = (interval_minutes * 60)
    elapsed = (now.minute % interval_minutes) * 60 + now.second
    return max(total_seconds - elapsed, 1)


def main_loop() -> None:
    exchange = create_exchange()
    log_context_trends(exchange, SYMBOL)

    in_position = False
    stop_order_id = None
    position_size = 0.0

    while True:
        try:
            df = get_ohlcv(exchange, SYMBOL, ENTRY_TIMEFRAME, limit=300)
            trends = generate_ray_trendlines(df)
            action_m, action_c = trends["action"]
            safety_m, safety_c = trends["safety"]

            signal_idx = len(df) - 2
            current_idx = len(df) - 1
            action_value = _line_value(action_m, action_c, signal_idx)
            safety_value = _line_value(safety_m, safety_c, signal_idx)
            last_close = df.loc[signal_idx, "close"]

            if not in_position and last_close > action_value:
                balance = exchange.fetch_balance()["total"].get("USDT", 0)
                entry_price = last_close
                position_size = calculate_position_size(balance, entry_price, safety_value)
                if position_size <= 0:
                    raise RuntimeError("Calculated position size is non-positive")
                execute_trade(exchange, SYMBOL, "buy", position_size)
                stop_order = place_stop_loss(exchange, SYMBOL, "sell", safety_value, position_size)
                stop_order_id = stop_order.get("id")
                in_position = True
                logging.info("Entered long at %.2f size %.6f", entry_price, position_size)

            if in_position:
                new_safety = _line_value(safety_m, safety_c, current_idx)
                if stop_order_id:
                    cancel_order(exchange, stop_order_id, SYMBOL)
                stop_order = place_stop_loss(exchange, SYMBOL, "sell", new_safety, position_size)
                stop_order_id = stop_order.get("id")
                current_close = df.loc[current_idx, "close"]
                if current_close < new_safety:
                    execute_trade(exchange, SYMBOL, "sell", position_size)
                    in_position = False
                    stop_order_id = None
                    position_size = 0.0
                    logging.info("Exited long at %.2f", current_close)
        except Exception as exc:
            logging.error("main loop error: %s", exc)

        sleep_seconds = seconds_until_next_bar(15)
        logging.info("Sleeping for %s seconds", sleep_seconds)
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    main_loop()
