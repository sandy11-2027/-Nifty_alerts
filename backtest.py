import os
import datetime
import pytz
import requests
import yfinance as yf
import pandas as pd
import pandas_ta as ta

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")


def send_telegram_alert(message):
    print("\n--- TELEGRAM BACKTEST REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets.")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)


def get_recommended_strike(spot_price, direction, weekday):
    atm_strike = round(spot_price / 50) * 50
    if weekday in (0, 1, 4):   # Mon, Tue, Fri -> ATM
        step, tag = 0, "ATM"
    elif weekday == 2:         # Wednesday -> 1-Step ITM
        step, tag = 50, "1-Step ITM"
    else:                      # Thursday -> 2-Step ITM
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"


def check_candle(row):
    open_p = float(row["Open"])
    high_p = float(row["High"])
    low_p = float(row["Low"])
    spot = float(row["Close"])

    ema9, ema36, ema72 = float(row["EMA_9"]), float(row["EMA_36"]), float(row["EMA_72"])
    ema9_prev, ema36_prev, ema72_prev = (
        float(row["EMA_9_PREV"]),
        float(row["EMA_36_PREV"]),
        float(row["EMA_72_PREV"]),
    )
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    atr = float(row["ATR_14"])

    if pd.isna(ema72_prev) or pd.isna(atr):
        return "", ""

    candle_range = high_p - low_p
    if candle_range <= 0:
        return "", ""

    ema_spread = abs(ema9 - ema36) >= (0.15 * atr)
    min_slope = 0.03 * atr
    ema_rising = ((ema9 - ema9_prev) > min_slope) and (ema36 >= ema36_prev)
    ema_falling = ((ema9_prev - ema9) > min_slope) and (ema36 <= ema36_prev)
    not_overextended = abs(spot - ema36) <= (2.2 * atr)

    strong_bull_body = (spot - open_p) >= (0.40 * candle_range)
    strong_bear_body = (open_p - spot) >= (0.40 * candle_range)

    bull_crossover = (ema9 > ema36) and (row["BARS_SINCE_BULL_CROSS"] <= 6)
    bear_crossover = (ema9 < ema36) and (row["BARS_SINCE_BEAR_CROSS"] <= 6)

    if (
        (spot > ema72)
        and (spot > ema9 > ema36)
        and ema_rising
        and (macd_l > macd_s)
        and strong_bull_body
        and not_overextended
    ):
        if bull_crossover:
            return "CALL", "CROSSOVER"
        if ema_spread:
            return "CALL", "TREND"

    if (
        (spot < ema72)
        and (spot < ema9 < ema36)
        and ema_falling
        and (macd_l < macd_s)
        and strong_bear_body
        and not_overextended
    ):
        if bear_crossover:
            return "PUT", "CROSSOVER"
        if ema_spread:
            return "PUT", "TREND"

    return "", ""


def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_36"] = ta.ema(df["Close"], length=36)
    df["EMA_72"] = ta.ema(df["Close"], length=72)

    df["EMA_9_PREV"] = df["EMA_9"].shift(1)
    df["EMA_36_PREV"] = df["EMA_36"].shift(1)
    df["EMA_72_PREV"] = df["EMA_72"].shift(1)

    bull_cross = (df["EMA_9"] > df["EMA_36"]) & (df["EMA_9_PREV"] <= df["EMA_36_PREV"])
    bear_cross = (df["EMA_9"] < df["EMA_36"]) & (df["EMA_9_PREV"] >= df["EMA_36_PREV"])

    df["BARS_SINCE_BULL_CROSS"] = bull_cross.groupby(bull_cross.cumsum()).cumcount()
    df.loc[~bull_cross & (bull_cross.cumsum() == 0), "BARS_SINCE_BULL_CROSS"] = 999

    df["BARS_SINCE_BEAR_CROSS"] = bear_cross.groupby(bear_cross.cumsum()).cumcount()
    df.loc[~bear_cross & (bear_cross.cumsum() == 0), "BARS_SINCE_BEAR_CROSS"] = 999

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results = []
    monthly_r = {}
    armed = {"CALL": True, "PUT": True}
    banned_dir = {"CALL": False, "PUT": False}
    current_day = None
    daily_sl_count = 0
    daily_trade_count = 0
    crossover_trade_used = False
    active_trade_exit_ts = None
    net_r = 0.0

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        t = ts.time()
        weekday = ts.weekday()
        month_key = ts.strftime("%b %Y")
        monthly_r.setdefault(month_key, 0.0)

        if ts.date() != current_day:
            current_day = ts.date()
            armed = {"CALL": True, "PUT": True}
            banned_dir = {"CALL": False, "PUT": False}
            daily_sl_count = 0
            daily_trade_count = 0
            crossover_trade_used = False
            active_trade_exit_ts = None

        if active_trade_exit_ts is not None and ts <= active_trade_exit_ts:
            continue

        if float(row["Low"]) <= float(row["EMA_9"]):
            armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_9"]):
            armed["PUT"] = True

        in_session = datetime.time(9, 40) <= t <= datetime.time(14, 30)
        if not in_session or daily_trade_count >= 3:
            continue

        sig, setup_type = check_candle(row)
        if sig == "":
            continue

        is_valid_crossover = (setup_type == "CROSSOVER") and (not crossover_trade_used)
        is_valid_trend = (
            (setup_type == "TREND")
            and armed[sig]
            and (not banned_dir[sig])
            and (daily_sl_count < 2)
        )

        if not (is_valid_crossover or is_valid_trend):
            continue

        armed[sig] = False
        daily_trade_count += 1
        if setup_type == "CROSSOVER":
            crossover_trade_used = True
            banned_dir[sig] = False

        is_call = (sig == "CALL")
        spot = float(row["Close"])
        atr = float(row["ATR_14"])
        risk_pts = 1.5 * atr

        is_morning = t < datetime.time(12, 0)
        target_mult = 3.0 if is_morning else 2.25
        r_reward = 2.0 if is_morning else 1.5

        sl = round(spot - risk_pts, 2) if is_call else round(spot + risk_pts, 2)
        target = round(spot + (target_mult * atr), 2) if is_call else round(spot - (target_mult * atr), 2)
        strike = get_recommended_strike(spot, sig, weekday)

        same_day_rest = df.iloc[i + 1:]
        same_day_rest = same_day_rest[same_day_rest.index.date == ts.date()]

        outcome = ""
        exit_ts = ts

        for f_ts, future_row in same_day_rest.iterrows():
            hi, lo = float(future_row["High"]), float(future_row["Low"])
            exit_ts = f_ts

            if is_call:
                if lo <= sl:
                    outcome = "SL Hit (-1.0R)"
                    net_r -= 1.0
                    monthly_r[month_key] -= 1.0
                    daily_sl_count += 1
                    banned_dir[sig] = True
                    break
                if hi >= target:
                    outcome = f"Target Hit (+{r_reward:.1f}R)"
                    net_r += r_reward
                    monthly_r[month_key] += r_reward
                    break
            else:
                if hi >= sl:
                    outcome = "SL Hit (-1.0R)"
                    net_r -= 1.0
                    monthly_r[month_key] -= 1.0
                    daily_sl_count += 1
                    banned_dir[sig] = True
                    break
                if lo <= target:
                    outcome = f"Target Hit (+{r_reward:.1f}R)"
                    net_r += r_reward
                    monthly_r[month_key] += r_reward
                    break

        if outcome == "":
            if not same_day_rest.empty:
                eod_close = float(same_day_rest.iloc[-1]["Close"])
                exit_ts = same_day_rest.index[-1]
            else:
                eod_close = spot

            pnl_pts = (eod_close - spot) if is_call else (spot - eod_close)
            eod_r = round(pnl_pts / risk_pts, 2)
            net_r += eod_r
            monthly_r[month_key] += eod_r
            outcome = f"EOD Close @{eod_close:.0f} ({eod_r:+.2f}R)"

        active_trade_exit_ts = exit_ts

        tag = "XO" if setup_type == "CROSSOVER" else "TR"
        line = f"- {ts.strftime('%b %d %H:%M')} [{tag}] {sig} | {spot:.0f} (SL:{sl:.0f} TP:{target:.0f}) | {strike} -> {outcome}"
        print(line)
        results.append(line)

    if results:
        wins = sum(1 for r in results if "Target Hit" in r or "(+" in r)
        losses = sum(1 for r in results if "SL Hit" in r or "(-" in r)
        total = len(results)
        win_rate = round((wins / total) * 100, 1) if total > 0 else 0
        month_summary = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        header = (
            f"60-Day EMA(9/36/72)+MACD ({total} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\n"
            f"Net R-Multiple: {net_r:+.1f}R\n"
            f"By Month: {month_summary}\n\n"
            f"Last 20 Trades:\n"
        )
        report = header + "\n".join(results[-20:])
    else:
        report = "60-Day EMA(9/36/72)+MACD: 0 signals found."

    send_telegram_alert(report)


if __name__ == "__main__":
    run_60day_backtest()
