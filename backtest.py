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

    ema9, ema20, ema50 = float(row["EMA_9"]), float(row["EMA_20"]), float(row["EMA_50"])
    ema9_prev, ema20_prev, ema50_prev = (
        float(row["EMA_9_PREV"]),
        float(row["EMA_20_PREV"]),
        float(row["EMA_50_PREV"]),
    )
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    atr = float(row["ATR_14"])

    if pd.isna(ema50_prev) or pd.isna(atr):
        return ""

    min_slope = 0.04 * atr
    ema_rising = ((ema9 - ema9_prev) > min_slope) and (ema20 > ema20_prev)
    ema_falling = ((ema9_prev - ema9) > min_slope) and (ema20 < ema20_prev)

    not_overextended = abs(spot - ema20) <= (1.8 * atr)

    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull_body = (spot - open_p) >= (0.40 * candle_range)
    strong_bear_body = (open_p - spot) >= (0.40 * candle_range)

    # Allow breakout candles closing within 0.15 ATR of EMA 50
    if (
        (spot >= ema50 - (0.15 * atr))
        and (spot > ema9 > ema20)
        and ema_rising
        and (macd_l > macd_s)
        and strong_bull_body
        and not_overextended
    ):
        return "CALL"

    if (
        (spot <= ema50 + (0.15 * atr))
        and (spot < ema9 < ema20)
        and ema_falling
        and (macd_l < macd_s)
        and strong_bear_body
        and not_overextended
    ):
        return "PUT"

    return ""

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

    # Filter strictly to regular NSE session hours (09:15 to 15:30 IST)
    df = df[(df.index.time >= datetime.time(9, 15)) & (df.index.time <= datetime.time(15, 30))]

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["EMA_50"] = ta.ema(df["Close"], length=50)

    df["EMA_9_PREV"] = df["EMA_9"].shift(1)
    df["EMA_20_PREV"] = df["EMA_20"].shift(1)
    df["EMA_50_PREV"] = df["EMA_50"].shift(1)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results = []
    trade_rs = []
    monthly_r = {}
    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    dir_sl_count = {"CALL": 0, "PUT": 0}
    current_day = None
    daily_sl_count = 0
    daily_trade_count = 0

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
            dir_sl_count = {"CALL": 0, "PUT": 0}
            daily_sl_count = 0
            daily_trade_count = 0

        if float(row["Low"]) <= float(row["EMA_9"]):
            armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_9"]):
            armed["PUT"] = True

        # Entry window: 09:45 to 14:20 IST, max 3 total SLs & max 5 trades/day
        in_session = datetime.time(9, 45) <= t <= datetime.time(14, 20)
        if not in_session or daily_sl_count >= 3 or daily_trade_count >= 5:
            continue

        sig = check_candle(row)

        # Ban direction only if 2 SLs occurred on that same side today
        if sig != "" and armed[sig] and dir_sl_count[sig] < 2:
            if last_signal_time[sig] is not None:
                if (ts - last_signal_time[sig]).total_seconds() / 60.0 < 15:
                    continue

            last_signal_time[sig] = ts
            armed[sig] = False
            daily_trade_count += 1
            is_call = (sig == "CALL")

            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            risk = 1.5 * atr
            is_morning = t < datetime.time(12, 0)
            target_mult = 3.0 if is_morning else 2.25
            r_reward = 2.0 if is_morning else 1.5

            sl = round(spot - risk, 2) if is_call else round(spot + risk, 2)
            target = round(spot + (target_mult * atr), 2) if is_call else round(spot - (target_mult * atr), 2)
            strike = get_recommended_strike(spot, sig, weekday)

            same_day_rest = df.iloc[i + 1:]
            same_day_rest = same_day_rest[
                (same_day_rest.index.date == ts.date())
                & (same_day_rest.index.time <= datetime.time(15, 30))
            ]

            trade_r = None
            outcome = ""

            for _, future_row in same_day_rest.iterrows():
                hi, lo = float(future_row["High"]), float(future_row["Low"])
                if is_call:
                    if lo <= sl:
                        trade_r = -1.0
                        outcome = "SL Hit (-1.0R)"
                        daily_sl_count += 1
                        dir_sl_count[sig] += 1
                        break
                    if hi >= target:
                        trade_r = r_reward
                        outcome = f"Target Hit (+{r_reward:.1f}R)"
                        break
                else:
                    if hi >= sl:
                        trade_r = -1.0
                        outcome = "SL Hit (-1.0R)"
                        daily_sl_count += 1
                        dir_sl_count[sig] += 1
                        break
                    if lo <= target:
                        trade_r = r_reward
                        outcome = f"Target Hit (+{r_reward:.1f}R)"
                        break

            # Force close at 15:30 IST
            if trade_r is None:
                if not same_day_rest.empty:
                    eod_close = float(same_day_rest.iloc[-1]["Close"])
                else:
                    eod_close = spot

                raw_r = (eod_close - spot) / risk if is_call else (spot - eod_close) / risk
                trade_r = round(raw_r, 2)
                outcome = f"15:30 Exit ({trade_r:+.2f}R @ {eod_close:.0f})"
                if trade_r <= -1.0:
                    daily_sl_count += 1
                    dir_sl_count[sig] += 1

            trade_rs.append(trade_r)
            monthly_r[month_key] += trade_r

            line = f"- {ts.strftime('%b %d %H:%M')} {sig} | {spot:.0f} (SL:{sl:.0f} TP:{target:.0f}) | {strike} -> {outcome}"
            print(line)
            results.append(line)

    if results:
        total = len(trade_rs)
        wins = sum(1 for r in trade_rs if r > 0)
        losses = sum(1 for r in trade_rs if r < 0)
        win_rate = round((wins / total) * 100, 1) if total > 0 else 0.0
        net_r = round(sum(trade_rs), 1)
        month_summary = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        header = (
            f"60-Day Live-Synced EMA+MACD ({total} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\n"
            f"Net R-Multiple: {net_r:+.1f}R\n"
            f"By Month: {month_summary}\n\n"
            f"Last 20 Trades:\n"
        )
        report = header + "\n".join(results[-20:])
    else:
        report = "60-Day Live-Synced EMA+MACD: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
