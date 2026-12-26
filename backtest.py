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
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)

def get_recommended_strike(spot_price, direction, weekday):
    atm_strike = round(spot_price / 50) * 50
    if weekday in (0, 1, 4):
        step, tag = 0, "ATM"
    elif weekday == 2:
        step, tag = 50, "1-Step ITM"
    else:
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"

def check_candle(row, orb_high, orb_low):
    spot = float(row["Close"])
    ema9, ema20 = float(row["EMA_9"]), float(row["EMA_20"])
    rsi, rsi_prev = float(row["RSI_14"]), float(row["RSI_PREV"])
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    atr = float(row["ATR_14"])
    adx = float(row["ADX_14"])

    if pd.isna(rsi_prev) or pd.isna(adx) or orb_high is None or orb_low is None:
        return ""

    # Filter 1: ADX > 20 confirms a real trend (blocks flat sideways chop)
    if adx <= 20:
        return ""

    # Filter 2: Require 0.35 * ATR buffer beyond ORB High/Low to avoid 2-point fakeouts
    buffer = 0.35 * atr

    if (spot > ema9 > ema20) and (spot > orb_high + buffer) and (30 < rsi < 70) and (rsi > rsi_prev) and (macd_l > macd_s):
        return "CALL"
    if (spot < ema9 < ema20) and (spot < orb_low - buffer) and (30 < rsi < 70) and (rsi < rsi_prev) and (macd_l < macd_s):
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

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["RSI_14"] = ta.rsi(df["Close"], length=14)
    df["RSI_PREV"] = df["RSI_14"].shift(1)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    adx_df = ta.adx(df["High"], df["Low"], df["Close"], length=14)
    df["ADX_14"] = adx_df["ADX_14"]

    orb_levels = {}
    for day, group in df.groupby(df.index.date):
        orb_candles = group[(group.index.time >= datetime.time(9, 15)) & (group.index.time < datetime.time(9, 30))]
        if not orb_candles.empty:
            orb_levels[day] = (float(orb_candles["High"].max()), float(orb_candles["Low"].min()))
        else:
            orb_levels[day] = (None, None)

    results = []
    monthly_r = {}
    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    banned_dir = {"CALL": False, "PUT": False}
    current_day = None
    daily_sl_count = 0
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

        if float(row["Low"]) <= float(row["EMA_20"]):
            armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_20"]):
            armed["PUT"] = True

        # Filter 3: On Thursday Expiry (weekday == 3), cut morning entries at 10:15 AM
        morning_end = datetime.time(10, 15) if weekday == 3 else datetime.time(11, 45)
        in_morning = datetime.time(9, 45) <= t <= morning_end
        in_afternoon = datetime.time(13, 45) <= t <= datetime.time(14, 20)

        if not (in_morning or in_afternoon) or daily_sl_count >= 2:
            continue

        orb_high, orb_low = orb_levels.get(ts.date(), (None, None))
        sig = check_candle(row, orb_high, orb_low)

        if sig != "" and armed[sig] and not banned_dir[sig]:
            if last_signal_time[sig] is not None:
                if (ts - last_signal_time[sig]).total_seconds() / 60.0 < 30:
                    continue

            last_signal_time[sig] = ts
            armed[sig] = False
            is_call = (sig == "CALL")
            spot = float(row["Close"])
            atr = float(row["ATR_14"])

            target_mult = 3.0 if in_morning else 2.25
            r_reward = 2.0 if in_morning else 1.5
            sl = round(spot - (1.5 * atr), 2) if is_call else round(spot + (1.5 * atr), 2)
            target = round(spot + (target_mult * atr), 2) if is_call else round(spot - (target_mult * atr), 2)
            strike = get_recommended_strike(spot, sig, weekday)

            same_day_rest = df.iloc[i+1:]
            same_day_rest = same_day_rest[same_day_rest.index.date == ts.date()]
            outcome = "Open at Close"
            for _, future_row in same_day_rest.iterrows():
                hi, lo = float(future_row["High"]), float(future_row["Low"])
                if is_call:
                    if lo <= sl:
                        outcome = "SL Hit (-1R)"
                        net_r -= 1.0
                        monthly_r[month_key] -= 1.0
                        daily_sl_count += 1
                        banned_dir[sig] = True
                        break
                    if hi >= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        net_r += r_reward
                        monthly_r[month_key] += r_reward
                        break
                else:
                    if hi >= sl:
                        outcome = "SL Hit (-1R)"
                        net_r -= 1.0
                        monthly_r[month_key] -= 1.0
                        daily_sl_count += 1
                        banned_dir[sig] = True
                        break
                    if lo <= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        net_r += r_reward
                        monthly_r[month_key] += r_reward
                        break

            line = f"- {ts.strftime('%b %d %H:%M')} {sig} | {spot:.0f} | {strike} -> {outcome}"
            print(line)
            results.append(line)

    if results:
        wins = sum(1 for r in results if "Target Hit" in r)
        losses = sum(1 for r in results if "SL Hit" in r)
        closed = wins + losses
        win_rate = round((wins / closed) * 100, 1) if closed > 0 else 0
        month_summary = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        header = (
            f"60-Day High-Precision Test ({len(results)} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\n"
            f"Net R-Multiple: {net_r:+.1f}R\n"
            f"By Month: {month_summary}\n\n"
            f"Last 20 Trades:\n"
        )
        report = header + "\n".join(results[-20:])
    else:
        report = "60-Day High-Precision Test: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
