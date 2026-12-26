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

def check_candle(row):
    spot = float(row["Close"])
    ema9, ema20 = float(row["EMA_9"]), float(row["EMA_20"])
    roc, rsi = float(row["ROC_12"]), float(row["RSI_14"])
    macd_l, macd_s, macd_h = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"]), float(row["MACD_HIST"])
    atr = float(row["ATR_14"])
    candle_size = float(row["High"] - row["Low"])

    if not (15 <= atr <= 40) or candle_size > (2 * atr):
        return ""
    if (spot > ema9 > ema20) and (roc > 0.15) and (55 <= rsi <= 68) and (macd_l > macd_s and macd_h > 0):
        return "CALL"
    if (spot < ema9 < ema20) and (roc < -0.15) and (32 <= rsi <= 45) and (macd_l < macd_s and macd_h < 0):
        return "PUT"
    return ""

def run_20day_backtest():
    df = yf.download("^NSEI", period="20d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["ROC_12"] = ta.roc(df["Close"], length=12)
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["MACD_HIST"] = macd["MACDh_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    df["SIGNAL"] = [check_candle(row) for _, row in df.iterrows()]

    results = []
    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    current_day = None
    net_r = 0.0

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        t = ts.time()

        # Reset armed state at the start of each new trading day
        if ts.date() != current_day:
            current_day = ts.date()
            armed = {"CALL": True, "PUT": True}

        # Re-arm only after price pulls back to touch/cross 20 EMA
        if float(row["Low"]) <= float(row["EMA_20"]):
            armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_20"]):
            armed["PUT"] = True

        in_morning = datetime.time(9, 45) <= t <= datetime.time(11, 45)
        in_afternoon = datetime.time(13, 30) <= t <= datetime.time(14, 20)
        if not (in_morning or in_afternoon):
            continue

        sig = row["SIGNAL"]
        if sig != "" and armed[sig]:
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
            strike = get_recommended_strike(spot, sig, ts.weekday())

            same_day_rest = df.iloc[i+1:]
            same_day_rest = same_day_rest[same_day_rest.index.date == ts.date()]
            outcome = "Open at Close"
            for _, future_row in same_day_rest.iterrows():
                hi, lo = float(future_row["High"]), float(future_row["Low"])
                if is_call:
                    if lo <= sl:
                        outcome = "SL Hit (-1R)"
                        net_r -= 1.0
                        break
                    if hi >= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        net_r += r_reward
                        break
                else:
                    if hi >= sl:
                        outcome = "SL Hit (-1R)"
                        net_r -= 1.0
                        break
                    if lo <= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        net_r += r_reward
                        break

            line = f"- {ts.strftime('%b %d %H:%M')} {sig} | {spot:.0f} | {strike} -> {outcome}"
            print(line)
            results.append(line)

    if results:
        wins = sum(1 for r in results if "Target Hit" in r)
        losses = sum(1 for r in results if "SL Hit" in r)
        closed = wins + losses
        win_rate = round((wins / closed) * 100, 1) if closed > 0 else 0
        header = (
            f"20-Day Nifty Backtest ({len(results)} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\n"
            f"Net R-Multiple: {net_r:+.1f}R\n\n"
        )
        # Show summary + most recent 25 trades so Telegram message stays clean
        report = header + "\n".join(results[-25:])
    else:
        report = "20-Day Nifty Backtest: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_20day_backtest()
