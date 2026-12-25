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
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets!")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)


def get_recommended_strike(spot_price, direction, weekday):
    atm_strike = round(spot_price / 50) * 50
    if weekday in (0, 1, 4) : # Mon, Tue, Fri -> ATM
        step, tag = 0, "ATM"
    elif weekday == 2:         # Wednesday -> 1-Step ITM
        step, tag = 50, "1-Step ITM"
    else:                      # Thursday -> 2-Step ITM
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"

def run_backtest(target_date_str="2026-12-24"):
    print(f"--- Running 5-Min Nifty Momentum Replay for {target_date_str} ---")
    df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched from Yahoo Finance.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Convert index to IST
    df.index = df.index.tz_convert(IST)

    # Calculate the 5 Indicators
    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["ROC_12"] = ta.roc(df["Close"], length=12)
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["MACD_HIST"] = macd["MACDh_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    # Filter rows for the requested date
    day_df = df[df.index.strftime("%Y-%m-%d") == target_date_str]
    signals_found = []

    for timestamp, c in day_df.iterrows():
        t = timestamp.time()
        in_morning = datetime.time(9, 45) <= t <= datetime.time(12, 0)
        in_afternoon = datetime.time(13, 30) <= t <= datetime.time(15, 15)
        if not (in_morning or in_afternoon):
            continue

        spot = float(c["Close"])
        ema9, ema20 = float(c["EMA_9"]), float(c["EMA_20"])
        roc, rsi = float(c["ROC_12"]), float(c["RSI_14"])
        macd_l, macd_s, macd_h = float(c["MACD_LINE"]), float(c["MACD_SIGNAL"]), float(c["MACD_HIST"])
        atr = float(c["ATR_14"])
        candle_size = float(c["High"] - c["Low"])

        if not (15 <= atr <= 40) or candle_size > (2 * atr):
            continue

        call_pass = (spot > ema9 > ema20) and (roc > 0.15) and (55 <= rsi <= 70) and (macd_l > macd_s and macd_h > 0)
        put_pass = (spot < ema9 < ema20) and (roc < -0.15) and (30 <= rsi <= 45) and (macd_l < macd_s and macd_h < 0)

        if call_pass or put_pass:
            direction = "CALL" if call_pass else "PUT"
            strike = get_recommended_strike(spot, direction, timestamp.weekday())
            sl = round(spot - (1.5 * atr), 2) if call_pass else round(spot + (1.5 * atr), 2)
            target = round(spot + (3.0 * atr), 2) if call_pass else round(spot - (3.0 * atr), 2)

            summary = (
                f"[{timestamp.strftime('%H:%M IST')}] {direction} | Spot: {spot:.2f} | "
                f"Strike: {strike} | SL: {sl} | Target: {target} | "
                f"ROC: {roc:.2f}% | RSI: {rsi:.1f} | MACD_H: {macd_h:.2f} | ATR: {atr:.1f}"
            )
            print(summary)
            signals_found.append(summary)

    if not signals_found:
        print("No candles passed all 5 filters on this date.")
        send_telegram_alert(f"📊 *Replay ({target_date_str}):* 0 signals passed all 5 filters.")
    else:
        report = f"📊 *Nifty Replay ({target_date_str}) — {len(signals_found)} Passing Candles:*\n\n" + "\n".join(signals_found[:10])
        send_telegram_alert(report)

if __name__ == "__main__":
    run_backtest("2026-12-24")
