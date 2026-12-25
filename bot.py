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
    if weekday in (0, 1, 4):   # Mon, Tue, Fri -> ATM
        step, tag = 0, "ATM"
    elif weekday == 2:         # Wednesday -> 1-Step ITM
        step, tag = 50, "1-Step ITM"
    else:                      # Thursday -> 2-Step ITM
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"

def run_check():
    now_ist = datetime.datetime.now(IST)
    if now_ist.weekday() >= 5:
        return

    t = now_ist.time()
    in_morning = datetime.time(9, 45) <= t <= datetime.time(12, 0)
    in_afternoon = datetime.time(13, 30) <= t <= datetime.time(15, 15)
    if not (in_morning or in_afternoon):
        return

    # Fetch 5 days of 5-minute Nifty 50 data
    df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if df.empty or len(df) < 35:
        return

    # Flatten multi-index columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["ROC_12"] = ta.roc(df["Close"], length=12)
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["MACD_HIST"] = macd["MACDh_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    c = df.iloc[-2]  # Last completed 5-min candle
    spot = float(c["Close"])
    ema9, ema20 = float(c["EMA_9"]), float(c["EMA_20"])
    roc, rsi = float(c["ROC_12"]), float(c["RSI_14"])
    macd_l, macd_s, macd_h = float(c["MACD_LINE"]), float(c["MACD_SIGNAL"]), float(c["MACD_HIST"])
    atr = float(c["ATR_14"])
    candle_size = float(c["High"] - c["Low"])

    if not (15 <= atr <= 40) or candle_size > (2 * atr):
        return

    call_pass = (spot > ema9 > ema20) and (roc > 0.15) and (55 <= rsi <= 70) and (macd_l > macd_s and macd_h > 0)
    put_pass = (spot < ema9 < ema20) and (roc < -0.15) and (30 <= rsi <= 45) and (macd_l < macd_s and macd_h < 0)

    if call_pass or put_pass:
        direction = "CALL" if call_pass else "PUT"
        emoji = "🟢" if call_pass else "🔴"
        strike = get_recommended_strike(spot, direction, now_ist.weekday())
        sl = round(spot - (1.5 * atr), 2) if call_pass else round(spot + (1.5 * atr), 2)
        target = round(spot + (3.0 * atr), 2) if call_pass else round(spot - (3.0 * atr), 2)

        msg = (
            f"{emoji} *NIFTY {direction} MOMENTUM*\n"
            f"Spot: `{spot:.2f}` | Buy: *{strike}*\n"
            f"Spot SL: `{sl}` | Target: `{target}`\n\n"
            f"• *EMA:* `9 ({ema9:.1f}) {' > ' if call_pass else ' < '} 20 ({ema20:.1f})`\n"
            f"• *ROC (12):* `{roc:.2f}%` | *RSI:* `{rsi:.1f}`\n"
            f"• *MACD Hist:* `{macd_h:.2f}` | *ATR:* `{atr:.1f} pts`"
        )
        send_telegram_alert(msg)

if __name__ == "__main__":
    run_check()
