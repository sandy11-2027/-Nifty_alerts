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
    for i in range(0, len(message), 3500):
        chunk = message[i:i + 3500]
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": chunk}
        res = requests.post(url, json=payload, timeout=10)
        print("Telegram response:", res.status_code)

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
        return None
    if (spot > ema9 > ema20) and (roc > 0.15) and (55 <= rsi <= 70) and (macd_l > macd_s and macd_h > 0):
        return "CALL"
    if (spot < ema9 < ema20) and (roc < -0.15) and (30 <= rsi <= 45) and (macd_l < macd_s and macd_h < 0):
        return "PUT"
    return None

def run_weekly_backtest():
    df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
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
    df["PREV_SIGNAL"] = df["SIGNAL"].shift(1)

    results = []
    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        t = ts.time()

        in_morning = datetime.time(9, 45) <= t <= datetime.time(12, 0)
        in_afternoon = datetime.time(13, 30) <= t <= datetime.time(15, 15)
        if not (in_morning or in_afternoon):
            continue

        sig = row["SIGNAL"]
        if sig and sig != row["PREV_SIGNAL"]:
            is_call = (sig == "CALL")
            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            sl = round(spot - (1.5 * atr), 2) if is_call else round(spot + (1.5 * atr), 2)
            target = round(spot + (3.0 * atr), 2) if is_call else round(spot - (3.0 * atr), 2)
            strike = get_recommended_strike(spot, sig, ts.weekday())

            # Check remaining candles on the same day to see if Target or SL hit first
            same_day_rest = df.iloc[i+1:]
            same_day_rest = same_day_rest[same_day_rest.index.date == ts.date()]
            outcome = "⏳ Open at Close"
            for _, future_row in same_day_rest.iterrows():
                hi, lo = float(future_row["High"]), float(future_row["Low"])
                if is_call:
                    if lo <= sl:
                        outcome = "❌ SL Hit"
                        break
                    if hi >= target:
                        outcome = "✅ Target Hit"
                        break
                else:
                    if hi >= sl:
                        outcome = "❌ SL Hit"
                        break
                    if lo <= target:
                        outcome = "✅ Target Hit"
                        break

            line = f"• `{ts.strftime('%b %d %H:%M')}` *{sig}* | Spot `{spot:.0f}` | `{strike}` → *{outcome}*"
            print(line)
            results.append(line)

        

        if results:
            wins = sum(1 for r in results if "Target Hit" in r)
            losses = sum(1 for r in results if "SL Hit" in r)
            closed = wins + losses
            win_rate = round((wins / closed) * 100, 1) if closed > 0 else 0
            header = (
            f"📊 5-Day Nifty Backtest ({len(results)} Signals)\n"
            f"✅ Wins: {wins} | ❌ Losses: {losses} | Win Rate: {win_rate}%\n\n"
            )
            report = header + "\n".join(results)
            else:
            report = "📊 5-Day Nifty Backtest: 0 fresh signals found."
            send_telegram_alert(report)

if __name__ == "__main__":
    run_weekly_backtest()

