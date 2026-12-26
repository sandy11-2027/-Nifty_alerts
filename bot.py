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
    if weekday in (0, 1, 4):   # Mon, Tue, Fri -> ATM
        step, tag = 0, "ATM"
    elif weekday == 2:         # Wednesday -> 1-Step ITM
        step, tag = 50, "1-Step ITM"
    else:                      # Thursday -> 2-Step ITM
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"

def check_candle(row, orb_high, orb_low):
    spot = float(row["Close"])
    ema9, ema20 = float(row["EMA_9"]), float(row["EMA_20"])
    rsi, rsi_prev = float(row["RSI_14"]), float(row["RSI_PREV"])
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    adx = float(row["ADX_14"])

    if pd.isna(rsi_prev) or pd.isna(adx) or orb_high is None or orb_low is None:
        return ""
    if adx <= 18:
        return ""
    if (spot > ema9 > ema20) and (spot > orb_high) and (30 < rsi < 70) and (rsi > rsi_prev) and (macd_l > macd_s):
        return "CALL"
    if (spot < ema9 < ema20) and (spot < orb_low) and (30 < rsi < 70) and (rsi < rsi_prev) and (macd_l < macd_s):
        return "PUT"
    return ""

def run_check():
    now_ist = datetime.datetime.now(IST)
    weekday = now_ist.weekday()
    if weekday >= 5:
        print("Weekend - market closed.")
        return

    t = now_ist.time()
    morning_end = datetime.time(10, 15) if weekday == 3 else datetime.time(11, 45)
    in_morning = datetime.time(9, 45) <= t <= morning_end
    in_afternoon = datetime.time(13, 45) <= t <= datetime.time(14, 20)
    if not (in_morning or in_afternoon):
        print("Outside trading session window.")
        return

    df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if df.empty or len(df) < 35:
        print("Not enough data fetched.")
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

    today_df = df.iloc[:-1]
    today_df = today_df[today_df.index.date == now_ist.date()]
    if len(today_df) < 4:
        return

    orb_candles = today_df[(today_df.index.time >= datetime.time(9, 15)) & (today_df.index.time < datetime.time(9, 30))]
    if orb_candles.empty:
        return
    orb_high = float(orb_candles["High"].max())
    orb_low = float(orb_candles["Low"].min())

    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    banned_dir = {"CALL": False, "PUT": False}
    daily_sl_count = 0
    open_trades = []
    triggered_today = None

    for idx in range(len(today_df)):
        row = today_df.iloc[idx]
        ts = today_df.index[idx]
        rt = ts.time()
        hi, lo = float(row["High"]), float(row["Low"])

        still_open = []
        for tr in open_trades:
            if tr["dir"] == "CALL":
                if lo <= tr["sl"]:
                    daily_sl_count += 1
                    banned_dir["CALL"] = True
                elif hi < tr["target"]:
                    still_open.append(tr)
            else:
                if hi >= tr["sl"]:
                    daily_sl_count += 1
                    banned_dir["PUT"] = True
                elif lo > tr["target"]:
                    still_open.append(tr)
        open_trades = still_open

        if lo <= float(row["EMA_20"]):
            armed["CALL"] = True
        if hi >= float(row["EMA_20"]):
            armed["PUT"] = True

        m_win = datetime.time(9, 45) <= rt <= morning_end
        a_win = datetime.time(13, 45) <= rt <= datetime.time(14, 20)
        if not (m_win or a_win) or daily_sl_count >= 2:
            continue

        sig = check_candle(row, orb_high, orb_low)
        if sig != "" and armed[sig] and not banned_dir[sig]:
            if last_signal_time[sig] is not None and (ts - last_signal_time[sig]).total_seconds() / 60.0 < 30:
                continue

            last_signal_time[sig] = ts
            armed[sig] = False
            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            t_mult = 3.0 if m_win else 2.25
            sl = round(spot - (1.5 * atr), 2) if sig == "CALL" else round(spot + (1.5 * atr), 2)
            target = round(spot + (t_mult * atr), 2) if sig == "CALL" else round(spot - (t_mult * atr), 2)

            open_trades.append({"dir": sig, "sl": sl, "target": target})

            if idx == len(today_df) - 1:
                triggered_today = (sig, row, sl, target, orb_high, orb_low)

    if triggered_today:
        direction, c, sl, target, orb_h, orb_l = triggered_today
        is_call = (direction == "CALL")
        emoji = "🟢" if is_call else "🔴"

        spot = float(c["Close"])
        ema9, ema20 = float(c["EMA_9"]), float(c["EMA_20"])
        rsi, adx = float(c["RSI_14"]), float(c["ADX_14"])
        macd_l, macd_s = float(c["MACD_LINE"]), float(c["MACD_SIGNAL"])
        atr = float(c["ATR_14"])
        strike = get_recommended_strike(spot, direction, weekday)

        msg = (
            f"{emoji} NIFTY {direction} BALANCED (SLs: {daily_sl_count}/2)\n"
            f"Spot: {spot:.2f} | Buy: {strike}\n"
            f"Spot SL: {sl} | Target: {target}\n\n"
            f"- ORB (15m): {orb_l:.1f} - {orb_h:.1f} | ADX: {adx:.1f}\n"
            f"- EMA: 9 ({ema9:.1f}) {'>' if is_call else '<'} 20 ({ema20:.1f})\n"
            f"- RSI (14): {rsi:.1f} ({'Rising' if is_call else 'Falling'})\n"
            f"- MACD: {macd_l:.2f} {'>' if is_call else '<'} Signal {macd_s:.2f}\n"
            f"- ATR (14): {atr:.1f} pts"
        )
        send_telegram_alert(msg)
    else:
        print(f"No new signal. Daily SLs used: {daily_sl_count}/2")

if __name__ == "__main__":
    run_check()
