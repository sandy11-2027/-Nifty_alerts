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

def check_candle(row):
    open_p = float(row["Open"])
    high_p = float(row["High"])
    low_p = float(row["Low"])
    spot = float(row["Close"])

    ema9, ema36, ema72 = float(row["EMA_9"]), float(row["EMA_36"]), float(row["EMA_72"])
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    atr = float(row["ATR_14"])

    if pd.isna(ema72) or pd.isna(atr):
        return ""

    # 1. Overextension cap (1.8 ATR from EMA 36)
    not_overextended = abs(spot - ema36) <= (1.8 * atr)

    # 2. Option A: >= 25% body OR closing in the top/bottom 30% of the bar in trend direction
    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull_body = (spot > open_p) and (
        ((spot - open_p) >= (0.25 * candle_range))
        or ((spot - low_p) >= (0.70 * candle_range))
    )
    strong_bear_body = (spot < open_p) and (
        ((open_p - spot) >= (0.25 * candle_range))
        or ((high_p - spot) >= (0.70 * candle_range))
    )

    # 3. EMA 9/36/72 + MACD Confluence (with 0.15 ATR breakout buffer at EMA 72)
    if (
        (spot >= ema72 - (0.15 * atr))
        and (spot > ema9 > ema36)
        and (macd_l > macd_s)
        and strong_bull_body
        and not_overextended
    ):
        return "CALL"

    if (
        (spot <= ema72 + (0.15 * atr))
        and (spot < ema9 < ema36)
        and (macd_l < macd_s)
        and strong_bear_body
        and not_overextended
    ):
        return "PUT"

    return ""

def run_check():
    now_ist = datetime.datetime.now(IST)
    weekday = now_ist.weekday()
    if weekday >= 5:
        print("Weekend - market closed.")
        return

    # Live Nifty session check: Monday to Friday, 09:45 to 14:25 IST (buffer for 14:20 candle close)
    t = now_ist.time()
    if not (datetime.time(9, 45) <= t <= datetime.time(14, 25)):
        print("Outside trading session window (09:45 - 14:25 IST).")
        return

    # Fetch 20 days of 5m data so EMA 72 is fully warmed up
    df = yf.download("^NSEI", period="20d", interval="5m", progress=False)
    if df.empty or len(df) < 80:
        print("Not enough data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

    # Filter strictly to regular NSE session hours (09:15 to 15:30 IST)
    df = df[(df.index.time >= datetime.time(9, 15)) & (df.index.time <= datetime.time(15, 30))]

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_36"] = ta.ema(df["Close"], length=36)
    df["EMA_72"] = ta.ema(df["Close"], length=72)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    # Drop only the currently forming incomplete candle (if < 295 seconds old)
    if (now_ist - df.index[-1]).total_seconds() < 295:
        df = df.iloc[:-1]

    today_df = df[df.index.date == now_ist.date()]
    if today_df.empty:
        print("No closed candles for today yet.")
        return

    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    sl_timestamps = {"CALL": [], "PUT": []}
    daily_trade_count = 0
    open_trades = []
    triggered_today = None

    for idx in range(len(today_df)):
        row = today_df.iloc[idx]
        ts = today_df.index[idx]
        rt = ts.time()
        hi, lo = float(row["High"]), float(row["Low"])

        # 1. Update open trades on current closed candle (SL checked before Target)
        still_open = []
        for tr in open_trades:
            if tr["dir"] == "CALL":
                if lo <= tr["sl"]:
                    sl_timestamps["CALL"].append(ts)
                elif hi < tr["target"]:
                    still_open.append(tr)
            else:
                if hi >= tr["sl"]:
                    sl_timestamps["PUT"].append(ts)
                elif lo > tr["target"]:
                    still_open.append(tr)
        open_trades = still_open

        # 2. Re-arm on pullback to EMA 9 (only when no trade is currently open in that direction)
        if not any(tr["dir"] == "CALL" for tr in open_trades):
            if lo <= float(row["EMA_9"]):
                armed["CALL"] = True

        if not any(tr["dir"] == "PUT" for tr in open_trades):
            if hi >= float(row["EMA_9"]):
                armed["PUT"] = True

        # 3. Entry window: 09:45 to 14:20 IST, up to 5 trades/day
        in_session = datetime.time(9, 45) <= rt <= datetime.time(14, 20)
        if not in_session or daily_trade_count >= 5:
            continue

        sig = check_candle(row)
        if sig != "":
            # Prevent overlapping trades in the same direction
            if any(tr["dir"] == sig for tr in open_trades):
                continue

            # Check armed state and max 2 Stop Losses per direction
            dir_sls = sl_timestamps[sig]
            if not armed[sig] or len(dir_sls) >= 2:
                continue

            # Enforce 30-minute cooldown after a realized Stop Loss in the same direction
            if dir_sls and (ts - max(dir_sls)).total_seconds() / 60.0 < 30:
                continue

            # Enforce 15-minute general cooldown between entries in the same direction
            if last_signal_time[sig] is not None and (ts - last_signal_time[sig]).total_seconds() / 60.0 < 15:
                continue

            last_signal_time[sig] = ts
            armed[sig] = False
            daily_trade_count += 1

            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            is_morning = rt < datetime.time(12, 0)
            t_mult = 3.0 if is_morning else 2.25
            r_reward = 2.0 if is_morning else 1.5

            sl = round(spot - (1.5 * atr), 2) if sig == "CALL" else round(spot + (1.5 * atr), 2)
            target = round(spot + (t_mult * atr), 2) if sig == "CALL" else round(spot - (t_mult * atr), 2)

            open_trades.append({"dir": sig, "sl": sl, "target": target})

            # Trigger alert if signal fired on either of the last 2 closed candles (protects against GitHub cron delay)
            if idx >= len(today_df) - 2:
                triggered_today = (sig, row, sl, target, r_reward, ts, daily_trade_count, len(sl_timestamps[sig]))

    if triggered_today:
        direction, c, sl, target, r_reward, candle_ts, trade_num, dir_sl_count = triggered_today
        is_call = (direction == "CALL")
        emoji = "🟢" if is_call else "🔴"

        spot = float(c["Close"])
        ema9, ema36, ema72 = float(c["EMA_9"]), float(c["EMA_36"]), float(c["EMA_72"])
        macd_l, macd_s = float(c["MACD_LINE"]), float(c["MACD_SIGNAL"])
        atr = float(c["ATR_14"])
        strike = get_recommended_strike(spot, direction, weekday)

        msg = (
            f"{emoji} NIFTY {direction} SIGNAL ({candle_ts.strftime('%H:%M')} IST)\n"
            f"Trade: #{trade_num}/5 | {direction} SLs: {dir_sl_count}/2\n"
            f"Spot: {spot:.2f} | Buy: {strike}\n"
            f"Spot SL: {sl} (-1R) | Target: {target} (+{r_reward}R)\n\n"
            f"- EMA 72 Level: {ema72:.1f} ({'Above/Near' if is_call else 'Below/Near'} EMA 72)\n"
            f"- EMA 9/36: {ema9:.1f} {'>' if is_call else '<'} {ema36:.1f}\n"
            f"- MACD: {macd_l:.2f} {'>' if is_call else '<'} Signal {macd_s:.2f}\n"
            f"- ATR (14): {atr:.1f} pts"
        )
        send_telegram_alert(msg)
    else:
        print(
            f"No new signal at {today_df.index[-1].strftime('%H:%M')} IST. "
            f"Trades today: {daily_trade_count}/5 | "
            f"SLs (CALL/PUT): {len(sl_timestamps['CALL'])}/{len(sl_timestamps['PUT'])}"
        )

if __name__ == "__main__":
    run_check()
