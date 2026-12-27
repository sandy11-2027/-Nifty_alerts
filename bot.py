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

    # 1. Zero-lag EMA 9/20 velocity + non-opposing EMA 50 slope (allows box breakouts like Dec 22 11:35)
    min_slope = 0.04 * atr
    ema_rising = ((ema9 - ema9_prev) > min_slope) and (ema20 > ema20_prev) and (ema50 >= ema50_prev)
    ema_falling = ((ema9_prev - ema9) > min_slope) and (ema20 < ema20_prev) and (ema50 <= ema50_prev)

    # 2. Relaxed overextension cap (1.8 ATR): allows strong morning impulse waves like Dec 22 09:40
    not_overextended = abs(spot - ema20) <= (1.8 * atr)

    # 3. Solid trigger candle body (>= 40% of candle range)
    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull_body = (spot - open_p) >= (0.40 * candle_range)
    strong_bear_body = (open_p - spot) >= (0.40 * candle_range)

    # 4. Full Chart-Verified Confluence
    if (
        (spot > ema50)
        and (spot > ema9 > ema20)
        and ema_rising
        and (macd_l > macd_s)
        and strong_bull_body
        and not_overextended
    ):
        return "CALL"

    if (
        (spot < ema50)
        and (spot < ema9 < ema20)
        and ema_falling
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

    # Live Nifty session check: Monday to Friday, 09:40 to 14:25 IST (buffer for 14:20 candle close)
    t = now_ist.time()
    if not (datetime.time(9, 40) <= t <= datetime.time(14, 25)):
        print("Outside trading session window (09:40 - 14:25 IST).")
        return

    # Fetch 15 days of 5m data so EMA 50 is fully warmed up
    df = yf.download("^NSEI", period="15d", interval="5m", progress=False)
    if df.empty or len(df) < 60:
        print("Not enough data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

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

    # Drop only the currently forming incomplete candle (if < 295 seconds old)
    if (now_ist - df.index[-1]).total_seconds() < 295:
        df = df.iloc[:-1]

    today_df = df[df.index.date == now_ist.date()]
    if today_df.empty:
        print("No closed candles for today yet.")
        return

    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    banned_dir = {"CALL": False, "PUT": False}
    daily_sl_count = 0
    daily_trade_count = 0
    open_trades = []
    triggered_today = None

    for idx in range(len(today_df)):
        row = today_df.iloc[idx]
        ts = today_df.index[idx]
        rt = ts.time()
        hi, lo = float(row["High"]), float(row["Low"])

        # Track intraday open trades to enforce daily SL cap (max 2) & direction ban on SL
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

        # Re-arm on pullback to EMA 9
        if lo <= float(row["EMA_9"]):
            armed["CALL"] = True
        if hi >= float(row["EMA_9"]):
            armed["PUT"] = True

        # Entry window: 09:40 to 14:20 IST across all weekdays (including Thursday)
        in_session = datetime.time(9, 40) <= rt <= datetime.time(14, 20)
        if not in_session or daily_sl_count >= 2 or daily_trade_count >= 3:
            continue

        sig = check_candle(row)
        if sig != "" and armed[sig] and not banned_dir[sig]:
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

            if idx == len(today_df) - 1:
                triggered_today = (sig, row, sl, target, r_reward, ts)

    if triggered_today:
        direction, c, sl, target, r_reward, candle_ts = triggered_today
        is_call = (direction == "CALL")
        emoji = "🟢" if is_call else "🔴"

        spot = float(c["Close"])
        ema9, ema20, ema50 = float(c["EMA_9"]), float(c["EMA_20"]), float(c["EMA_50"])
        macd_l, macd_s = float(c["MACD_LINE"]), float(c["MACD_SIGNAL"])
        atr = float(c["ATR_14"])
        strike = get_recommended_strike(spot, direction, weekday)

        msg = (
            f"{emoji} NIFTY {direction} SIGNAL ({candle_ts.strftime('%H:%M')} IST)\n"
            f"Trade: #{daily_trade_count}/3 | SLs: {daily_sl_count}/2\n"
            f"Spot: {spot:.2f} | Buy: {strike}\n"
            f"Spot SL: {sl} (-1R) | Target: {target} (+{r_reward}R)\n\n"
            f"- EMA 50 Trend: {ema50:.1f} ({'Rising/Flat' if is_call else 'Falling/Flat'})\n"
            f"- EMA 9/20: {ema9:.1f} {'>' if is_call else '<'} {ema20:.1f}\n"
            f"- MACD: {macd_l:.2f} {'>' if is_call else '<'} Signal {macd_s:.2f}\n"
            f"- ATR (14): {atr:.1f} pts"
        )
        send_telegram_alert(msg)
    else:
        print(
            f"No new signal at {today_df.index[-1].strftime('%H:%M')} IST. "
            f"Trades today: {daily_trade_count}/3 | SLs: {daily_sl_count}/2"
        )

if __name__ == "__main__":
    run_check()
