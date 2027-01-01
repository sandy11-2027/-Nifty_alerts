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

    # Allow wider stretch (2.5x ATR) on fresh EMA_50 breakouts; keep strict 1.8x ATR otherwise
    fresh_50_cross = (open_p <= ema50 < spot) or (open_p >= ema50 > spot)
    max_stretch = 2.5 if fresh_50_cross else 1.8
    not_overextended = abs(spot - ema20) <= (max_stretch * atr)

    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull_body = (spot - open_p) >= (0.40 * candle_range)
    strong_bear_body = (open_p - spot) >= (0.40 * candle_range)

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
    df["EMA_50"] = ta.ema(df["Close"], length=50)

    df["EMA_9_PREV"] = df["EMA_9"].shift(1)
    df["EMA_20_PREV"] = df["EMA_20"].shift(1)
    df["EMA_50_PREV"] = df["EMA_50"].shift(1)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results = []
    monthly_r = {}
    cooldown_until = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    dir_sl_count = {"CALL": 0, "PUT": 0}
    current_day = None
    daily_trade_count = 0
    total_daily_sl = 0
    net_r = 0.0
    active_trade = None  # Blocks overlapping trades

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        t = ts.time()
        weekday = ts.weekday()
        month_key = ts.strftime("%b %Y")
        monthly_r.setdefault(month_key, 0.0)

        # Reset daily states
        if ts.date() != current_day:
            current_day = ts.date()
            armed = {"CALL": True, "PUT": True}
            cooldown_until = {"CALL": None, "PUT": None}
            dir_sl_count = {"CALL": 0, "PUT": 0}
            daily_trade_count = 0
            total_daily_sl = 0
            active_trade = None

        # 1. Manage open trade first (SL, Target, or 15:15 Square-Off)
        if active_trade is not None:
            hi, lo, close_p = float(row["High"]), float(row["Low"]), float(row["Close"])
            trade_dir = active_trade["dir"]
            is_call = trade_dir == "CALL"
            sl = active_trade["sl"]
            target = active_trade["target"]
            r_reward = active_trade["r_reward"]
            risk_pts = active_trade["risk_pts"]
            entry_spot = active_trade["entry_spot"]

            closed_outcome = None
            r_change = 0.0

            if is_call and lo <= sl:
                closed_outcome = "SL Hit (-1.0R)"
                r_change = -1.0
            elif not is_call and hi >= sl:
                closed_outcome = "SL Hit (-1.0R)"
                r_change = -1.0
            elif is_call and hi >= target:
                closed_outcome = f"Target Hit (+{r_reward:.1f}R)"
                r_change = r_reward
            elif not is_call and lo <= target:
                closed_outcome = f"Target Hit (+{r_reward:.1f}R)"
                r_change = r_reward
            elif t >= datetime.time(15, 15):
                pnl_pts = (close_p - entry_spot) if is_call else (entry_spot - close_p)
                r_change = round(pnl_pts / risk_pts, 2) if risk_pts > 0 else 0.0
                closed_outcome = f"15:15 Close ({r_change:+.2f}R)"

            if closed_outcome is not None:
                net_r += r_change
                monthly_r[month_key] += r_change
                if "SL Hit" in closed_outcome:
                    dir_sl_count[trade_dir] += 1
                    total_daily_sl += 1
                    cooldown_until[trade_dir] = ts + datetime.timedelta(minutes=30)

                line = (
                    f"- {active_trade['entry_ts'].strftime('%b %d %H:%M')} {trade_dir} | "
                    f"{entry_spot:.0f} (SL:{sl:.0f} TP:{target:.0f}) | "
                    f"{active_trade['strike']} -> {closed_outcome}"
                )
                print(line)
                results.append(line)
                active_trade = None

        # 2. Re-arm on CURRENT candle
        if not pd.isna(row["EMA_9"]):
            if float(row["Low"]) <= float(row["EMA_9"]):
                armed["CALL"] = True
            if float(row["High"]) >= float(row["EMA_9"]):
                armed["PUT"] = True

        # 3. Skip new entries if trade open, daily trade cap (5), or total daily SL cap (3) reached
        in_session = datetime.time(9, 40) <= t <= datetime.time(14, 20)
        if (
            active_trade is not None
            or not in_session
            or daily_trade_count >= 5
            or total_daily_sl >= 3
        ):
            continue

        sig = check_candle(row)

        if sig != "" and armed[sig]:
            # Ban ONLY this direction if it already failed twice today; opposite direction stays open
            if dir_sl_count[sig] >= 2:
                continue
            if cooldown_until[sig] is not None and ts < cooldown_until[sig]:
                continue

            armed[sig] = False
            daily_trade_count += 1
            is_call = (sig == "CALL")

            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            is_morning = t < datetime.time(12, 0)
            target_mult = 3.0 if is_morning else 2.25
            r_reward = 2.0 if is_morning else 1.5
            risk_pts = 1.5 * atr

            sl = round(spot - risk_pts, 2) if is_call else round(spot + risk_pts, 2)
            target = round(spot + (target_mult * atr), 2) if is_call else round(spot - (target_mult * atr), 2)
            strike = get_recommended_strike(spot, sig, weekday)

            active_trade = {
                "dir": sig,
                "entry_ts": ts,
                "entry_spot": spot,
                "sl": sl,
                "target": target,
                "risk_pts": risk_pts,
                "r_reward": r_reward,
                "strike": strike,
            }

    if results:
        wins = sum(1 for r in results if ("Target Hit" in r or ("15:15 Close (+" in r and "+0.00R" not in r)))
        losses = sum(1 for r in results if ("SL Hit" in r or "15:15 Close (-" in r))
        closed = wins + losses
        win_rate = round((wins / closed) * 100, 1) if closed > 0 else 0
        month_summary = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        header = (
            f"60-Day Live-Synced EMA+MACD ({len(results)} Signals)\n"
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
