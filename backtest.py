import os, datetime, pytz, requests, yfinance as yf, pandas as pd, pandas_ta as ta

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(message):
    print(message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}, timeout=10)

def get_recommended_strike(spot_price, direction, weekday):
    atm = round(spot_price / 50) * 50
    step, tag = (0, "ATM") if weekday in (0, 1, 4) else ((50, "1-Step ITM") if weekday == 2 else (100, "2-Step ITM"))
    strike = atm - step if direction == "CALL" else atm + step
    return f"{strike} {'CE' if direction == 'CALL' else 'PE'} ({tag})"

def check_candle(row):
    open_p, high_p, low_p, spot = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    ema9, ema20, ema72 = float(row["EMA_9"]), float(row["EMA_20"]), float(row["EMA_72"])
    ema9_prev, ema20_prev = float(row["EMA_9_PREV"]), float(row["EMA_20_PREV"])
    macd_l, macd_s, atr = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"]), float(row["ATR_14"])

    if pd.isna(ema72) or pd.isna(ema20_prev) or pd.isna(atr):
        return ""

    min_slope = 0.04 * atr
    ema_rising = ((ema9 - ema9_prev) > min_slope) and (ema20 > ema20_prev)
    ema_falling = ((ema9_prev - ema9) > min_slope) and (ema20 < ema20_prev)
    not_overextended = abs(spot - ema20) <= (1.8 * atr)

    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull = (spot - open_p) >= (0.40 * candle_range)
    strong_bear = (open_p - spot) >= (0.40 * candle_range)

    if (spot > ema72) and (spot > ema9 > ema20) and ema_rising and (macd_l > macd_s) and strong_bull and not_overextended:
        return "CALL"
    if (spot < ema72) and (spot < ema9 < ema20) and ema_falling and (macd_l < macd_s) and strong_bear and not_overextended:
        return "PUT"
    return ""

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)
    df = df[(df.index.time >= datetime.time(9, 15)) & (df.index.time <= datetime.time(15, 30))]

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_20"] = ta.ema(df["Close"], length=20)
    df["EMA_72"] = ta.ema(df["Close"], length=72)
    df["EMA_9_PREV"] = df["EMA_9"].shift(1)
    df["EMA_20_PREV"] = df["EMA_20"].shift(1)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"], df["MACD_SIGNAL"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results, trade_rs, monthly_r, open_trades = [], [], {}, []
    current_day = None
    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    banned_dir = {"CALL": False, "PUT": False}
    daily_sl_count = daily_trade_count = 0

    for i in range(1, len(df)):
        row, ts, rt, weekday = df.iloc[i], df.index[i], df.index[i].time(), df.index[i].weekday()
        hi, lo = float(row["High"]), float(row["Low"])

        if ts.date() != current_day:
            if open_trades and current_day is not None:
                prev_close = float(df.iloc[i - 1]["Close"])
                for tr in open_trades:
                    r_val = round((prev_close - tr["spot"]) / tr["risk"] if tr["dir"] == "CALL" else (tr["spot"] - prev_close) / tr["risk"], 2)
                    trade_rs.append(r_val)
                    monthly_r[tr["m"]] += r_val
                    results.append(f"- {tr['ts'].strftime('%b %d %H:%M')} {tr['dir']} | {tr['spot']:.0f} (SL:{tr['sl']:.0f} TP:{tr['tp']:.0f}) | {tr['strike']} -> 15:30 Exit ({r_val:+.2f}R @ {prev_close:.0f})")

            current_day = ts.date()
            last_signal_time = {"CALL": None, "PUT": None}
            armed = {"CALL": True, "PUT": True}
            banned_dir = {"CALL": False, "PUT": False}
            daily_sl_count = daily_trade_count = 0
            open_trades = []

        m_key = ts.strftime("%b %Y")
        monthly_r.setdefault(m_key, 0.0)

        still_open = []
        for tr in open_trades:
            is_c = tr["dir"] == "CALL"
            if (is_c and lo <= tr["sl"]) or (not is_c and hi >= tr["sl"]):
                daily_sl_count += 1
                banned_dir[tr["dir"]] = True
                trade_rs.append(-1.0)
                monthly_r[tr["m"]] -= 1.0
                results.append(f"- {tr['ts'].strftime('%b %d %H:%M')} {tr['dir']} | {tr['spot']:.0f} (SL:{tr['sl']:.0f} TP:{tr['tp']:.0f}) | {tr['strike']} -> SL Hit (-1.0R @ {ts.strftime('%H:%M')})")
            elif (is_c and hi >= tr["tp"]) or (not is_c and lo <= tr["tp"]):
                trade_rs.append(tr["r"])
                monthly_r[tr["m"]] += tr["r"]
                results.append(f"- {tr['ts'].strftime('%b %d %H:%M')} {tr['dir']} | {tr['spot']:.0f} (SL:{tr['sl']:.0f} TP:{tr['tp']:.0f}) | {tr['strike']} -> Target Hit (+{tr['r']:.1f}R @ {ts.strftime('%H:%M')})")
            else:
                still_open.append(tr)
        open_trades = still_open

        if lo <= float(row["EMA_9"]):
            armed["CALL"] = True
        if hi >= float(row["EMA_9"]):
            armed["PUT"] = True

        if not (datetime.time(9, 40) <= rt <= datetime.time(14, 20)) or daily_sl_count >= 2 or daily_trade_count >= 3:
            continue

        sig = check_candle(row)
        if sig and armed[sig] and not banned_dir[sig]:
            if last_signal_time[sig] and (ts - last_signal_time[sig]).total_seconds() / 60.0 < 15:
                continue
            last_signal_time[sig] = ts
            armed[sig] = False
            daily_trade_count += 1

            spot, atr = float(row["Close"]), float(row["ATR_14"])
            risk = 1.5 * atr
            is_am = rt < datetime.time(12, 0)
            t_mult, r_rew = (3.0, 2.0) if is_am else (2.25, 1.5)
            sl = round(spot - risk, 2) if sig == "CALL" else round(spot + risk, 2)
            tp = round(spot + (t_mult * atr), 2) if sig == "CALL" else round(spot - (t_mult * atr), 2)
            open_trades.append({"dir": sig, "spot": spot, "risk": risk, "sl": sl, "tp": tp, "r": r_rew, "strike": get_recommended_strike(spot, sig, weekday), "ts": ts, "m": m_key})

    if open_trades:
        last_close = float(df.iloc[-1]["Close"])
        for tr in open_trades:
            r_val = round((last_close - tr["spot"]) / tr["risk"] if tr["dir"] == "CALL" else (tr["spot"] - last_close) / tr["risk"], 2)
            trade_rs.append(r_val)
            monthly_r[tr["m"]] += r_val
            results.append(f"- {tr['ts'].strftime('%b %d %H:%M')} {tr['dir']} | {tr['spot']:.0f} (SL:{tr['sl']:.0f} TP:{tr['tp']:.0f}) | {tr['strike']} -> 15:30 Exit ({r_val:+.2f}R @ {last_close:.0f})")

    if results:
        total, wins, losses = len(trade_rs), sum(1 for r in trade_rs if r > 0), sum(1 for r in trade_rs if r < 0)
        win_rate = round((wins / total) * 100, 1)
        m_str = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        report = f"60-Day Original Bot (EMA 9/20/72) ({total} Signals)\nWins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\nNet R-Multiple: {sum(trade_rs):+.1f}R\nBy Month: {m_str}\n\nLast 20 Trades:\n" + "\n".join(results[-20:])
    else:
        report = "60-Day Original Bot (EMA 9/20/72): 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
