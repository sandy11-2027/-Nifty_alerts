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
    print("--- TELEGRAM BACKTEST REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets.")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    res = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}, timeout=10)
    print("Telegram response:", res.status_code, res.text)

def get_recommended_strike(spot_price, direction, weekday):
    atm = round(spot_price / 50) * 50
    step, tag = (0, "ATM") if weekday in (0, 1, 4) else ((50, "1-Step ITM") if weekday == 2 else (100, "2-Step ITM"))
    strike = atm - step if direction == "CALL" else atm + step
    return f"{strike} {'CE' if direction == 'CALL' else 'PE'} ({tag})"

def get_previous_swings(df, idx, direction, spot):
    lookback = df.iloc[max(0, idx - 60):idx]
    if direction == "CALL":
        h = lookback["High"].values
        pivots = sorted({round(float(h[j]), 0) for j in range(1, len(h) - 1) if h[j] > h[j - 1] and h[j] > h[j + 1] and h[j] > spot})[:2]
    else:
        l = lookback["Low"].values
        pivots = sorted({round(float(l[j]), 0) for j in range(1, len(l) - 1) if l[j] < l[j - 1] and l[j] < l[j + 1] and l[j] < spot}, reverse=True)[:2]
    s1 = f"{pivots[0]:.0f}" if len(pivots) >= 1 else "N/A"
    s2 = f"{pivots[1]:.0f}" if len(pivots) >= 2 else "N/A"
    return s1, s2

def check_candle(row, is_first_trade):
    hi, lo, spot = float(row["High"]), float(row["Low"]), float(row["Close"])
    e9, e21, e72 = float(row["EMA_9"]), float(row["EMA_21"]), float(row["EMA_72"])
    e9_1, e21_1, e9_2, e21_2 = float(row["E9_1"]), float(row["E21_1"]), float(row["E9_2"]), float(row["E21_2"])
    ml, ms = float(row["MACD_L"]), float(row["MACD_S"])
    ml_1, ms_1, ml_2, ms_2 = float(row["ML_1"]), float(row["MS_1"]), float(row["ML_2"]), float(row["MS_2"])

    if pd.isna(e72) or pd.isna(e21_2) or pd.isna(ms_2) or pd.isna(row["ATR_14"]):
        return "", ""

    if (e9 > e21) and (spot > e72) and (ml > ms):
        cross = ((e9_1 <= e21_1) and (e9 > e21)) or ((e9_2 <= e21_2) and (e9_1 > e21_1)) or ((ml_1 <= ms_1) and (ml > ms)) or ((ml_2 <= ms_2) and (ml_1 > ms_1))
        pull = (lo <= e9) and (spot > e9)
        if (is_first_trade and (pull or cross)) or (not is_first_trade and cross):
            return "CALL", ("Pullover" if (pull and not cross) else "Crossover")

    if (e9 < e21) and (spot < e72) and (ml < ms):
        cross = ((e9_1 >= e21_1) and (e9 < e21)) or ((e9_2 >= e21_2) and (e9_1 < e21_1)) or ((ml_1 >= ms_1) and (ml < ms)) or ((ml_2 >= ms_2) and (ml_1 < ms_1))
        pull = (hi >= e9) and (spot < e9)
        if (is_first_trade and (pull or cross)) or (not is_first_trade and cross):
            return "PUT", ("Pullover" if (pull and not cross) else "Crossover")

    return "", ""

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return print("No data fetched.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert(IST)

    df["EMA_9"], df["EMA_21"], df["EMA_72"] = ta.ema(df["Close"], 9), ta.ema(df["Close"], 21), ta.ema(df["Close"], 72)
    df["E9_1"], df["E21_1"], df["E9_2"], df["E21_2"] = df["EMA_9"].shift(1), df["EMA_21"].shift(1), df["EMA_9"].shift(2), df["EMA_21"].shift(2)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_L"], df["MACD_S"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"]
    df["ML_1"], df["MS_1"], df["ML_2"], df["MS_2"] = df["MACD_L"].shift(1), df["MACD_S"].shift(1), df["MACD_L"].shift(2), df["MACD_S"].shift(2)
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], 14)

    results, monthly_r, cooldown = [], {}, {"CALL": None, "PUT": None}
    current_day, daily_trades, net_r, active = None, 0, 0.0, None

    for i in range(2, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, m_key = ts.time(), ts.strftime("%b %Y")
        monthly_r.setdefault(m_key, 0.0)

        if ts.date() != current_day:
            current_day, cooldown, daily_trades, active = ts.date(), {"CALL": None, "PUT": None}, 0, None

        if active is not None:
            hi, lo, cp = float(row["High"]), float(row["Low"]), float(row["Close"])
            is_call, sl, tp, rr, risk, entry = active["dir"] == "CALL", active["sl"], active["tp"], active["rr"], active["risk"], active["entry"]
            outcome, r_chg = None, 0.0

            if (is_call and lo <= sl) or (not is_call and hi >= sl):
                outcome, r_chg = "SL Hit (-1.0R)", -1.0
            elif (is_call and hi >= tp) or (not is_call and lo <= tp):
                outcome, r_chg = f"Target Hit (+{rr:.1f}R)", rr
            elif t >= datetime.time(15, 15):
                r_chg = round(((cp - entry) if is_call else (entry - cp)) / risk, 2) if risk > 0 else 0.0
                outcome = f"15:15 Close ({r_chg:+.2f}R)"

            if outcome:
                net_r += r_chg
                monthly_r[m_key] += r_chg
                if "SL Hit" in outcome:
                    cooldown[active["dir"]] = ts + datetime.timedelta(minutes=15)
                line = f"- {active['ts'].strftime('%b %d %H:%M')} {active['dir']} [{active['reason']}] | {entry:.0f} (SL:{sl:.0f} TP:{tp:.0f} | Swings:{active['s1']}/{active['s2']}) | {active['strike']} -> {outcome}"
                print(line)
                results.append(line)
                active = None

        if active is not None or not (datetime.time(9, 45) <= t <= datetime.time(14, 30)) or daily_trades >= 5:
            continue

        sig, reason = check_candle(row, daily_trades == 0)
        if sig and (cooldown[sig] is None or ts >= cooldown[sig]):
            daily_trades += 1
            is_call, spot, atr = (sig == "CALL"), float(row["Close"]), float(row["ATR_14"])
            t_mult, rr = (3.0, 2.0) if t < datetime.time(12, 0) else (2.25, 1.5)
            risk = 1.5 * atr
            s1, s2 = get_previous_swings(df, i, sig, spot)
            active = {
                "dir": sig, "reason": reason, "ts": ts, "entry": spot, "risk": risk, "rr": rr,
                "sl": round(spot - risk, 2) if is_call else round(spot + risk, 2),
                "tp": round(spot + t_mult * atr, 2) if is_call else round(spot - t_mult * atr, 2),
                "strike": get_recommended_strike(spot, sig, ts.weekday()), "s1": s1, "s2": s2
            }

    if results:
        wins = sum(1 for r in results if "Target Hit" in r or ("Close (+" in r and "+0.00R" not in r))
        losses = sum(1 for r in results if "SL Hit" in r or "Close (-" in r)
        wr = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0
        m_str = " | ".join(f"{m}: {r:+.1f}R" for m, r in monthly_r.items())
        report = f"60-Day EMA 9/21/72 + MACD ({len(results)} Signals)\nWins: {wins} | Losses: {losses} | Win Rate: {wr}%\nNet R-Multiple: {net_r:+.1f}R\nBy Month: {m_str}\n\nLast 20 Trades:\n" + "\n".join(results[-20:])
    else:
        report = "60-Day EMA 9/21/72 + MACD: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
