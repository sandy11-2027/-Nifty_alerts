import os
import datetime
import pytz
import requests
import yfinance as yf
import numpy as np
import pandas as pd

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(message: str):
    print("\n--- TELEGRAM REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets.")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA_50_PREV"] = df["EMA_50"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    hl2 = (df["High"] + df["Low"]) / 2.0
    atr_st = tr.ewm(alpha=1 / 10, adjust=False).mean()
    ub, lb = (hl2 + 2.5 * atr_st).copy(), (hl2 - 2.5 * atr_st).copy()
    st_dir = pd.Series(1, index=df.index)
    for i in range(1, len(df)):
        pc, cc = df["Close"].iloc[i - 1], df["Close"].iloc[i]
        ub.iloc[i] = ub.iloc[i] if (ub.iloc[i] < ub.iloc[i - 1] or pc > ub.iloc[i - 1]) else ub.iloc[i - 1]
        lb.iloc[i] = lb.iloc[i] if (lb.iloc[i] > lb.iloc[i - 1] or pc < lb.iloc[i - 1]) else lb.iloc[i - 1]
        st_dir.iloc[i] = (-1 if cc < lb.iloc[i] else 1) if st_dir.iloc[i - 1] == 1 else (1 if cc > ub.iloc[i] else -1)
    df["ST_DIR"] = st_dir
    return df

def get_strike(spot: float, is_long: bool, weekday: int) -> str:
    atm = round(spot / 50) * 50
    step, tag = (0, "ATM") if weekday in (0, 1, 4) else ((50, "1-Step ITM") if weekday == 2 else (100, "2-Step ITM"))
    strike = atm - step if is_long else atm + step
    return f"{strike} {'CE' if is_long else 'PE'} ({tag})"

def check_chart_signal(df: pd.DataFrame, i: int, armed: dict) -> tuple:
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    c, o, h, l = float(row["Close"]), float(row["Open"]), float(row["High"]), float(row["Low"])
    pc, po, ph, pl = float(prev["Close"]), float(prev["Open"]), float(prev["High"]), float(prev["Low"])
    ema, ema_p, atr, rsi, st = float(row["EMA_50"]), float(row["EMA_50_PREV"]), float(row["ATR_14"]), float(row["RSI_14"]), int(row["ST_DIR"])

    if pd.isna(ema_p) or pd.isna(rsi) or atr == 0:
        return "", 0.0

    score = round(((rsi - 50) * 5) + (((ema - ema_p) / atr) * 120) + (((c - pc) / atr) * 120) + (((c - o) / atr) * 120), 0)

    # --- 1. TREND SIGNALS (e.g., 10:00 AM -392 Short @ 25446) ---
    if armed["SHORT"] and st == -1 and c < o and c < pl and c <= (ema + 1.2 * atr) and score <= -150:
        return "SHORT", score
    if armed["LONG"] and st == 1 and c > o and c > ph and c >= (ema - 1.2 * atr) and score >= 150:
        return "LONG", score

    # --- 2. EXHAUSTION REVERSAL SIGNALS (e.g., 11:45 AM +396 Long @ 25280 after ▲▲) ---
    recent_rsi_min = df["RSI_14"].iloc[max(0, i - 4):i].min()
    recent_rsi_max = df["RSI_14"].iloc[max(0, i - 4):i].max()
    recent_high_3 = df["High"].iloc[max(0, i - 3):i].max()
    recent_low_3 = df["Low"].iloc[max(0, i - 3):i].min()

    # Long Reversal: Recent oversold exhaustion (RSI <= 32) + stretched below Blue MA + strong green breakout candle above last 3 candles
    if recent_rsi_min <= 32.0 and (ema - l) >= 1.8 * atr and c > o and c > recent_high_3 and (c - o) >= 0.6 * atr:
        return "REV_LONG", abs(score) + 250

    # Short Reversal: Recent overbought exhaustion (RSI >= 68) + stretched above Blue MA + strong red breakdown candle below last 3 candles
    if recent_rsi_max >= 68.0 and (h - ema) >= 1.8 * atr and c < o and c < recent_low_3 and (o - c) >= 0.6 * atr:
        return "REV_SHORT", -(abs(score) + 250)

    return "", score

def simulate(fut: pd.DataFrame, entry: float, risk: float, is_long: bool):
    sl = round(entry - risk if is_long else entry + risk, 2)
    tp1 = round(entry + risk if is_long else entry - risk, 2)
    tp2 = round(entry + 2 * risk if is_long else entry - 2 * risk, 2)
    tp3 = round(entry + 3 * risk if is_long else entry - 3 * risk, 2)
    lvl_str = f"SL:{sl:.0f} TP1:{tp1:.0f} TP2:{tp2:.0f} TP3:{tp3:.0f}"

    t1 = t2 = False
    real_r = 0.0
    curr_sl = sl
    for idx, r in fut.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if (is_long and lo <= curr_sl) or (not is_long and hi >= curr_sl):
            if not t1:
                return -1.0, "SL Hit (-1R)", idx, lvl_str
            return round(real_r, 2), f"{'TP1' if not t2 else 'TP2'}+BE (+{real_r:.2f}R)", idx, lvl_str
        if not t1 and ((is_long and hi >= tp1) or (not is_long and lo <= tp1)):
            t1, real_r, curr_sl = True, real_r + 1/3, entry
        if t1 and not t2 and ((is_long and hi >= tp2) or (not is_long and lo <= tp2)):
            t2, real_r = True, real_r + 2/3
        if t2 and ((is_long and hi >= tp3) or (not is_long and lo <= tp3)):
            return 2.0, "TP3 Full (+2.0R)", idx, lvl_str

    end_ts = fut.index[-1] if not fut.empty else None
    if real_r > 0:
        return round(real_r, 2), f"{'TP2' if t2 else 'TP1'}+Close (+{real_r:.2f}R)", end_ts, lvl_str
    return 0.0, "Open at Close", end_ts, lvl_str

def main():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched.")
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert(IST)
    df = add_indicators(df)

    res, trs, m_r = [], [], {}
    armed = {"LONG": True, "SHORT": True}
    cur_d, sl_cnt = None, 0
    active_until = None

    for i in range(4, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, wd, mk = ts.time(), ts.weekday(), ts.strftime("%b %Y")
        m_r.setdefault(mk, 0.0)

        if ts.date() != cur_d:
            cur_d, sl_cnt, active_until = ts.date(), 0, None
            armed = {"LONG": True, "SHORT": True}

        if float(row["Low"]) <= float(row["EMA_50"]) or int(row["ST_DIR"]) == -1:
            armed["LONG"] = True
        if float(row["High"]) >= float(row["EMA_50"]) or int(row["ST_DIR"]) == 1:
            armed["SHORT"] = True

        # Strictly block new entries while a trade is actively open
        if active_until is not None and ts <= active_until:
            continue

        m_end = datetime.time(11, 55) if wd == 3 else datetime.time(12, 15)
        if not ((datetime.time(9, 55) <= t <= m_end) or (datetime.time(13, 30) <= t <= datetime.time(14, 30))) or sl_cnt >= 2:
            continue

        sig, score = check_chart_signal(df, i, armed)
        if sig:
            is_l = sig.endswith("LONG")
            if not sig.startswith("REV"):
                armed["LONG" if is_l else "SHORT"] = False

            spot = float(row["Close"])
            risk = round(1.5 * float(row["ATR_14"]), 2)
            fut = df.iloc[i + 1:][df.iloc[i + 1:].index.date == ts.date()]
            pnl, out, exit_ts, lvl_str = simulate(fut, spot, risk, is_l)

            if exit_ts is not None:
                active_until = exit_ts
            trs.append(pnl)
            m_r[mk] += pnl
            if pnl <= -0.99:
                sl_cnt += 1

            line = f"- {ts.strftime('%b %d %H:%M')} {sig} ({score:+.0f}) | {spot:.0f} ({lvl_str}) | {get_strike(spot, is_l, wd)} -> {out}"
            print(line)
            res.append(line)

    if res:
        wins = sum(1 for x in trs if x > 0)
        losses = sum(1 for x in trs if x < 0)
        closed = wins + losses
        wr = round((wins / closed) * 100, 1) if closed > 0 else 0.0
        ms = " | ".join([f"{m}: {r:+.1f}R" for m, r in m_r.items()])
        header = (
            f"60-Day Chart Logic ({len(res)} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {wr}%\n"
            f"Net R-Multiple: {sum(trs):+.1f}R\n"
            f"By Month: {ms}\n\n"
            f"Last 20 Trades:\n"
        )
        rep = header + "\n".join(res[-20:])
    else:
        rep = "60-Day Chart Logic: 0 signals found."
    send_telegram_alert(rep)

if __name__ == "__main__":
    main()


