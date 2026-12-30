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
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(message)
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}, timeout=10)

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

def check_signals(row, prev_row) -> tuple:
    c, o, h, l = float(row["Close"]), float(row["Open"]), float(row["High"]), float(row["Low"])
    ema, ema_p, atr, rsi, st = float(row["EMA_50"]), float(row["EMA_50_PREV"]), float(row["ATR_14"]), float(row["RSI_14"]), int(row["ST_DIR"])
    if pd.isna(ema_p) or pd.isna(rsi) or atr == 0:
        return "", 0.0
    score = round(((rsi - 50) * 4) + (((ema - ema_p) / atr) * 150) + (((c - ema) / atr) * 80) + (((c - o) / atr) * 100), 1)
    pb_short = (h >= ema - 0.35 * atr) or (float(prev_row["High"]) >= ema - 0.35 * atr)
    if st == -1 and ema <= ema_p and pb_short and c < ema and c < o and score <= -200:
        return "TREND_SHORT", score
    pb_long = (l <= ema + 0.35 * atr) or (float(prev_row["Low"]) <= ema + 0.35 * atr)
    if st == 1 and ema >= ema_p and pb_long and c > ema and c > o and score >= 200:
        return "TREND_LONG", score
    if (c - ema) <= -2.5 * atr and rsi <= 28.0 and c > o:
        return "REV_LONG", score
    if (c - ema) >= 2.5 * atr and rsi >= 72.0 and c < o:
        return "REV_SHORT", score
    return "", score

def simulate(fut: pd.DataFrame, entry: float, risk: float, is_long: bool, is_rev: bool):
    sl = entry - risk if is_long else entry + risk
    if is_rev:
        tp = entry + 1.5 * risk if is_long else entry - 1.5 * risk
        for _, r in fut.iterrows():
            hi, lo = float(r["High"]), float(r["Low"])
            if (is_long and lo <= sl) or (not is_long and hi >= sl):
                return -1.0, "Rev SL (-1.00R)"
            if (is_long and hi >= tp) or (not is_long and lo <= tp):
                return 1.5, "Rev TP (+1.50R)"
        if not fut.empty:
            lc = float(fut.iloc[-1]["Close"])
            op = round((lc - entry) / risk if is_long else (entry - lc) / risk, 2)
            return op, f"Rev EOD ({op:+.2f}R)"
        return 0.0, "Rev Open (0.00R)"
    tp1 = entry + risk if is_long else entry - risk
    tp2 = entry + 2 * risk if is_long else entry - 2 * risk
    tp3 = entry + 3 * risk if is_long else entry - 3 * risk
    t1 = t2 = False
    real_r = 0.0
    for _, r in fut.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if (is_long and lo <= sl) or (not is_long and hi >= sl):
            if not t1:
                return -1.0, "SL Hit (-1.00R)"
            return round(real_r, 2), f"{'TP1' if not t2 else 'TP2'} + BE (+{real_r:.2f}R)"
        if not t1 and ((is_long and hi >= tp1) or (not is_long and lo <= tp1)):
            t1, real_r, sl = True, real_r + 1/3, entry
        if t1 and not t2 and ((is_long and hi >= tp2) or (not is_long and lo <= tp2)):
            t2, real_r = True, real_r + 2/3
        if t2 and ((is_long and hi >= tp3) or (not is_long and lo <= tp3)):
            return 2.0, "TP3 Full (+2.00R)"
    if not fut.empty:
        lc = float(fut.iloc[-1]["Close"])
        rem = 1.0 if not t1 else (2/3 if not t2 else 1/3)
        tot = round(real_r + (((lc - entry) / risk if is_long else (entry - lc) / risk) * rem), 2)
        return tot, f"{'TP2+EOD' if t2 else ('TP1+EOD' if t1 else 'EOD')} ({tot:+.2f}R)"
    return 0.0, "Open (0.00R)"

def main():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert(IST)
    df = add_indicators(df)
    res, trs, tr_rs, rv_rs, m_r = [], [], [], [], {}
    last_t = {"TREND_LONG": None, "TREND_SHORT": None, "REV_LONG": None, "REV_SHORT": None}
    cur_d, sl_cnt = None, 0
    for i in range(2, len(df)):
        row, prev, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        t, wd, mk = ts.time(), ts.weekday(), ts.strftime("%b %Y")
        m_r.setdefault(mk, 0.0)
        if ts.date() != cur_d:
            cur_d, sl_cnt = ts.date(), 0
        m_end = datetime.time(11, 30) if wd == 3 else datetime.time(12, 15)
        if not ((datetime.time(9, 45) <= t <= m_end) or (datetime.time(13, 30) <= t <= datetime.time(14, 30))) or sl_cnt >= 2:
            continue
        sig, score = check_signals(row, prev)
        if sig and (last_t[sig] is None or (ts - last_t[sig]).total_seconds() / 60.0 >= 45):
            last_t[sig] = ts
            is_l, is_r = sig.endswith("LONG"), sig.startswith("REV")
            spot, risk = float(row["Close"]), round((1.0 if is_r else 1.5) * float(row["ATR_14"]), 2)
            fut = df.iloc[i + 1:][df.iloc[i + 1:].index.date == ts.date()]
            pnl, out = simulate(fut, spot, risk, is_l, is_r)
            trs.append(pnl)
            (rv_rs if is_r else tr_rs).append(pnl)
            m_r[mk] += pnl
            if pnl <= -0.99:
                sl_cnt += 1
            line = f"- {ts.strftime('%b %d %H:%M')} {sig} ({score:+.0f}) | {spot:.0f} | {get_strike(spot, is_l, wd)} -> {out}"
            print(line)
            res.append(line)
    if res:
        tot = len(trs)
        wins = sum(1 for x in trs if x > 0)
        wr = round((wins / tot) * 100, 1)
        twr = round((sum(1 for x in tr_rs if x > 0) / len(tr_rs)) * 100, 1) if tr_rs else 0.0
        rwr = round((sum(1 for x in rv_rs if x > 0) / len(rv_rs)) * 100, 1) if rv_rs else 0.0
        ms = " | ".join([f"{m}: {r:+.2f}R" for m, r in m_r.items()])
        rep = (f"60D Chart Logic ({tot} Trades)\nOverall: {wins}W/{tot-wins}L | WR: {wr}% | Net: {sum(trs):+.2f}R\n"
               f"Trend: {len(tr_rs)} ({twr}% WR, {sum(tr_rs):+.2f}R) | Rev: {len(rv_rs)} ({rwr}% WR, {sum(rv_rs):+.2f}R)\n"
               f"Months: {ms}\n\nLast 20:\n" + "\n".join(res[-20:]))
    else:
        rep = "60D Chart Logic: 0 signals."
    send_telegram_alert(rep)

if __name__ == "__main__":
    main()
