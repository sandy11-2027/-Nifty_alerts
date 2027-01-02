import os, datetime, pytz, requests
import yfinance as yf
import pandas as pd
import pandas_ta as ta

TOKEN, CHAT_ID = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(msg):
    print("--- TELEGRAM BACKTEST REPORT ---\n" + msg)
    if not TOKEN or not CHAT_ID: return print("Missing Telegram secrets.")
    url = f"https://{'.'.join(['api', 'telegram', 'org'])}/bot{TOKEN}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": CHAT_ID, "text": msg[:3800]}, timeout=10)
        print("Telegram response:", r.status_code, r.text)
    except requests.RequestException as e: print("Telegram error:", e)

def get_strike(spot, direction, wd):
    atm = round(spot / 50) * 50
    step, tag = (0, "ATM") if wd in (0, 1, 4) else ((50, "1-Step ITM") if wd == 2 else (100, "2-Step ITM"))
    return f"{atm - step if direction == 'CALL' else atm + step} {'CE' if direction == 'CALL' else 'PE'} ({tag})"

def compute_intraday_atr(df, period=14):
    pc = df.groupby(df.index.date)["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.groupby(df.index.date).transform(lambda s: s.ewm(alpha=1 / period, min_periods=1, adjust=False).mean())

def compute_daily_pivots(df):
    prev = df.resample("1D").agg({"High": "max", "Low": "min", "Close": "last"}).dropna().shift(1)
    pivots = {}
    for dt, r in prev.iterrows():
        if pd.isna(r["Close"]): continue
        h, l, c = float(r["High"]), float(r["Low"]), float(r["Close"])
        pp = (h + l + c) / 3.0
        pivots[dt.date()] = {"PP": pp, "R1": 2*pp-l, "S1": 2*pp-h, "R2": pp+(h-l), "S2": pp-(h-l), "R3": h+2*(pp-l), "S3": l-2*(h-pp)}
    return pivots

def get_pivot_tp(spot, direction, atr, risk, mult, day_pivots):
    is_call = direction == "CALL"
    raw_tp = spot + (mult * atr) if is_call else spot - (mult * atr)
    buf = 0.2 * atr
    if not day_pivots: return round(raw_tp, 2), round(abs(raw_tp - spot) / risk, 2), "ATR-Only"
    levels = sorted([(k, v) for k, v in day_pivots.items() if (v > spot + buf if is_call else v < spot - buf)], key=lambda x: x[1], reverse=not is_call)
    for name, lvl in levels:
        snap = (lvl - buf) if is_call else (lvl + buf)
        rr = ((snap - spot) if is_call else (spot - snap)) / risk
        if (lvl <= raw_tp if is_call else lvl >= raw_tp) and rr >= 1.25: return round(snap, 2), round(rr, 2), f"Capped@{name}"
        if (raw_tp < lvl <= raw_tp + 0.5*atr) if is_call else (raw_tp > lvl >= raw_tp - 0.5*atr): return round(snap, 2), round(rr, 2), f"Extended@{name}"
    return round(raw_tp, 2), round(abs(raw_tp - spot) / risk, 2), "ATR-Base"

def check_candle(row, orb_hi, orb_lo):
    if any(pd.isna(row[c]) for c in ("EMA_21", "E21_3", "HTF_E9", "HTF_E21", "MS_2", "ATR_14", "ADX_14")) or orb_hi is None: return "", ""
    op, hi, lo, spot = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    rng, atr, adx = hi - lo, float(row["ATR_14"]), float(row["ADX_14"])
    e9, e21, e21_3 = float(row["EMA_9"]), float(row["EMA_21"]), float(row["E21_3"])
    # Reject chop (ADX < 24) AND reject overextended spikes (> 1.6 ATR from EMA21)
    if rng <= 0 or adx < 24.0 or abs(e9 - e21) < 0.25 * atr or abs(spot - e21) > 1.6 * atr: return "", ""
    e9_1, e21_1, e9_2, e21_2 = float(row["E9_1"]), float(row["E21_1"]), float(row["E9_2"]), float(row["E21_2"])
    ml, ms, ml_1, ms_1, ml_2, ms_2 = float(row["MACD_L"]), float(row["MACD_S"]), float(row["ML_1"]), float(row["MS_1"]), float(row["ML_2"]), float(row["MS_2"])

    if (spot > orb_hi) and (row["HTF_E9"] > row["HTF_E21"]) and (e9 > e21 > e21_3) and (ml > ms) and (ml > 0) and (spot > op) and ((spot - lo) / rng >= 0.65):
        cross = ((e9_1 <= e21_1) and (e9 > e21)) or ((e9_2 <= e21_2) and (e9_1 > e21_1)) or ((ml_1 <= ms_1) and (ml > ms)) or ((ml_2 <= ms_2) and (ml_1 > ms_1))
        pull = (lo <= e21) and (spot > e21) and (spot > e9)
        if cross or pull: return "CALL", ("EMA21-Bounce" if (pull and not cross) else "ORB-Cross")

    if (spot < orb_lo) and (row["HTF_E9"] < row["HTF_E21"]) and (e9 < e21 < e21_3) and (ml < ms) and (ml < 0) and (spot < op) and ((hi - spot) / rng >= 0.65):
        cross = ((e9_1 >= e21_1) and (e9 < e21)) or ((e9_2 >= e21_2) and (e9_1 < e21_1)) or ((ml_1 >= ms_1) and (ml < ms)) or ((ml_2 >= ms_2) and (ml_1 < ms_1))
        pull = (hi >= e21) and (spot < e21) and (spot < e9)
        if cross or pull: return "PUT", ("EMA21-Bounce" if (pull and not cross) else "ORB-Cross")
    return "", ""

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty: return print("No data fetched.")
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)

    df_15m = df.resample("15min").agg({"Close": "last"}).dropna()
    df["HTF_E9"], df["HTF_E21"] = ta.ema(df_15m["Close"], 9).shift(1).reindex(df.index).ffill(), ta.ema(df_15m["Close"], 21).shift(1).reindex(df.index).ffill()
    df["EMA_9"], df["EMA_21"], df["E21_3"] = ta.ema(df["Close"], 9), ta.ema(df["Close"], 21), ta.ema(df["Close"], 21).shift(3)
    df["E9_1"], df["E21_1"], df["E9_2"], df["E21_2"] = df["EMA_9"].shift(1), df["EMA_21"].shift(1), df["EMA_9"].shift(2), df["EMA_21"].shift(2)
    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_L"], df["MACD_S"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"]
    df["ML_1"], df["MS_1"], df["ML_2"], df["MS_2"] = df["MACD_L"].shift(1), df["MACD_S"].shift(1), df["MACD_L"].shift(2), df["MACD_S"].shift(2)
    df["ADX_14"], df["ATR_14"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["ADX_14"], compute_intraday_atr(df, 14)

    pivots_map = compute_daily_pivots(df)
    orb_map = df.between_time("09:15", "09:40").groupby(lambda x: x.date()).agg(orb_hi=("High", "max"), orb_lo=("Low", "min")).to_dict("index")
    results, monthly_r, cooldown = [], {}, {"CALL": None, "PUT": None}
    cur_day, d_trades, d_losses, net_r, wins, losses, be_cnt, active = None, 0, 0, 0.0, 0, 0, 0, None

    for i in range(3, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, m_key = ts.time(), ts.strftime("%b %Y")
        monthly_r.setdefault(m_key, 0.0)
        if ts.date() != cur_day: cur_day, cooldown, d_trades, d_losses, active = ts.date(), {"CALL": None, "PUT": None}, 0, 0, None

        if active is not None:
            hi, lo, cp, is_call = float(row["High"]), float(row["Low"]), float(row["Close"]), active["dir"] == "CALL"
            sl, tp, rr, risk, entry, outcome, r_chg = active["sl"], active["tp"], active["rr"], active["risk"], active["entry"], None, 0.0
            if not active["be"] and ((is_call and hi >= entry + risk) or (not is_call and lo <= entry - risk)): active["sl"], sl, active["be"] = entry, entry, True
            if (is_call and lo <= sl) or (not is_call and hi >= sl): outcome, r_chg = ("BE Stop (0.00R)", 0.0) if (active["be"] and sl == entry) else ("SL Hit (-1.0R)", -1.0)
            elif (is_call and hi >= tp) or (not is_call and lo <= tp): outcome, r_chg = f"Target Hit (+{rr:.2f}R)", rr
            elif t >= datetime.time(15, 15):
                r_chg = round(((cp - entry) if is_call else (entry - cp)) / risk, 2) if risk > 0 else 0.0
                outcome = f"15:15 Close ({r_chg:+.2f}R)"
            if outcome:
                net_r += r_chg; monthly_r[m_key] += r_chg; wins += int(r_chg > 0); be_cnt += int(r_chg == 0)
                if r_chg < 0: losses += 1; d_losses += 1
                if "SL Hit" in outcome: cooldown[active["dir"]] = ts + datetime.timedelta(minutes=20)
                line = f"- {active['ts'].strftime('%b %d %H:%M')} {active['dir']} [{active['reason']}] | {entry:.0f} (SL:{active['init_sl']:.0f} TP:{tp:.0f} [{active['tp_note']}]) | {active['strike']} -> {outcome}"
                print(line); results.append(line); active = None; continue

        if not (datetime.time(9, 45) <= t <= datetime.time(13, 30)) or d_trades >= 2 or d_losses >= 1: continue
        orb = orb_map.get(ts.date())
        sig, reason = check_candle(row, orb["orb_hi"] if orb else None, orb["orb_lo"] if orb else None)
        if sig and (cooldown[sig] is None or ts >= cooldown[sig]):
            d_trades += 1; is_call, spot, atr = (sig == "CALL"), float(row["Close"]), float(row["ATR_14"])
            risk = 2.0 * atr; init_sl = round(spot - risk, 2) if is_call else round(spot + risk, 2)
            tp, rr, tp_note = get_pivot_tp(spot, sig, atr, risk, 3.6 if t < datetime.time(11, 30) else 3.0, pivots_map.get(ts.date()))
            active = {"dir": sig, "reason": reason, "ts": ts, "entry": spot, "risk": risk, "rr": rr, "sl": init_sl, "init_sl": init_sl, "be": False, "tp": tp, "tp_note": tp_note, "strike": get_strike(spot, sig, ts.weekday())}

    if results:
        wr = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0.0
        m_str = " | ".join(f"{m}: {r:+.1f}R" for m, r in monthly_r.items())
        report = f"60-Day Nifty Trend-Breakout & Pullback ({len(results)} Signals)\nWins: {wins} | Losses: {losses} | BE: {be_cnt} | Win Rate: {wr}%\nNet R-Multiple: {net_r:+.1f}R\nBy Month: {m_str}\n\nLast 20 Trades:\n" + "\n".join(results[-20:])
    else: report = "60-Day Nifty Trend-Breakout & Pullback: 0 signals found."
    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
