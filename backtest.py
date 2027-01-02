import os, datetime, pytz, requests, yfinance as yf, pandas as pd, pandas_ta as ta

TOKEN, CHAT_ID = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(msg):
    print("--- TELEGRAM BACKTEST REPORT ---\n" + msg)
    if not TOKEN or not CHAT_ID: return print("Missing Telegram secrets.")
    try:
        r = requests.post(f"https://{'.'.join(['api', 'telegram', 'org'])}/bot{TOKEN}/sendMessage", json={"chat_id": CHAT_ID, "text": msg[:3800]}, timeout=10)
        print("Telegram response:", r.status_code, r.text)
    except requests.RequestException as e: print("Telegram error:", e)

def get_strike(spot, d, wd):
    atm = round(spot / 50) * 50
    step, tag = (0, "ATM") if wd in (0, 1, 4) else ((50, "1-Step ITM") if wd == 2 else (100, "2-Step ITM"))
    return f"{atm - step if d == 'CALL' else atm + step} {'CE' if d == 'CALL' else 'PE'} ({tag})"

def compute_atr(df, p=14):
    pc = df.groupby(df.index.date)["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.groupby(df.index.date).transform(lambda s: s.ewm(alpha=1 / p, min_periods=1, adjust=False).mean())

def compute_pivots(df):
    prev = df.resample("1D").agg({"High": "max", "Low": "min", "Close": "last"}).dropna().shift(1)
    piv = {}
    for dt, r in prev.iterrows():
        if pd.isna(r["Close"]): continue
        h, l, c = float(r["High"]), float(r["Low"]), float(r["Close"])
        pp = (h + l + c) / 3.0
        piv[dt.date()] = {"PP": pp, "R1": 2*pp-l, "S1": 2*pp-h, "R2": pp+(h-l), "S2": pp-(h-l), "R3": h+2*(pp-l), "S3": l-2*(h-pp)}
    return piv

def get_pivot_tp(spot, d, atr, risk, mult, dpiv):
    ic = d == "CALL"
    raw = spot + mult * atr if ic else spot - mult * atr
    buf = 0.15 * atr
    if not dpiv: return round(raw, 2), round(abs(raw - spot) / risk, 2), "ATR-Only"
    lvls = sorted([(k, v) for k, v in dpiv.items() if (v > spot + buf if ic else v < spot - buf)], key=lambda x: x[1], reverse=not ic)
    for nm, lv in lvls:
        snap = (lv - buf) if ic else (lv + buf)
        rr = ((snap - spot) if ic else (spot - snap)) / risk
        if (lv <= raw if ic else lv >= raw) and rr >= 1.15: return round(snap, 2), round(rr, 2), f"Capped@{nm}"
        if (raw < lv <= raw + 0.4*atr) if ic else (raw > lv >= raw - 0.4*atr): return round(snap, 2), round(rr, 2), f"Extended@{nm}"
    return round(raw, 2), round(abs(raw - spot) / risk, 2), "ATR-Base"

def check_candle(row, dpiv):
    if any(pd.isna(row[c]) for c in ("EMA_21", "E21_2", "MS_1", "ATR_14", "ADX_14", "VWAP", "Prev_C")): return "", "", None
    op, hi, lo, spot, pc = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Prev_C"])
    rng, atr, adx, vwap = hi - lo, float(row["ATR_14"]), float(row["ADX_14"]), float(row["VWAP"])
    e9, e21, e21_2, e9_1, e21_1 = float(row["EMA_9"]), float(row["EMA_21"]), float(row["E21_2"]), float(row["E9_1"]), float(row["E21_1"])
    ml, ms, ml_1, ms_1 = float(row["MACD_L"]), float(row["MACD_S"]), float(row["ML_1"]), float(row["MS_1"])
    if rng <= 0 or adx < 16.0 or abs(spot - e21) > 2.3 * atr or abs(ml - ms) <= abs(ml_1 - ms_1): return "", "", None
    pv = list(dpiv.items()) if dpiv else []

    if (spot > vwap) and (e9 > e21) and (e21 >= e21_2) and (ml > ms) and (spot > op) and ((spot - lo) / rng >= 0.55):
        if any(0 < (lv - spot) < 0.8 * atr for _, lv in pv): return "", "", None
        pb = next(((k, v) for k, v in pv if pc <= v < spot and op <= v + 0.2 * atr), None)
        pj = next(((k, v) for k, v in pv if lo <= v + 0.15 * atr and spot > v and op >= v - 0.15 * atr), None)
        cr, pl = ((e9_1 <= e21_1) and (e9 > e21)) or ((ml_1 <= ms_1) and (ml > ms)), (lo <= e9) and (spot > e9)
        if pb: return "CALL", f"PivotBreak-{pb[0]}", pb[1]
        if pj: return "CALL", f"PivotBounce-{pj[0]}", pj[1]
        if cr or pl: return "CALL", ("Pullback" if (pl and not cr) else "Crossover"), None

    if (spot < vwap) and (e9 < e21) and (e21 <= e21_2) and (ml < ms) and (spot < op) and ((hi - spot) / rng >= 0.55):
        if any(0 < (spot - lv) < 0.8 * atr for _, lv in pv): return "", "", None
        pb = next(((k, v) for k, v in pv if pc >= v > spot and op >= v - 0.2 * atr), None)
        pj = next(((k, v) for k, v in pv if hi >= v - 0.15 * atr and spot < v and op <= v + 0.15 * atr), None)
        cr, pl = ((e9_1 >= e21_1) and (e9 < e21)) or ((ml_1 >= ms_1) and (ml < ms)), (hi >= e9) and (spot < e9)
        if pb: return "PUT", f"PivotBreak-{pb[0]}", pb[1]
        if pj: return "PUT", f"PivotBounce-{pj[0]}", pj[1]
        if cr or pl: return "PUT", ("Pullback" if (pl and not cr) else "Crossover"), None
    return "", "", None

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty: return print("No data fetched.")
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
    df["Prev_C"], df["EMA_9"], df["EMA_21"] = df.groupby(df.index.date)["Close"].shift(1), ta.ema(df["Close"], 9), ta.ema(df["Close"], 21)
    df["E9_1"], df["E21_1"], df["E21_2"] = df["EMA_9"].shift(1), df["EMA_21"].shift(1), df["EMA_21"].shift(2)
    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_L"], df["MACD_S"], df["ML_1"], df["MS_1"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"], macd["MACD_12_26_9"].shift(1), macd["MACDs_12_26_9"].shift(1)
    df["ADX_14"], df["ATR_14"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["ADX_14"], compute_atr(df, 14)
    tp, vol = (df["High"] + df["Low"] + df["Close"]) / 3.0, df["Volume"].replace(0, 1)
    df["VWAP"] = (tp * vol).groupby(df.index.date).cumsum() / vol.groupby(df.index.date).cumsum()

    piv_map, res, m_r, cd = compute_pivots(df), [], {}, {"CALL": None, "PUT": None}
    c_day, d_tr, d_ls, net_r, wins, losses, be_c, act = None, 0, 0, 0.0, 0, 0, 0, None
    for i in range(2, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, mk = ts.time(), ts.strftime("%b %Y"); m_r.setdefault(mk, 0.0)
        if ts.date() != c_day: c_day, cd, d_tr, d_ls, act = ts.date(), {"CALL": None, "PUT": None}, 0, 0, None
        if act is not None:
            hi, lo, cp, ic = float(row["High"]), float(row["Low"]), float(row["Close"]), act["dir"] == "CALL"
            sl, tp_v, rr, rsk, ent, out, rc = act["sl"], act["tp"], act["rr"], act["risk"], act["entry"], None, 0.0
            if not act["be"] and ((ic and hi >= ent + 0.8*rsk) or (not ic and lo <= ent - 0.8*rsk)): act["sl"], sl, act["be"] = ent, ent, True
            if (ic and lo <= sl) or (not ic and hi >= sl): out, rc = ("BE Stop (0.00R)", 0.0) if (act["be"] and sl == ent) else ("SL Hit (-1.0R)", -1.0)
            elif (ic and hi >= tp_v) or (not ic and lo <= tp_v): out, rc = f"Target Hit (+{rr:.2f}R)", rr
            elif t >= datetime.time(15, 15): rc = round(((cp - ent) if ic else (ent - cp)) / rsk, 2) if rsk > 0 else 0.0; out = f"15:15 Close ({rc:+.2f}R)"
            if out:
                net_r += rc; m_r[mk] += rc; wins += int(rc > 0); be_c += int(rc == 0)
                if rc < 0: losses += 1; d_ls += 1
                if "SL Hit" in out: cd[act["dir"]] = ts + datetime.timedelta(minutes=15)
                ln = f"- {act['ts'].strftime('%b %d %H:%M')} {act['dir']} [{act['reason']}] | {ent:.0f} (SL:{act['isl']:.0f} TP:{tp_v:.0f} [{act['tpn']}]) | {act['strk']} -> {out}"
                print(ln); res.append(ln); act = None; continue
        if not (datetime.time(9, 45) <= t <= datetime.time(14, 15)) or d_tr >= 5 or d_ls >= 2: continue
        dp = piv_map.get(ts.date())
        sig, rsn, plv = check_candle(row, dp)
        if sig and (cd[sig] is None or ts >= cd[sig]):
            d_tr += 1; ic, sp, atr = (sig == "CALL"), float(row["Close"]), float(row["ATR_14"])
            bsl = (sp - 1.6 * atr) if ic else (sp + 1.6 * atr)
            isl = round(max(min(bsl, plv - 0.5*atr), sp - 2.0*atr) if ic else min(max(bsl, plv + 0.5*atr), sp + 2.0*atr), 2) if plv else round(bsl, 2)
            rsk = abs(sp - isl); tp_v, rr, tpn = get_pivot_tp(sp, sig, atr, rsk, 2.5 if t < datetime.time(12, 0) else 2.1, dp)
            act = {"dir": sig, "reason": rsn, "ts": ts, "entry": sp, "risk": rsk, "rr": rr, "sl": isl, "isl": isl, "be": False, "tp": tp_v, "tpn": tpn, "strk": get_strike(sp, sig, ts.weekday())}

    rep = f"60-Day Nifty Pivot+VWAP+EMA+MACD ({len(res)} Signals)\nWins: {wins} | Losses: {losses} | BE: {be_c} | Win Rate: {round((wins/(wins+losses))*100,1) if (wins+losses)>0 else 0.0}%\nNet R-Multiple: {net_r:+.1f}R\nBy Month: {' | '.join(f'{m}: {r:+.1f}R' for m, r in m_r.items())}\n\nLast 20 Trades:\n" + "\n".join(res[-20:]) if res else "60-Day Nifty Pivot+VWAP+EMA+MACD: 0 signals found."
    send_telegram_alert(rep)

if __name__ == "__main__":
    run_60day_backtest()
