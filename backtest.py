import os, datetime, pytz, requests
import yfinance as yf
import pandas as pd
import pandas_ta as ta

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(message):
    print("--- TELEGRAM BACKTEST REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return print("Missing Telegram secrets.")
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        res = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}, timeout=10)
        print("Telegram response:", res.status_code, res.text)
    except requests.RequestException as e:
        print("Telegram error:", e)

def get_recommended_strike(spot_price, direction, weekday):
    atm = round(spot_price / 50) * 50
    step, tag = (0, "ATM") if weekday in (0, 1, 4) else ((50, "1-Step ITM") if weekday == 2 else (100, "2-Step ITM"))
    strike = atm - step if direction == "CALL" else atm + step
    return f"{strike} {'CE' if direction == 'CALL' else 'PE'} ({tag})"

def compute_intraday_atr(df, period=14):
    prev_close = df.groupby(df.index.date)["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.groupby(df.index.date).transform(lambda s: s.ewm(alpha=1 / period, min_periods=1, adjust=False).mean())

def compute_daily_pivots(df):
    daily = df.resample("1D").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    prev = daily.shift(1)
    pivots = {}
    for dt, r in prev.iterrows():
        if pd.isna(r["Close"]):
            continue
        h, l, c = float(r["High"]), float(r["Low"]), float(r["Close"])
        pp = (h + l + c) / 3.0
        pivots[dt.date()] = {
            "PP": pp, "R1": 2 * pp - l, "S1": 2 * pp - h,
            "R2": pp + (h - l), "S2": pp - (h - l),
            "R3": h + 2 * (pp - l), "S3": l - 2 * (h - pp),
        }
    return pivots

def get_pivot_adjusted_tp(spot, direction, atr, risk, base_mult, day_pivots):
    is_call = direction == "CALL"
    raw_tp = spot + (base_mult * atr) if is_call else spot - (base_mult * atr)
    buf = 0.15 * atr
    if not day_pivots:
        return round(raw_tp, 2), round(abs(raw_tp - spot) / risk, 2), "ATR-Only"

    levels = sorted(
        [(k, v) for k, v in day_pivots.items() if (v > spot + buf if is_call else v < spot - buf)],
        key=lambda x: x[1], reverse=not is_call
    )
    for name, lvl in levels:
        snap_tp = (lvl - buf) if is_call else (lvl + buf)
        snap_rr = ((snap_tp - spot) if is_call else (spot - snap_tp)) / risk
        if (lvl <= raw_tp if is_call else lvl >= raw_tp) and snap_rr >= 1.3:
            return round(snap_tp, 2), round(snap_rr, 2), f"Capped@{name}"
        if (raw_tp < lvl <= raw_tp + 0.5 * atr) if is_call else (raw_tp > lvl >= raw_tp - 0.5 * atr):
            return round(snap_tp, 2), round(snap_rr, 2), f"Extended@{name}"

    return round(raw_tp, 2), round(abs(raw_tp - spot) / risk, 2), "ATR-Base"

def check_candle(row, orb_hi, orb_lo, is_first_trade):
    req = ("EMA_21", "E21_3", "HTF_E9", "HTF_E21", "MS_2", "ATR_14", "ADX_14")
    if any(pd.isna(row[c]) for c in req) or orb_hi is None:
        return "", ""

    op, hi, lo, spot = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    rng = hi - lo
    if rng <= 0:
        return "", ""

    e9, e21, e21_3 = float(row["EMA_9"]), float(row["EMA_21"]), float(row["E21_3"])
    e9_1, e21_1, e9_2, e21_2 = float(row["E9_1"]), float(row["E21_1"]), float(row["E9_2"]), float(row["E21_2"])
    htf_e9, htf_e21 = float(row["HTF_E9"]), float(row["HTF_E21"])
    ml, ms = float(row["MACD_L"]), float(row["MACD_S"])
    ml_1, ms_1, ml_2, ms_2 = float(row["ML_1"]), float(row["MS_1"]), float(row["ML_2"]), float(row["MS_2"])
    atr, adx = float(row["ATR_14"]), float(row["ADX_14"])

    if adx < 23.0 or abs(e9 - e21) < (0.25 * atr):
        return "", ""

    above_orb, below_orb = spot > orb_hi, spot < orb_lo

    bull_candle = (spot > op) and ((spot - lo) / rng >= 0.65)
    if above_orb and (htf_e9 > htf_e21) and (e9 > e21) and (e21 > e21_3) and (ml > ms) and (ml > 0) and bull_candle:
        cross = ((e9_1 <= e21_1) and (e9 > e21)) or ((e9_2 <= e21_2) and (e9_1 > e21_1)) or ((ml_1 <= ms_1) and (ml > ms)) or ((ml_2 <= ms_2) and (ml_1 > ms_1))
        pull_21 = (lo <= e21) and (spot > e21) and (spot > e9)
        if cross or pull_21:
            return "CALL", ("EMA21-Bounce" if (pull_21 and not cross) else "Breakout-Cross")

    bear_candle = (spot < op) and ((hi - spot) / rng >= 0.65)
    if below_orb and (htf_e9 < htf_e21) and (e9 < e21) and (e21 < e21_3) and (ml < ms) and (ml < 0) and bear_candle:
        cross = ((e9_1 >= e21_1) and (e9 < e21)) or ((e9_2 >= e21_2) and (e9_1 < e21_1)) or ((ml_1 >= ms_1) and (ml < ms)) or ((ml_2 >= ms_2) and (ml_1 < ms_1))
        pull_21 = (hi >= e21) and (spot < e21) and (spot < e9)
        if cross or pull_21:
            return "PUT", ("EMA21-Bounce" if (pull_21 and not cross) else "Breakout-Cross")

    return "", ""
    def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return print("No data fetched.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)

    df_15m = df.resample("15min").agg({"Close": "last"}).dropna()
    df_15m["HTF_E9"] = ta.ema(df_15m["Close"], 9).shift(1)
    df_15m["HTF_E21"] = ta.ema(df_15m["Close"], 21).shift(1)
    df = df.join(df_15m[["HTF_E9", "HTF_E21"]], how="left")
    df[["HTF_E9", "HTF_E21"]] = df[["HTF_E9", "HTF_E21"]].ffill()

    df["EMA_9"], df["EMA_21"] = ta.ema(df["Close"], 9), ta.ema(df["Close"], 21)
    df["E9_1"], df["E21_1"], df["E9_2"], df["E21_2"] = df["EMA_9"].shift(1), df["EMA_21"].shift(1), df["EMA_9"].shift(2), df["EMA_21"].shift(2)
    df["E21_3"] = df["EMA_21"].shift(3)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_L"], df["MACD_S"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"]
    df["ML_1"], df["MS_1"], df["ML_2"], df["MS_2"] = df["MACD_L"].shift(1), df["MACD_S"].shift(1), df["MACD_L"].shift(2), df["MACD_S"].shift(2)

    df["ADX_14"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["ADX_14"]
    df["ATR_14"] = compute_intraday_atr(df, 14)
    pivots_map = compute_daily_pivots(df)

    orb_df = df.between_time("09:15", "09:40").groupby(lambda idx: idx.date()).agg(orb_hi=("High", "max"), orb_lo=("Low", "min"))
    orb_map = orb_df.to_dict("index")

    results, monthly_r, cooldown = [], {}, {"CALL": None, "PUT": None}
    current_day, daily_trades, daily_losses, net_r, wins, losses, be_count, active = None, 0, 0, 0.0, 0, 0, 0, None

    for i in range(3, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, m_key = ts.time(), ts.strftime("%b %Y")
        monthly_r.setdefault(m_key, 0.0)

        if ts.date() != current_day:
            current_day, cooldown, daily_trades, daily_losses, active = ts.date(), {"CALL": None, "PUT": None}, 0, 0, None

        if active is not None:
            hi, lo, cp = float(row["High"]), float(row["Low"]), float(row["Close"])
            is_call, sl, tp, rr, risk, entry = active["dir"] == "CALL", active["sl"], active["tp"], active["rr"], active["risk"], active["entry"]
            outcome, r_chg = None, 0.0

            if not active["be_moved"]:
                if (is_call and hi >= entry + risk) or (not is_call and lo <= entry - risk):
                    active["sl"], sl, active["be_moved"] = entry, entry, True

            if (is_call and lo <= sl) or (not is_call and hi >= sl):
                outcome, r_chg = ("BE Stop (0.00R)", 0.0) if (active["be_moved"] and sl == entry) else ("SL Hit (-1.0R)", -1.0)
            elif (is_call and hi >= tp) or (not is_call and lo <= tp):
                outcome, r_chg = f"Target Hit (+{rr:.2f}R)", rr
            elif t >= datetime.time(15, 15):
                r_chg = round(((cp - entry) if is_call else (entry - cp)) / risk, 2) if risk > 0 else 0.0
                outcome = f"15:15 Close ({r_chg:+.2f}R)"

            if outcome:
                net_r += r_chg
                monthly_r[m_key] += r_chg
                wins += int(r_chg > 0)
                be_count += int(r_chg == 0)
                if r_chg < 0:
                    losses += 1
                    daily_losses += 1
                if "SL Hit" in outcome:
                    cooldown[active["dir"]] = ts + datetime.timedelta(minutes=15)
                line = f"- {active['ts'].strftime('%b %d %H:%M')} {active['dir']} [{active['reason']}] | {entry:.0f} (SL:{active['init_sl']:.0f} TP:{tp:.0f} [{active['tp_note']}]) | {active['strike']} -> {outcome}"
                print(line)
                results.append(line)
                active = None
                continue

        if not (datetime.time(9, 45) <= t <= datetime.time(14, 30)) or daily_trades >= 3 or daily_losses >= 2:
            continue

        orb = orb_map.get(ts.date())
        sig, reason = check_candle(row, orb["orb_hi"] if orb else None, orb["orb_lo"] if orb else None, daily_trades == 0)
        if sig and (cooldown[sig] is None or ts >= cooldown[sig]):
            daily_trades += 1
            is_call, spot, atr = (sig == "CALL"), float(row["Close"]), float(row["ATR_14"])
            base_mult = 3.0 if t < datetime.time(12, 0) else 2.25
            risk = 1.5 * atr
            init_sl = round(spot - risk, 2) if is_call else round(spot + risk, 2)
            tp, actual_rr, tp_note = get_pivot_adjusted_tp(spot, sig, atr, risk, base_mult, pivots_map.get(ts.date()))
            active = {
                "dir": sig, "reason": reason, "ts": ts, "entry": spot, "risk": risk, "rr": actual_rr,
                "sl": init_sl, "init_sl": init_sl, "be_moved": False,
                "tp": tp, "tp_note": tp_note, "strike": get_recommended_strike(spot, sig, ts.weekday())
            }

    if results:
        decided = wins + losses
        wr = round((wins / decided) * 100, 1) if decided > 0 else 0.0
        m_str = " | ".join(f"{m}: {r:+.1f}R" for m, r in monthly_r.items())
        report = f"60-Day Precision MTF+ORB+Pivot ({len(results)} Signals)\nWins: {wins} | Losses: {losses} | BE: {be_count} | Win Rate: {wr}%\nNet R-Multiple: {net_r:+.1f}R\nBy Month: {m_str}\n\nLast 20 Trades:\n" + "\n".join(results[-20:])
    else:
        report = "60-Day Precision MTF+ORB+Pivot: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()

