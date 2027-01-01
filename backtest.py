import os, datetime, pytz, requests
import yfinance as yf
import pandas as pd
import pandas_ta as ta

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram_alert(message):
    print("\n--- TELEGRAM BACKTEST REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}, timeout=10)

def get_recommended_strike(spot_price, direction, weekday):
    atm = round(spot_price / 50) * 50
    step, tag = (0, "ATM") if weekday in (0, 1, 4) else ((50, "1-Step ITM") if weekday == 2 else (100, "2-Step ITM"))
    strike = atm - step if direction == "CALL" else atm + step
    return f"{strike} {'CE' if direction == 'CALL' else 'PE'} ({tag})"

def check_candle(row, t):
    open_p, high_p, low_p, spot = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    ema9, ema20, ema50 = float(row["EMA_9"]), float(row["EMA_20"]), float(row["EMA_50"])
    ema9_p, ema20_p, ema50_p = float(row["EMA_9_PREV"]), float(row["EMA_20_PREV"]), float(row["EMA_50_PREV"])
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    macd_h, macd_hp = float(row["MACD_HIST"]), float(row["MACD_HIST_PREV"])
    atr = float(row["ATR_14"])

    if pd.isna(ema50_p) or pd.isna(atr) or pd.isna(macd_hp) or (high_p - low_p) <= 0:
        return "", ""

    body_ratio = 0.50 if t < datetime.time(10, 15) else 0.40
    rng = high_p - low_p
    ema_spread = abs(ema9 - ema20) >= (0.12 * atr)
    not_ext = abs(spot - ema20) <= (1.8 * atr)

    if (spot > ema50) and (spot > ema9 > ema20) and ((ema9 - ema9_p) > 0.04 * atr) and (ema20 > ema20_p) and ema_spread and (macd_l > macd_s) and (macd_h > macd_hp) and ((spot - open_p) >= body_ratio * rng) and not_ext:
        return "CALL", ("CROSSOVER" if (ema9 > ema20 and row["BARS_BULL"] <= 4) else "TREND")

    if (spot < ema50) and (spot < ema9 < ema20) and ((ema9_p - ema9) > 0.04 * atr) and (ema20 < ema20_p) and ema_spread and (macd_l < macd_s) and (macd_h < macd_hp) and ((open_p - spot) >= body_ratio * rng) and not_ext:
        return "PUT", ("CROSSOVER" if (ema9 < ema20 and row["BARS_BEAR"] <= 4) else "TREND")

    return "", ""

def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert(IST)

    for length in (9, 20, 50):
        df[f"EMA_{length}"] = ta.ema(df["Close"], length=length)
        df[f"EMA_{length}_PREV"] = df[f"EMA_{length}"].shift(1)

    bc = (df["EMA_9"] > df["EMA_20"]) & (df["EMA_9_PREV"] <= df["EMA_20_PREV"])
    sc = (df["EMA_9"] < df["EMA_20"]) & (df["EMA_9_PREV"] >= df["EMA_20_PREV"])
    df["BARS_BULL"] = bc.groupby(bc.cumsum()).cumcount().where(bc.cumsum() > 0, 999)
    df["BARS_BEAR"] = sc.groupby(sc.cumsum()).cumcount().where(sc.cumsum() > 0, 999)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"], df["MACD_SIGNAL"], df["MACD_HIST"] = macd["MACD_12_26_9"], macd["MACDs_12_26_9"], macd["MACDh_12_26_9"]
    df["MACD_HIST_PREV"] = df["MACD_HIST"].shift(1)
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results, monthly_r, net_r = [], {}, 0.0
    armed, banned = {"CALL": True, "PUT": True}, {"CALL": False, "PUT": False}
    cur_day, sl_cnt, tr_cnt, xo_used, exit_ts = None, 0, 0, False, None

    for i in range(1, len(df)):
        row, ts = df.iloc[i], df.index[i]
        t, m_key = ts.time(), ts.strftime("%b %Y")
        monthly_r.setdefault(m_key, 0.0)

        if ts.date() != cur_day:
            cur_day = ts.date()
            armed, banned = {"CALL": True, "PUT": True}, {"CALL": False, "PUT": False}
            sl_cnt, tr_cnt, xo_used, exit_ts = 0, 0, False, None

        if exit_ts is not None and ts <= exit_ts:
            continue

        if float(row["Low"]) <= float(row["EMA_9"]): armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_9"]): armed["PUT"] = True

        if not (datetime.time(9, 40) <= t <= datetime.time(14, 30)) or tr_cnt >= 3:
            continue

        sig, stype = check_candle(row, t)
        if not sig:
            continue

        valid_xo = (stype == "CROSSOVER") and (not xo_used)
        valid_tr = (stype == "TREND") and armed[sig] and (not banned[sig]) and (sl_cnt < 2)
        if not (valid_xo or valid_tr):
            continue

        armed[sig] = False
        tr_cnt += 1
        if stype == "CROSSOVER":
            xo_used, banned[sig] = True, False

        is_call = (sig == "CALL")
        spot, atr = float(row["Close"]), float(row["ATR_14"])
        risk = 1.5 * atr
        t_mult, r_rew = (3.0, 2.0) if t < datetime.time(12, 0) else (2.25, 1.5)

        init_sl = round(spot - risk, 2) if is_call else round(spot + risk, 2)
        cur_sl, moved_be = init_sl, False
        be_trig = round(spot + risk, 2) if is_call else round(spot - risk, 2)
        target = round(spot + t_mult * atr, 2) if is_call else round(spot - t_mult * atr, 2)
        strike = get_recommended_strike(spot, sig, ts.weekday())

        rest = df.iloc[i + 1:]
        rest = rest[rest.index.date == ts.date()]
        outcome, exit_ts = "", ts

        for f_ts, f_row in rest.iterrows():
            hi, lo, exit_ts = float(f_row["High"]), float(f_row["Low"]), f_ts
            if (is_call and lo <= cur_sl) or (not is_call and hi >= cur_sl):
                if moved_be:
                    outcome = "Breakeven (0.0R)"
                else:
                    outcome = "SL Hit (-1.0R)"
                    net_r -= 1.0
                    monthly_r[m_key] -= 1.0
                    sl_cnt += 1
                    banned[sig] = True
                break
            if (is_call and hi >= target) or (not is_call and lo <= target):
                outcome = f"Target Hit (+{r_rew:.1f}R)"
                net_r += r_rew
                monthly_r[m_key] += r_rew
                break
            if not moved_be and ((is_call and hi >= be_trig) or (not is_call and lo <= be_trig)):
                cur_sl, moved_be = spot, True

        if not outcome:
            eod_c = float(rest.iloc[-1]["Close"]) if not rest.empty else spot
            exit_ts = rest.index[-1] if not rest.empty else ts
            eod_r = round(((eod_c - spot) if is_call else (spot - eod_c)) / risk, 2)
            net_r += eod_r
            monthly_r[m_key] += eod_r
            outcome = f"EOD Close @{eod_c:.0f} ({eod_r:+.2f}R)"

        line = f"- {ts.strftime('%b %d %H:%M')} [{'XO' if stype == 'CROSSOVER' else 'TR'}] {sig} | {spot:.0f} (SL:{init_sl:.0f} TP:{target:.0f}) | {strike} -> {outcome}"
        print(line)
        results.append(line)

    if results:
        wins = sum(1 for r in results if "Target Hit" in r or "(+" in r)
        losses = sum(1 for r in results if "SL Hit" in r or "(-" in r)
        be = sum(1 for r in results if "Breakeven" in r)
        wr = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0
        m_str = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        report = f"60-Day EMA(9/20/50)+MACD ({len(results)} Signals)\nWins: {wins} | Losses: {losses} | BE: {be} | Win Rate: {wr}%\nNet R-Multiple: {net_r:+.1f}R\nBy Month: {m_str}\n\nLast 20 Trades:\n" + "\n".join(results[-20:])
    else:
        report = "60-Day EMA(9/20/50)+MACD: 0 signals found."

    send_telegram_alert(report)

if __name__ == "__main__":
    run_60day_backtest()
