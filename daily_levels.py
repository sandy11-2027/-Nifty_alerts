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
    print("\n--- TELEGRAM BRIEFING ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets.")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)

def calculate_value_area(day_5m_df, bins=25):
    low_min = float(day_5m_df["Low"].min())
    high_max = float(day_5m_df["High"].max())
    if high_max <= low_min:
        mid = round(high_max, 2)
        return mid, mid, mid

    step = (high_max - low_min) / bins
    price_bins = [low_min + i * step for i in range(bins + 1)]
    bin_centers = [round((price_bins[i] + price_bins[i + 1]) / 2, 2) for i in range(bins)]
    counts = [0.0] * bins

    has_vol = "Volume" in day_5m_df.columns and day_5m_df["Volume"].sum() > 0

    for _, row in day_5m_df.iterrows():
        c_low, c_high = float(row["Low"]), float(row["High"])
        weight = float(row["Volume"]) if has_vol else max(c_high - c_low, 1.0)
        touched = [
            idx for idx in range(bins)
            if price_bins[idx + 1] >= c_low and price_bins[idx] <= c_high
        ]
        if touched:
            share = weight / len(touched)
            for idx in touched:
                counts[idx] += share

    total_activity = sum(counts)
    poc_idx = counts.index(max(counts))
    poc = bin_centers[poc_idx]

    captured = counts[poc_idx]
    low_idx, high_idx = poc_idx, poc_idx
    while captured < 0.70 * total_activity and (low_idx > 0 or high_idx < bins - 1):
        up_val = counts[high_idx + 1] if high_idx < bins - 1 else -1
        dn_val = counts[low_idx - 1] if low_idx > 0 else -1
        if up_val >= dn_val:
            high_idx += 1
            captured += up_val
        else:
            low_idx -= 1
            captured += dn_val

    val = round(price_bins[low_idx], 2)
    vah = round(price_bins[high_idx + 1], 2)
    return poc, vah, val

def run_daily_briefing():
    now_ist = datetime.datetime.now(IST)
    if now_ist.weekday() >= 5 and now_ist.time() < datetime.time(15, 30):
        print("Weekend — skipping daily briefing.")
        return

    daily_df = yf.download("^NSEI", period="6mo", interval="1d", progress=False)
    weekly_df = yf.download("^NSEI", period="6mo", interval="1wk", progress=False)
    intraday_df = yf.download("^NSEI", period="5d", interval="5m", progress=False)

    if daily_df.empty or weekly_df.empty or intraday_df.empty:
        print("Failed to fetch Nifty data.")
        return

    for df in (daily_df, weekly_df, intraday_df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    daily_df["EMA_20"] = ta.ema(daily_df["Close"], length=20)
    daily_df["EMA_50"] = ta.ema(daily_df["Close"], length=50)
    daily_df["ATR_14"] = ta.atr(daily_df["High"], daily_df["Low"], daily_df["Close"], length=14)

    intraday_df.index = intraday_df.index.tz_convert(IST)

    # Filter strictly to regular NSE market hours (09:15 to 15:30 IST) to strip bad pre-market ticks
    intraday_df = intraday_df[
        (intraday_df.index.time >= datetime.time(9, 15))
        & (intraday_df.index.time <= datetime.time(15, 30))
    ]

    cutoff_date = now_ist.date() if now_ist.time() >= datetime.time(15, 35) else (now_ist.date() - datetime.timedelta(days=1))
    completed_days = sorted(list(set(d for d in intraday_df.index.date if d <= cutoff_date)))
    if not completed_days:
        print("No completed intraday session found.")
        return

    last_session_date = completed_days[-1]
    prev_5m = intraday_df[intraday_df.index.date == last_session_date]

    daily_completed = daily_df[daily_df.index.date <= last_session_date]
    prev_day = daily_completed.iloc[-1]

    pdh = round(float(prev_day["High"]), 2)
    pdl = round(float(prev_day["Low"]), 2)
    pdc = round(float(prev_day["Close"]), 2)
    daily_atr = round(float(prev_day["ATR_14"]), 1)
    d_ema20 = round(float(prev_day["EMA_20"]), 2)
    d_ema50 = round(float(prev_day["EMA_50"]), 2)

    # Multi-Day Swing Highs & Lows (5-Day & 20-Day)
    swing_5d_high = round(float(daily_completed["High"].tail(5).max()), 2)
    swing_5d_low = round(float(daily_completed["Low"].tail(5).min()), 2)
    swing_20d_high = round(float(daily_completed["High"].tail(20).max()), 2)
    swing_20d_low = round(float(daily_completed["Low"].tail(20).min()), 2)

    # Previous Completed Calendar Week High & Low (PWH / PWL)
    current_week_monday = last_session_date - datetime.timedelta(days=last_session_date.weekday())
    prev_weeks = weekly_df[weekly_df.index.date < current_week_monday]
    if not prev_weeks.empty:
        pwh = round(float(prev_weeks.iloc[-1]["High"]), 2)
        pwl = round(float(prev_weeks.iloc[-1]["Low"]), 2)
    else:
        pwh, pwl = swing_5d_high, swing_5d_low

    # Classic Daily Pivot Points
    pp = round((pdh + pdl + pdc) / 3, 2)
    r1 = round((2 * pp) - pdl, 2)
    s1 = round((2 * pp) - pdh, 2)
    r2 = round(pp + (pdh - pdl), 2)
    s2 = round(pp - (pdh - pdl), 2)

    # Value Area (POC, VAH, VAL) clamped safely within [PDL, PDH]
    poc, vah, val = calculate_value_area(prev_5m)
    vah = min(vah, pdh)
    val = max(val, pdl)
    poc = min(max(poc, val), vah)

    # Determine Overall Daily Bias
    if pdc > d_ema20 > d_ema50:
        bias = "BULLISH (Above Daily 20 & 50 EMA)"
        call_mults = (0.45, 0.80)
        put_mults = (0.30, 0.55)
    elif pdc < d_ema20 < d_ema50:
        bias = "BEARISH (Below Daily 20 & 50 EMA)"
        call_mults = (0.30, 0.55)
        put_mults = (0.45, 0.80)
    else:
        bias = "NEUTRAL / TRANSITION (Mixed Daily EMAs)"
        call_mults = (0.35, 0.65)
        put_mults = (0.35, 0.65)

    # ATR + Trend + Structural Confluence Target Selection
    min_call_t1 = round(call_mults[0] * daily_atr, 0)
    min_call_t2 = round(call_mults[1] * daily_atr, 0)

    all_res = sorted(set([r1, r2, pdh, pwh, swing_5d_high, swing_20d_high]))
    valid_res_t1 = [lvl for lvl in all_res if lvl >= vah + min_call_t1]
    call_t1 = valid_res_t1[0] if valid_res_t1 else round(vah + min_call_t1, 2)

    valid_res_t2 = [lvl for lvl in all_res if lvl >= max(vah + min_call_t2, call_t1 + (0.25 * daily_atr))]
    call_t2 = valid_res_t2[0] if valid_res_t2 else round(vah + min_call_t2, 2)

    min_put_t1 = round(put_mults[0] * daily_atr, 0)
    min_put_t2 = round(put_mults[1] * daily_atr, 0)

    all_sup = sorted(set([s1, s2, pdl, pwl, swing_5d_low, swing_20d_low]), reverse=True)
    valid_sup_t1 = [lvl for lvl in all_sup if lvl <= val - min_put_t1]
    put_t1 = valid_sup_t1[0] if valid_sup_t1 else round(val - min_put_t1, 2)

    valid_sup_t2 = [lvl for lvl in all_sup if lvl <= min(val - min_put_t2, put_t1 - (0.25 * daily_atr))]
    put_t2 = valid_sup_t2[0] if valid_sup_t2 else round(val - min_put_t2, 2)

    call_str = f"{call_t1:.2f} (+{call_t1 - vah:.0f} pts) / {call_t2:.2f} (+{call_t2 - vah:.0f} pts)"
    put_str = f"{put_t1:.2f} (-{val - put_t1:.0f} pts) / {put_t2:.2f} (-{val - put_t2:.0f} pts)"

    # Determine upcoming trading day
    target_day = last_session_date + datetime.timedelta(days=1)
    while target_day.weekday() >= 5:
        target_day += datetime.timedelta(days=1)

    msg = (
        f"📊 NIFTY 50 GAMEPLAN FOR {target_day.strftime('%a, %d %b %Y').upper()}\n"
        f"(Based on {last_session_date.strftime('%d %b')} Close: {pdc} | Daily ATR: {daily_atr} pts)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧭 Daily Bias: {bias}\n\n"
        f"📅 WEEKLY & MAJOR LEVELS\n"
        f"• Prev Week High (PWH): {pwh} | 20D High: {swing_20d_high}\n"
        f"• Prev Week Low (PWL): {pwl} | 20D Low: {swing_20d_low}\n\n"
        f"🔴 DAILY RESISTANCE ZONES\n"
        f"• R2 / 5D High: {r2} | {swing_5d_high}\n"
        f"• Prev Day High (PDH): {pdh}\n"
        f"• R1: {r1}\n\n"
        f"🟡 VALUE TRADE AREA (70% Vol Profile)\n"
        f"• Value Area High (VAH): {vah}\n"
        f"• Point of Control (POC): {poc}\n"
        f"• Value Area Low (VAL): {val}\n"
        f"• Central Pivot (PP): {pp}\n\n"
        f"🟢 DAILY SUPPORT ZONES\n"
        f"• Prev Day Low (PDL): {pdl}\n"
        f"• S1: {s1}\n"
        f"• S2 / 5D Low: {s2} | {swing_5d_low}\n\n"
        f"💡 How to Use Tomorrow:\n"
        f"• Above {vah} -> Favor CALL breakouts toward {call_str}\n"
        f"• Below {val} -> Favor PUT breakdowns toward {put_str}\n"
        f"• Inside {val}–{vah} -> Choppy value zone; be selective near {poc}"
    )

    send_telegram_alert(msg)

if __name__ == "__main__":
    run_daily_briefing()
