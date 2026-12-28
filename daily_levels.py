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
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)

def calculate_value_area(day_5m_df, bins=25):
    """
    Approximates Point of Control (POC), Value Area High (VAH), and Value Area Low (VAL)
    containing ~70% of prior session's trading activity from 5m candles.
    """
    low_min = float(day_5m_df["Low"].min())
    high_max = float(day_5m_df["High"].max())
    if high_max <= low_min:
        mid = round(high_max, 2)
        return mid, mid, mid

    step = (high_max - low_min) / bins
    price_bins = [low_min + i * step for i in range(bins + 1)]
    bin_centers = [round((price_bins[i] + price_bins[i + 1]) / 2, 2) for i in range(bins)]
    counts = [0.0] * bins

    # Weight by volume if available (>0), otherwise by candle range activity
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

    # Expand outward from POC until 70% of session activity is captured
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
    if now_ist.weekday() >= 5:
        print("Weekend — skipping daily briefing.")
        return

    # 1. Fetch Daily Candles for Swing S/R, Pivots & Daily ATR
    daily_df = yf.download("^NSEI", period="3mo", interval="1d", progress=False)
    intraday_df = yf.download("^NSEI", period="5d", interval="5m", progress=False)

    if daily_df.empty or intraday_df.empty:
        print("Failed to fetch Nifty data.")
        return

    if isinstance(daily_df.columns, pd.MultiIndex):
        daily_df.columns = daily_df.columns.get_level_values(0)
    if isinstance(intraday_df.columns, pd.MultiIndex):
        intraday_df.columns = intraday_df.columns.get_level_values(0)

    daily_df["EMA_20"] = ta.ema(daily_df["Close"], length=20)
    daily_df["EMA_50"] = ta.ema(daily_df["Close"], length=50)
    daily_df["ATR_14"] = ta.atr(daily_df["High"], daily_df["Low"], daily_df["Close"], length=14)

    # Use the last completed trading day (exclude today's partial candle if run after 09:15 IST)
    intraday_df.index = intraday_df.index.tz_convert(IST)
    completed_days = sorted(list(set(d for d in intraday_df.index.date if d < now_ist.date())))
    if not completed_days:
        print("No prior completed intraday session found.")
        return

    last_session_date = completed_days[-1]
    prev_5m = intraday_df[intraday_df.index.date == last_session_date]

    # Align daily candle with the last completed session
    daily_completed = daily_df[daily_df.index.date <= last_session_date]
    prev_day = daily_completed.iloc[-1]

    pdh = round(float(prev_day["High"]), 2)
    pdl = round(float(prev_day["Low"]), 2)
    pdc = round(float(prev_day["Close"]), 2)
    daily_atr = round(float(prev_day["ATR_14"]), 1)
    d_ema20 = round(float(prev_day["EMA_20"]), 2)
    d_ema50 = round(float(prev_day["EMA_50"]), 2)

    # 5-Day Swing High / Low
    swing_5d_high = round(float(daily_completed["High"].tail(5).max()), 2)
    swing_5d_low = round(float(daily_completed["Low"].tail(5).min()), 2)

    # Classic Pivot Points
    pp = round((pdh + pdl + pdc) / 3, 2)
    r1 = round((2 * pp) - pdl, 2)
    s1 = round((2 * pp) - pdh, 2)
    r2 = round(pp + (pdh - pdl), 2)
    s2 = round(pp - (pdh - pdl), 2)

    # Value Area (POC, VAH, VAL)
    poc, vah, val = calculate_value_area(prev_5m)

    # Determine Overall Daily Bias
    if pdc > d_ema20 > d_ema50:
        bias = "BULLISH (Above Daily 20 & 50 EMA)"
    elif pdc < d_ema20 < d_ema50:
        bias = "BEARISH (Below Daily 20 & 50 EMA)"
    else:
        bias = "NEUTRAL / TRANSITION (Mixed Daily EMAs)"

    msg = (
        f"📊 NIFTY 50 PRE-MARKET GAMEPLAN ({now_ist.strftime('%a, %d %b %Y')})\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧭 Daily Bias: {bias}\n"
        f"📍 Prev Close: {pdc} | Daily ATR: {daily_atr} pts\n\n"
        f"🔴 KEY RESISTANCE ZONES\n"
        f"• R2 / 5D High: {r2} | {swing_5d_high}\n"
        f"• R1: {r1}\n"
        f"• Prev Day High (PDH): {pdh}\n\n"
        f"🟡 VALUE TRADE AREA (70% Vol Profile)\n"
        f"• Value Area High (VAH): {vah}\n"
        f"• Point of Control (POC): {poc}\n"
        f"• Value Area Low (VAL): {val}\n"
        f"• Central Pivot (PP): {pp}\n\n"
        f"🟢 KEY SUPPORT ZONES\n"
        f"• Prev Day Low (PDL): {pdl}\n"
        f"• S1: {s1}\n"
        f"• S2 / 5D Low: {s2} | {swing_5d_low}\n\n"
        f"💡 How to Use Today:\n"
        f"• Above {vah} -> Favor CALL breakouts toward {pdh} / {r1}\n"
        f"• Below {val} -> Favor PUT breakdowns toward {pdl} / {s1}\n"
        f"• Inside {val}–{vah} -> Choppy value zone; be selective near {poc}"
    )

    send_telegram_alert(msg)

if __name__ == "__main__":
    run_daily_briefing()
