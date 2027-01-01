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
    print("\n--- TELEGRAM BACKTEST REPORT ---\n" + message)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram secrets.")
        return
    host = ".".join(["api", "telegram", "org"])
    url = f"https://{host}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message[:3800]}
    res = requests.post(url, json=payload, timeout=10)
    print("Telegram response:", res.status_code, res.text)


def get_recommended_strike(spot_price, direction, weekday):
    atm_strike = round(spot_price / 50) * 50
    if weekday in (0, 1, 4):   # Mon, Tue, Fri -> ATM
        step, tag = 0, "ATM"
    elif weekday == 2:         # Wednesday -> 1-Step ITM
        step, tag = 50, "1-Step ITM"
    else:                      # Thursday -> 2-Step ITM
        step, tag = 100, "2-Step ITM"

    strike = atm_strike - step if direction == "CALL" else atm_strike + step
    opt_type = "CE" if direction == "CALL" else "PE"
    return f"{strike} {opt_type} ({tag})"


def check_candle(row):
    open_p = float(row["Open"])
    high_p = float(row["High"])
    low_p = float(row["Low"])
    spot = float(row["Close"])

    ema9, ema36, ema50 = float(row["EMA_9"]), float(row["EMA_36"]), float(row["EMA_50"])
    ema9_prev, ema36_prev, ema50_prev = (
        float(row["EMA_9_PREV"]),
        float(row["EMA_36_PREV"]),
        float(row["EMA_50_PREV"]),
    )
    macd_l, macd_s = float(row["MACD_LINE"]), float(row["MACD_SIGNAL"])
    atr = float(row["ATR_14"])

    if pd.isna(ema50_prev) or pd.isna(atr):
        return ""

    min_slope = 0.04 * atr
    ema_rising = ((ema9 - ema9_prev) > min_slope) and (ema36 > ema36_prev)
    ema_falling = ((ema9_prev - ema9) > min_slope) and (ema36 < ema36_prev)

    not_overextended = abs(spot - ema36) <= (1.8 * atr)

    candle_range = high_p - low_p
    if candle_range <= 0:
        return ""
    strong_bull_body = (spot - open_p) >= (0.40 * candle_range)
    strong_bear_body = (open_p - spot) >= (0.40 * candle_range)

    if (
        (spot > ema50)
        and (spot > ema9 > ema36)
        and ema_rising
        and (macd_l > macd_s)
        and strong_bull_body
        and not_overextended
    ):
        return "CALL"

    if (
        (spot < ema50)
        and (spot < ema9 < ema36)
        and ema_falling
        and (macd_l < macd_s)
        and strong_bear_body
        and not_overextended
    ):
        return "PUT"

    return ""


def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        print("No data fetched.")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert(IST)

    df["EMA_9"] = ta.ema(df["Close"], length=9)
    df["EMA_36"] = ta.ema(df["Close"], length=36)
    df["EMA_50"] = ta.ema(df["Close"], length=50)

    df["EMA_9_PREV"] = df["EMA_9"].shift(1)
    df["EMA_36_PREV"] = df["EMA_36"].shift(1)
    df["EMA_50_PREV"] = df["EMA_50"].shift(1)

    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    df["MACD_LINE"] = macd["MACD_12_26_9"]
    df["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    results = []
    monthly_r = {}
    last_signal_time = {"CALL": None, "PUT": None}
    armed = {"CALL": True, "PUT": True}
    current_day = None

    # Option 1: Track SLs per direction
    morning_sl_count = {"CALL": 0, "PUT": 0}
    afternoon_sl_count = {"CALL": 0, "PUT": 0}
    daily_trade_count = 0
    active_trade_until = None
    net_r = 0.0

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        t = ts.time()
        weekday = ts.weekday()
        month_key = ts.strftime("%b %Y")
        monthly_r.setdefault(month_key, 0.0)

        if ts.date() != current_day:
            current_day = ts.date()
            armed = {"CALL": True, "PUT": True}
            morning_sl_count = {"CALL": 0, "PUT": 0}
            afternoon_sl_count = {"CALL": 0, "PUT": 0}
            daily_trade_count = 0
            active_trade_until = None

        # Keep re-arming logic updated on pullbacks to EMA 9
        if float(row["Low"]) <= float(row["EMA_9"]):
            armed["CALL"] = True
        if float(row["High"]) >= float(row["EMA_9"]):
            armed["PUT"] = True

        # Avoid overlapping trades: skip candles until the active trade exits
        if active_trade_until is not None and ts <= active_trade_until:
            continue

        in_session = datetime.time(9, 40) <= t <= datetime.time(14, 20)
        if not in_session:
            continue

        sig = check_candle(row)

        if sig != "" and armed[sig]:
            opp_sig = "PUT" if sig == "CALL" else "CALL"
            is_afternoon_session = t >= datetime.time(12, 30)

            # Option 2 & 3: Session-based SL cap (2 in morning, reset to max 1 in afternoon per direction)
            if not is_afternoon_session:
                if morning_sl_count[sig] >= 2:
                    continue
            else:
                if afternoon_sl_count[sig] >= 1:
                    continue

            # Option 2: Grant +1 bonus trade slot if opposite direction took 2 morning SLs (Reversal Slot)
            has_reversal_bonus = is_afternoon_session and (morning_sl_count[opp_sig] >= 2)
            max_trades = 4 if has_reversal_bonus else 3
            if daily_trade_count >= max_trades:
                continue

            if last_signal_time[sig] is not None:
                if (ts - last_signal_time[sig]).total_seconds() / 60.0 < 15:
                    continue

            is_call = (sig == "CALL")
            spot = float(row["Close"])
            atr = float(row["ATR_14"])
            is_morning = t < datetime.time(12, 0)
            target_mult = 3.0 if is_morning else 2.25
            r_reward = 2.0 if is_morning else 1.5

            sl = round(spot - (1.5 * atr), 2) if is_call else round(spot + (1.5 * atr), 2)
            target = round(spot + (target_mult * atr), 2) if is_call else round(spot - (target_mult * atr), 2)

            same_day_rest = df.iloc[i + 1:]
            same_day_rest = same_day_rest[same_day_rest.index.date == ts.date()]

            outcome = None
            exit_ts = None
            trade_r = 0.0
            hit_sl = False

            for future_ts, future_row in same_day_rest.iterrows():
                hi, lo = float(future_row["High"]), float(future_row["Low"])
                if is_call:
                    if lo <= sl:
                        outcome = "SL Hit (-1R)"
                        trade_r = -1.0
                        hit_sl = True
                        exit_ts = future_ts
                        break
                    if hi >= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        trade_r = r_reward
                        exit_ts = future_ts
                        break
                else:
                    if hi >= sl:
                        outcome = "SL Hit (-1R)"
                        trade_r = -1.0
                        hit_sl = True
                        exit_ts = future_ts
                        break
                    if lo <= target:
                        outcome = f"Target Hit (+{r_reward}R)"
                        trade_r = r_reward
                        exit_ts = future_ts
                        break

            # Remove "Open at Close" trades (only record trades that hit SL or Target)
            if outcome is None:
                continue

            last_signal_time[sig] = ts
            armed[sig] = False
            daily_trade_count += 1
            active_trade_until = exit_ts
            net_r += trade_r
            monthly_r[month_key] += trade_r

            if hit_sl:
                if not is_afternoon_session:
                    morning_sl_count[sig] += 1
                else:
                    afternoon_sl_count[sig] += 1

            strike = get_recommended_strike(spot, sig, weekday)
            line = (
                f"- {ts.strftime('%b %d %H:%M')} {sig} | {spot:.0f} "
                f"(SL:{sl:.0f} TP:{target:.0f}) | {strike} -> {outcome} "
                f"[Exit {exit_ts.strftime('%H:%M')}]"
            )
            print(line)
            results.append(line)

    if results:
        wins = sum(1 for r in results if "Target Hit" in r)
        losses = sum(1 for r in results if "SL Hit" in r)
        closed = wins + losses
        win_rate = round((wins / closed) * 100, 1) if closed > 0 else 0
        month_summary = " | ".join([f"{m}: {r:+.1f}R" for m, r in monthly_r.items()])
        header = (
            f"60-Day Live-Synced EMA(9/36/50)+MACD ({len(results)} Closed Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {win_rate}%\n"
            f"Net R-Multiple: {net_r:+.1f}R\n"
            f"By Month: {month_summary}\n\n"
            f"Last 20 Trades:\n"
        )
        report = header + "\n".join(results[-20:])
    else:
        report = "60-Day Live-Synced EMA(9/36/50)+MACD: 0 closed signals found."

    send_telegram_alert(report)


if __name__ == "__main__":
    run_60day_backtest()
