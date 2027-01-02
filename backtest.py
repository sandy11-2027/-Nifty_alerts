import os, datetime, pytz, requests, yfinance as yf, pandas as pd, pandas_ta as ta

TOKEN, CHAT_ID = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")

# Simple MACD (12, 36, 9) fast-line crossover + VWAP (no histogram, no zero-line logic)
MACD_FAST = 12
MACD_SLOW = 36
MACD_SIGNAL = 9
MIN_MACD_SEP_ATR = 0.0

# Risk & Multi-Target ATR settings
SL_ATR_MULT = 1.5
TP_ATR_MULTS = (3.0, 4.5, 6.0)  # TP1, TP2, TP3 in ATR units from entry (2R, 3R, 4R vs 1.5R SL)

# No-overlap & Cooldown settings
NO_OVERLAP_COOLDOWN_MIN = 30
BLOCK_OPP_AFTER_SL = True
REQUIRE_VWAP_CONFIRM = False  # Optional: require previous bar to also sit on VWAP side
AUDIT_LEG_MATH = True         # Prints realized_r, rem_r, total_r on 15:15 / EOD closes


def send_telegram_alert(msg):
    print("--- TELEGRAM BACKTEST REPORT ---\n" + msg)
    if not TOKEN or not CHAT_ID:
        print("Missing Telegram secrets.")
        return
    url = f"https://{'.'.join(['api', 'telegram', 'org'])}/bot{TOKEN}/sendMessage"
    chunks, cur = [], ""
    for line in msg.splitlines(keepends=True):
        if len(cur) + len(line) > 3800:
            chunks.append(cur)
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur)

    for idx, chunk in enumerate(chunks, 1):
        try:
            r = requests.post(url, json={"chat_id": CHAT_ID, "text": chunk}, timeout=10)
            print(f"Telegram chunk {idx}/{len(chunks)}:", r.status_code, r.text)
        except requests.RequestException as e:
            print("Telegram error:", e)


def get_strike(spot, d, wd):
    atm = round(spot / 50) * 50
    step, tag = (0, "ATM") if wd in (0, 1, 4) else ((50, "1-Step ITM") if wd == 2 else (100, "2-Step ITM"))
    return f"{atm - step if d == 'CALL' else atm + step} {'CE' if d == 'CALL' else 'PE'} ({tag})"


def compute_atr(df, p=14):
    pc = df.groupby(df.index.date)["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.groupby(df.index.date).transform(lambda s: s.ewm(alpha=1 / p, min_periods=1, adjust=False).mean())


def compute_vwap(df):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    if "Volume" not in df.columns:
        return tp.groupby(df.index.date).expanding().mean().reset_index(level=0, drop=True)

    vol = df["Volume"].fillna(0.0)
    day_vol = vol.groupby(df.index.date).cumsum()
    pv_cum = (tp * vol).groupby(df.index.date).cumsum()
    tp_cum = tp.groupby(df.index.date).expanding().mean().reset_index(level=0, drop=True)
    return pv_cum.div(day_vol).where(day_vol > 0, tp_cum)


def compute_pivots(df):
    sess = df.groupby(df.index.date).agg(H=("High", "max"), L=("Low", "min"), C=("Close", "last")).shift(1)
    piv = {}
    for dt, r in sess.dropna().iterrows():
        h, l, c = float(r["H"]), float(r["L"]), float(r["C"])
        pp = (h + l + c) / 3.0
        piv[dt] = {
            "PP": pp,
            "R1": 2 * pp - l,
            "S1": 2 * pp - h,
            "R2": pp + (h - l),
            "S2": pp - (h - l),
            "R3": h + 2 * (pp - l),
            "S3": l - 2 * (h - pp),
        }
    return piv


def check_candle(row, prev_row=None, skips=None):
    req = ("VWAP", "MACD_L", "MACD_S", "ML_1", "MS_1", "ATR_14")
    if any(pd.isna(row[c]) for c in req):
        return "", ""

    op, hi, lo, spot = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    vwap, atr = float(row["VWAP"]), float(row["ATR_14"])
    ml, ms, ml_1, ms_1 = float(row["MACD_L"]), float(row["MACD_S"]), float(row["ML_1"]), float(row["MS_1"])

    if atr <= 0 or (hi - lo) <= 0 or (SL_ATR_MULT * atr) > 65.0:
        return "", ""

    sep_ok = abs(ml - ms) >= (MIN_MACD_SEP_ATR * atr)
    prev_ok_call = True
    prev_ok_put = True
    if REQUIRE_VWAP_CONFIRM and prev_row is not None and pd.notna(prev_row.get("VWAP")):
        prev_ok_call = float(prev_row["Close"]) > float(prev_row["VWAP"])
        prev_ok_put = float(prev_row["Close"]) < float(prev_row["VWAP"])

    # CALL: above VWAP + bullish candle + MACD (12,36,9) fast line crosses above signal line
    if spot > vwap and prev_ok_call and spot > op and (ml_1 <= ms_1) and (ml > ms):
        if not sep_ok:
            if skips is not None:
                skips["macd_sep"] = skips.get("macd_sep", 0) + 1
            return "", ""
        return "CALL", "VWAP-MACD-Cross"

    # PUT: below VWAP + bearish candle + MACD (12,36,9) fast line crosses below signal line
    if spot < vwap and prev_ok_put and spot < op and (ml_1 >= ms_1) and (ml < ms):
        if not sep_ok:
            if skips is not None:
                skips["macd_sep"] = skips.get("macd_sep", 0) + 1
            return "", ""
        return "PUT", "VWAP-MACD-Cross"

    return "", ""


def compute_metrics(r_list):
    if not r_list:
        return 0.0, 0.0, 0.0
    cum, peak, max_dd = 0.0, 0.0, 0.0
    gross_win, gross_loss = 0.0, 0.0
    for r in r_list:
        cum += r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
        if r > 0:
            gross_win += r
        elif r < 0:
            gross_loss += abs(r)
    expectancy = cum / len(r_list)
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    return expectancy, pf, max_dd


def _price_to_r(entry, price, risk, is_call):
    if risk <= 0:
        return 0.0
    return ((price - entry) if is_call else (entry - price)) / risk


def _close_trade(act, exit_price, label, ts, mk, m_r, r_hist, res, cd, blocked_dirs, exit_counts):
    ic = act["dir"] == "CALL"
    ent, rsk = act["entry"], act["risk"]
    remaining_w = sum(act["leg_weights"])
    rem_r = _price_to_r(ent, exit_price, rsk, ic) * remaining_w
    total_r = round(act["realized_r"] + rem_r, 2)

    if AUDIT_LEG_MATH and ("15:15" in label or "EOD" in label):
        print(
            f"  [AUDIT] {act['ts'].strftime('%b %d %H:%M')} risk={rsk:.2f} "
            f"realized={act['realized_r']:+.2f}R rem_w={remaining_w:.2f} rem_r={rem_r:+.2f}R total={total_r:+.2f}R"
        )

    m_r.setdefault(mk, 0.0)
    m_r[mk] += total_r
    r_hist.append(total_r)

    wins_inc = int(total_r > 0)
    loss_inc = int(total_r < 0)

    if "SL Hit" in label:
        exit_counts["sl"] += 1
    elif "Trail SL" in label:
        exit_counts["trail"] += 1
    elif "15:15" in label or "EOD" in label:
        exit_counts["eod"] += 1
    else:
        exit_counts["tp3"] += 1

    exit_cd = ts + datetime.timedelta(minutes=NO_OVERLAP_COOLDOWN_MIN)
    cd[act["dir"]] = exit_cd
    cd["GLOBAL"] = exit_cd

    if BLOCK_OPP_AFTER_SL and "SL Hit" in label and total_r < 0:
        opp_dir = "PUT" if ic else "CALL"
        blocked_dirs.add(opp_dir)

    legs_str = ",".join(act["hits"]) if act["hits"] else "None"
    ln = (
        f"- {act['ts'].strftime('%b %d %H:%M')} {act['dir']} [{act['reason']}] | "
        f"{ent:.0f} (SL:{act['init_sl']:.0f} TP1:{act['tp1']:.0f} TP2:{act['tp2']:.0f} TP3:{act['tp3']:.0f}) | "
        f"{act['strk']} | Legs:[{legs_str}] -> {label} ({total_r:+.2f}R)"
    )
    print(ln)
    res.append(ln)
    return total_r, wins_inc, loss_inc


def run_60day_backtest():
    df = yf.download("^NSEI", period="60d", interval="5m", progress=False)
    if df.empty:
        return print("No data fetched.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df.index = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)

    macd = ta.macd(df["Close"], fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL)
    if macd is None or macd.empty:
        return print("MACD calculation failed.")

    macd_col = f"MACD_{MACD_FAST}_{MACD_SLOW}_{MACD_SIGNAL}"
    macds_col = f"MACDs_{MACD_FAST}_{MACD_SLOW}_{MACD_SIGNAL}"
    if macd_col not in macd.columns or macds_col not in macd.columns:
        macd_col = next(c for c in macd.columns if c.startswith("MACD_"))
        macds_col = next(c for c in macd.columns if c.startswith("MACDs_"))

    df["MACD_L"] = macd[macd_col]
    df["MACD_S"] = macd[macds_col]
    df["ML_1"] = df["MACD_L"].shift(1)
    df["MS_1"] = df["MACD_S"].shift(1)
    df["VWAP"] = compute_vwap(df)
    df["ATR_14"] = compute_atr(df, 14)

    res, r_hist, m_r = [], [], {}
    cd = {"CALL": None, "PUT": None, "GLOBAL": None}
    blocked_dirs = set()
    skips = {"macd_sep": 0, "cooldown": 0, "opp_sl_block": 0}
    exit_counts = {"sl": 0, "trail": 0, "eod": 0, "tp3": 0}
    c_day, d_tr, d_ls, net_r, wins, losses, act = None, 0, 0, 0.0, 0, 0, None

    for i in range(2, len(df)):
        row, prev_row, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        t, mk = ts.time(), ts.strftime("%b %Y")
        m_r.setdefault(mk, 0.0)

        if ts.date() != c_day:
            if act is not None and i > 2:
                prev_ts = df.index[i - 1]
                prev_mk = prev_ts.strftime("%b %Y")
                tot_r, w_inc, l_inc = _close_trade(
                    act, float(prev_row["Close"]), "EOD Close", prev_ts, prev_mk, m_r, r_hist, res, cd, blocked_dirs, exit_counts
                )
                net_r += tot_r
                wins += w_inc
                losses += l_inc
            c_day = ts.date()
            cd = {"CALL": None, "PUT": None, "GLOBAL": None}
            blocked_dirs = set()
            d_tr, d_ls, act = 0, 0, None

        if act is not None:
            hi, lo, cp, ic = float(row["High"]), float(row["Low"]), float(row["Close"]), act["dir"] == "CALL"
            sl, rsk, ent = act["sl"], act["risk"], act["entry"]
            closed = False

            if (ic and lo <= sl) or (not ic and hi >= sl):
                label = "SL Hit" if not act["hits"] else f"Trail SL ({act['hits'][-1]})"
                tot_r, w_inc, l_inc = _close_trade(act, sl, label, ts, mk, m_r, r_hist, res, cd, blocked_dirs, exit_counts)
                net_r += tot_r
                wins += w_inc
                losses += l_inc
                if tot_r < 0:
                    d_ls += 1
                act, closed = None, True

            if not closed:
                for idx_tp in range(len(act["tps"])):
                    if act["tp_done"][idx_tp]:
                        continue
                    tp_price = act["tps"][idx_tp]
                    hit_tp = (ic and hi >= tp_price) or (not ic and lo <= tp_price)
                    if hit_tp:
                        w = act["leg_weights"][idx_tp]
                        act["realized_r"] += _price_to_r(ent, tp_price, rsk, ic) * w
                        act["leg_weights"][idx_tp] = 0.0
                        act["tp_done"][idx_tp] = True
                        act["hits"].append(f"TP{idx_tp + 1}")
                        if idx_tp == 0:
                            act["sl"] = ent
                        elif idx_tp == 1:
                            act["sl"] = act["tps"][0]

                if all(act["tp_done"]):
                    tot_r, w_inc, l_inc = _close_trade(
                        act, act["tps"][-1], "TP3 Full", ts, mk, m_r, r_hist, res, cd, blocked_dirs, exit_counts
                    )
                    net_r += tot_r
                    wins += w_inc
                    losses += l_inc
                    act, closed = None, True

            if not closed and t >= datetime.time(15, 15):
                tot_r, w_inc, l_inc = _close_trade(act, cp, "15:15 Close", ts, mk, m_r, r_hist, res, cd, blocked_dirs, exit_counts)
                net_r += tot_r
                wins += w_inc
                losses += l_inc
                if tot_r < 0:
                    d_ls += 1
                act = None
                continue

        if act is not None:
            continue
        if not (datetime.time(9, 40) <= t <= datetime.time(13, 45)) or d_tr >= 4 or d_ls >= 2:
            continue

        sig, rsn = check_candle(row, prev_row, skips)
        if not sig:
            continue
        if cd["GLOBAL"] is not None and ts < cd["GLOBAL"]:
            skips["cooldown"] += 1
            continue
        if sig in blocked_dirs:
            skips["opp_sl_block"] += 1
            continue

        d_tr += 1
        ic, sp, atr = (sig == "CALL"), float(row["Close"]), float(row["ATR_14"])
        rsk = round(SL_ATR_MULT * atr, 2)
        sl = round(sp - rsk, 2) if ic else round(sp + rsk, 2)
        tps = [round(sp + m * atr, 2) if ic else round(sp - m * atr, 2) for m in TP_ATR_MULTS]
        act = {
            "dir": sig,
            "reason": rsn,
            "ts": ts,
            "entry": sp,
            "risk": rsk,
            "init_sl": sl,
            "sl": sl,
            "tps": tps,
            "tp1": tps[0],
            "tp2": tps[1],
            "tp3": tps[2],
            "tp_done": [False, False, False],
            "leg_weights": [1 / 3, 1 / 3, 1 / 3],
            "hits": [],
            "realized_r": 0.0,
            "strk": get_strike(sp, sig, ts.weekday()),
        }

    exp_r, pf, max_dd = compute_metrics(r_hist)
    pf_str = "inf" if pf == float("inf") else f"{pf:.2f}"
    wr = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0.0
    skip_str = f"Skips -> MACD_Sep:{skips['macd_sep']} Cooldown30m:{skips['cooldown']} OppSLBlock:{skips['opp_sl_block']}"
    exit_str = f"Exits -> SL:{exit_counts['sl']} Trail:{exit_counts['trail']} 15:15/EOD:{exit_counts['eod']} TP3:{exit_counts['tp3']}"
    if res:
        rep = (
            f"60-Day VWAP + MACD(12,36,9) SL:{SL_ATR_MULT}ATR TPs:{TP_ATR_MULTS} CD:{NO_OVERLAP_COOLDOWN_MIN}m ({len(res)} Signals)\n"
            f"Wins: {wins} | Losses: {losses} | Win Rate: {wr}%\n"
            f"Net R: {net_r:+.1f}R | Exp: {exp_r:+.2f}R | PF: {pf_str} | MaxDD: -{max_dd:.1f}R\n"
            f"{exit_str} | {skip_str}\n"
            f"By Month: {' | '.join(f'{m}: {r:+.1f}R' for m, r in m_r.items())}\n\n"
            f"Last 20 Trades:\n" + "\n".join(res[-20:])
        )
    else:
        rep = f"60-Day VWAP + MACD(12,36,9): 0 signals found. ({skip_str})"
    send_telegram_alert(rep)


if __name__ == "__main__":
    run_60day_backtest()
