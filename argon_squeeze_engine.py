import os
import time
import datetime
import requests
import numpy as np
import pandas as pd
import yfinance as yf

SQUEEZE_WATCHLIST = [
    # =========================================================================
    # KOYFIN SCREEN 1: TOP 24 "CLASSIC POWDER KEG" SETUPS
    # Ranked by: Short % of Float (14.8%–34.8%) + Days to Cover + >50D SMA Uptrend
    # =========================================================================
    "PCT", "EOSE", "HTZ", "GRPN", "UPST", "ENVX", "SMR", "EVGO",
    "NVAX", "SANA", "LUNR", "SOUN", "ASTS", "RGTI", "HIMS", "IONQ",
    "BBAI", "ZIM", "RKLB", "MARA", "ANF", "CLSK", "MSTR", "CVNA",

    # =========================================================================
    # KOYFIN SCREEN 2: TOP 24 "TURNAROUND & EARNINGS SHOCK" SETUPS (DEDUPLICATED)
    # Ranked by: Short Squeeze Fuel + YoY Gross Margin Expansion + EPS Beat
    # =========================================================================
    "RKT", "FLNC", "SOFI", "QXO", "IREN", "LITE", "BROS", "ALAB",
    "CAVA", "LYFT", "COIN", "AFRM", "HOOD", "DOCS", "DUOL", "MU",
    "TOST", "SPOT", "COHR", "TWLO", "SHOP", "PLTR", "NET", "FTNT"
]

# ONLY put stocks you CURRENTLY hold in an active trade here, with your entry price!
# Example when holding a trade: ACTIVE_TRADES = {"CVNA": 185.50}
# Leave empty {} when you have no open squeeze trades so you get ZERO false exit noise.
ACTIVE_TRADES = {}

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEC_HEADERS = {"User-Agent": "ArgonQuantResearch contact@argonquant.org"}

_CIK_CACHE = None

def get_cik_map():
    global _CIK_CACHE
    if _CIK_CACHE is not None:
        return _CIK_CACHE
    try:
        res = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=10)
        if res.status_code == 200:
            data = res.json()
            _CIK_CACHE = {item["ticker"].upper(): str(item["cik_str"]).zfill(10) for item in data.values()}
            return _CIK_CACHE
    except Exception as e:
        print(f"[WARN] SEC CIK map fetch failed: {e}")
    _CIK_CACHE = {}
    return _CIK_CACHE

def send_telegram(message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"\n[LOG ONLY - NO TELEGRAM CREDENTIALS]\n{message}")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    chunks = [message[i:i+3900] for i in range(0, len(message), 3900)]
    for chunk in chunks:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
        try:
            res = requests.post(url, json=payload, timeout=15)
            if res.status_code != 200:
                print(f"[ERROR] Telegram API ({res.status_code}): {res.text}")
        except Exception as e:
            print(f"[ERROR] Telegram request failed: {e}")

# ==============================================================================
# 2. SEC DILUTION & FUNDAMENTAL RISK ENGINE
# ==============================================================================
def audit_sec_and_fundamental_risks(ticker: str, info: dict):
    flags = []
    fatal_risk = False

    cik_map = get_cik_map()
    cik = cik_map.get(ticker.upper())
    if cik:
        try:
            url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            res = requests.get(url, headers=SEC_HEADERS, timeout=10)
            if res.status_code == 200:
                recent = res.json().get("filings", {}).get("recent", {})
                forms = recent.get("form", [])
                dates = recent.get("filingDate", [])
                cutoff = (datetime.date.today() - datetime.timedelta(days=75)).isoformat()
                dilution_forms = {"S-3", "S-3/A", "S-1", "S-1/A", "424B5", "424B3"}
                found = [f"{f} ({d})" for f, d in zip(forms, dates) if d >= cutoff and f in dilution_forms]
                if found:
                    flags.append(f"⚠️ <b>SEC Dilution Filing:</b> {', '.join(found[:2])}")
                    fatal_risk = True
        except Exception:
            pass

    total_cash = float(info.get("totalCash", 0) or 0)
    op_cashflow = float(info.get("operatingCashflow", 0) or 0)
    if op_cashflow < 0 and total_cash > 0:
        runway_months = (total_cash / abs(op_cashflow)) * 12.0
        if runway_months < 6.0:
            flags.append(f"⚠️ <b>Cash Cliff:</b> ~{runway_months:.1f} mos cash remaining")
            fatal_risk = True

    bid = float(info.get("bid", 0) or 0)
    ask = float(info.get("ask", 0) or 0)
    if bid > 0 and ask > 0:
        spread_pct = ((ask - bid) / ask) * 100.0
        if spread_pct > 2.0:
            flags.append(f"⚠️ <b>Wide Spread:</b> {spread_pct:.2f}% slippage risk")

    if fatal_risk or len(flags) >= 2:
        risk_dot = "🔴 [HIGH SPOIL RISK / DILUTION HAZARD]"
    elif len(flags) == 1:
        risk_dot = "🟡 [MODERATE RISK / SIZE SMALL]"
    else:
        risk_dot = "🟢 [LOW RISK / CLEAN RUNWAY]"

    return {"risk_dot": risk_dot, "flags": flags, "fatal": fatal_risk}

# ==============================================================================
# 3. TECHNICAL, ATR & OPTIONS GAMMA ENGINE
# ==============================================================================
def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and pd.notna(rsi.iloc[-1]) else 50.0

def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return float(atr.iloc[-1]) if not atr.empty and pd.notna(atr.iloc[-1]) else float(close.iloc[-1] * 0.03)

def analyze_stock(ticker: str, entry_price: float = None):
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="3mo")
        if hist is None or len(hist) < 25:
            return None

        info = tk.info or {}
        close_s = hist["Close"].dropna()
        high_s = hist["High"].dropna()
        low_s = hist["Low"].dropna()
        vol_s = hist["Volume"].dropna()

        spot = float(close_s.iloc[-1])
        prev_close = float(close_s.iloc[-2])
        prev_low = float(low_s.iloc[-2])
        today_high = float(high_s.iloc[-1])
        today_open = float(hist["Open"].dropna().iloc[-1])

        high_5d = float(high_s.iloc[-5:].max())
        high_20d_prior = float(high_s.iloc[-21:-1].max())  # Prior 20-day resistance ceiling
        low_20d = float(low_s.iloc[-20:].min())

        sma_20 = float(close_s.rolling(20).mean().iloc[-1])
        sma_20_prev5 = float(close_s.rolling(20).mean().iloc[-6])
        sma_50 = float(close_s.rolling(50).mean().iloc[-1]) if len(close_s) >= 50 else sma_20
        ema_5 = float(close_s.ewm(span=5, adjust=False).mean().iloc[-1])
        ema_10 = float(close_s.ewm(span=10, adjust=False).mean().iloc[-1])

        rsi_14 = compute_rsi(close_s, 14)
        atr_14 = compute_atr(high_s, low_s, close_s, 14)

        avg_vol_20 = float(vol_s.iloc[-21:-1].mean())
        today_vol = float(vol_s.iloc[-1])
        rvol = today_vol / max(avg_vol_20, 1.0)

        # Short Interest Metrics
        float_shares = float(info.get("floatShares", 0) or 0)
        short_pct = float(info.get("shortPercentOfFloat", 0) or 0)
        if short_pct > 1.0:
            short_pct = short_pct / 100.0
        dtc = float(info.get("shortRatio", 0) or 0)

        # Options Chain Analysis
        expirations = tk.options
        if not expirations:
            return None

        today = datetime.date.today()
        otm_call_vol = 0.0
        otm_call_oi = 0.0
        total_call_vol = 0.0
        total_put_vol = 0.0
        total_call_oi = 0.0
        call_wall_strike = spot * 1.15
        max_call_oi_strike = 0.0
        nearest_dte = 30

        for idx, exp_str in enumerate(expirations[:2]):
            exp_date = datetime.datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = max((exp_date - today).days, 1)
            if idx == 0:
                nearest_dte = dte

            chain = tk.option_chain(exp_str)
            if chain is None or chain.calls.empty:
                continue

            calls = chain.calls.copy()
            puts = chain.puts.copy()

            calls["vol"] = pd.to_numeric(calls.get("volume", 0), errors="coerce").fillna(0)
            calls["oi"] = pd.to_numeric(calls.get("openInterest", 0), errors="coerce").fillna(0)
            puts["vol"] = pd.to_numeric(puts.get("volume", 0), errors="coerce").fillna(0)

            total_call_vol += float(calls["vol"].sum())
            total_put_vol += float(puts["vol"].sum())
            total_call_oi += float(calls["oi"].sum())

            otm_mask = (calls["strike"] >= spot) & (calls["strike"] <= spot * 1.25)
            otm_calls = calls[otm_mask]
            otm_call_vol += float(otm_calls["vol"].sum())
            otm_call_oi += float(otm_calls["oi"].sum())

            above_spot = calls[calls["strike"] >= spot * 0.98]
            if not above_spot.empty:
                top_row = above_spot.loc[above_spot["oi"].idxmax()]
                if float(top_row["oi"]) > max_call_oi_strike:
                    max_call_oi_strike = float(top_row["oi"])
                    call_wall_strike = float(top_row["strike"])

        # Strict Liquidity Gate: Ignore illiquid option chains
        if total_call_oi < 2500 or (avg_vol_20 * spot) < 10_000_000:
            return None

        cp_vol_ratio = total_call_vol / max(total_put_vol, 1.0)
        otm_vol_to_oi = otm_call_vol / max(otm_call_oi, 1.0)

        # ======================================================================
        # NOISE-FILTERED ENTRY SCORING ENGINE (0 - 100 Points)
        # ======================================================================
        # HARD GATE 1: Must have meaningful short interest (>= 12% of float)
        # HARD GATE 2: Price MUST be above its 20-Day SMA (No catching falling knives like UPST!)
        is_uptrend_structure = (spot > sma_20) and (spot > ema_10)
        is_breaking_20d_high = spot >= (high_20d_prior * 0.99)

        score = 0
        if short_pct >= 0.12 and is_uptrend_structure:
            # 1. Short Fuel (Max 35 pts)
            if short_pct >= 0.25: score += 20
            elif short_pct >= 0.18: score += 15
            else: score += 10

            if dtc >= 5.0: score += 10
            elif dtc >= 3.0: score += 6

            if 0 < float_shares <= 60_000_000: score += 5

            # 2. Options Gamma Ignition (Max 35 pts)
            if cp_vol_ratio >= 2.5 and otm_call_vol >= 2500: score += 20
            elif cp_vol_ratio >= 1.8 and otm_call_vol >= 1000: score += 12

            if otm_vol_to_oi >= 0.35 and otm_call_oi >= 3000: score += 15  # Fresh aggressive call buying
            elif otm_vol_to_oi >= 0.20: score += 8

            # 3. Price Breakout & Volume Velocity (Max 30 pts)
            if is_breaking_20d_high and rvol >= 1.8: score += 20
            elif rvol >= 1.5 and spot > sma_20 * 1.02: score += 12
            elif spot > sma_20 and sma_20 >= sma_20_prev5: score += 8  # Early coiling

            if spot > sma_50: score += 10

        # Classify Entry Tier (Early Coiling vs Confirmed Ignition)
        entry_tier = None
        if score >= 80 and is_breaking_20d_high and rvol >= 1.6:
            entry_tier = "🔥 CONFIRMED IGNITION BREAKOUT"
        elif score >= 68 and cp_vol_ratio >= 1.8 and rvol >= 1.2:
            entry_tier = "⚡ EARLY COILING ACCUMULATION"

        # ======================================================================
        # CONTEXT-AWARE 3-STAGE EXIT RADAR (Only for Active Trades!)
        # ======================================================================
        exit_stage = 0
        exit_badge = ""
        exit_reasons = []
        exit_action = ""

        # MANDATORY SQUEEZE CONTEXT GATE:
        # Did the stock actually undergo a squeeze expansion? (5D high >= 15% above 20D SMA or +25% off 20D low)
        had_squeeze_expansion = (high_5d >= sma_20 * 1.15) or ((high_5d - low_20d) / max(low_20d, 0.01) >= 0.25)

        upper_wick_atr = (today_high - spot) / max(atr_14, 0.01)
        pullback_from_5d_high_atr = (high_5d - spot) / max(atr_14, 0.01)
        ext_above_sma20_pct = ((spot - sma_20) / sma_20) * 100.0
        near_call_wall = spot >= (call_wall_strike * 0.985)
        daily_return_pct = ((spot - prev_close) / prev_close) * 100.0

        # Check if simple initial stop-loss hit on a non-squeezing trade
        if entry_price and spot < (entry_price - 1.5 * atr_14) and not had_squeeze_expansion:
            exit_stage = 3
            exit_badge = "🛑 INITIAL STOP-LOSS BREACHED (NO SQUEEZE FOLLOW-THROUGH)"
            exit_reasons = [
                f"Price (${spot:.2f}) dropped >1.5x ATR (${atr_14:.2f}) below your entry (${entry_price:.2f})",
                f"Squeeze failed to ignite; trend structure invalidated."
            ]
            exit_action = "🚨 <b>EXIT TRADE.</b> Cut loss mechanically before further drift."

        elif had_squeeze_expansion:
            # Stage 3: True Post-Squeeze Collapse / Gamma Unwind
            s3 = []
            if spot < ema_5 and (ema_5 - spot) >= (0.6 * atr_14) and rvol >= 1.3:
                s3.append(f"High-volume breakdown below 5-Day EMA (${ema_5:.2f}) by >0.6x ATR on {rvol:.1f}x RVOL")
            if pullback_from_5d_high_atr >= 2.2 and cp_vol_ratio < 1.0:
                s3.append(f"Dropped {pullback_from_5d_high_atr:.1f}x ATR off 5D peak (${high_5d:.2f}) with Put volume overtaking Calls")

            # Stage 2: Peak Pinning / Climax Churn
            s2 = []
            if near_call_wall and daily_return_pct < 1.5 and ext_above_sma20_pct >= 12.0:
                s2.append(f"Stalling at Major Call Wall (${call_wall_strike:.2f}) after +{ext_above_sma20_pct:.1f}% run")
            if rvol >= 3.0 and abs(daily_return_pct) <= 1.2 and ext_above_sma20_pct >= 15.0:
                s2.append(f"Climax volume churn ({rvol:.1f}x RVOL with flat {daily_return_pct:.1f}% close — smart money distributing)")
            if nearest_dte <= 3 and ext_above_sma20_pct >= 12.0:
                s2.append(f"OpEx Charm Cliff ({nearest_dte} DTE) — Expiring OTM calls will force dealer unwinding")

            # Stage 1: Early Exhaustion Warning
            s1 = []
            if upper_wick_atr >= 1.3 and ext_above_sma20_pct >= 12.0:
                s1.append(f"Intraday upper-wick rejection of {upper_wick_atr:.1f}x ATR off high (${today_high:.2f})")
            if rsi_14 >= 78.0 and ext_above_sma20_pct >= 20.0:
                s1.append(f"Extreme extension (RSI: {rsi_14:.0f} | +{ext_above_sma20_pct:.1f}% above 20d SMA)")

            if s3:
                exit_stage = 3
                exit_badge = "🔴 STAGE 3 EXIT: POST-SQUEEZE GAMMA UNWIND"
                exit_reasons = s3
                exit_action = "🚨 <b>LIQUIDATE 100% IMMEDIATELY.</b> Squeeze has broken structure; dealer delta unwind is active."
            elif s2:
                exit_stage = 2
                exit_badge = "🟠 STAGE 2 EXIT: TIME TO GET OUT (PEAK ZONE)"
                exit_reasons = s2
                exit_action = "🎯 <b>TAKE PROFIT ON 80%–100%.</b> Squeeze is hitting structural Call Wall / climax churn."
            elif s1:
                exit_stage = 1
                exit_badge = "🟡 STAGE 1 EXIT: RISK RISING (EXHAUSTION WARNING)"
                exit_reasons = s1
                exit_action = f"⚠️ <b>TRIM 30%–50% & TRAIL STOP</b> at 5-Day EMA (${ema_5:.2f})."

        return {
            "ticker": ticker,
            "spot": spot,
            "score": score,
            "entry_tier": entry_tier,
            "short_pct": round(short_pct * 100, 1),
            "dtc": round(dtc, 1),
            "rvol": round(rvol, 2),
            "cp_ratio": round(cp_vol_ratio, 2),
            "otm_call_vol": int(otm_call_vol),
            "otm_call_oi": int(otm_call_oi),
            "call_wall": call_wall_strike,
            "nearest_dte": nearest_dte,
            "sma_20": sma_20,
            "ema_5": ema_5,
            "atr_14": atr_14,
            "rsi_14": round(rsi_14, 1),
            "info": info,
            "entry_price": entry_price,
            "exit_stage": exit_stage,
            "exit_badge": exit_badge,
            "exit_reasons": exit_reasons,
            "exit_action": exit_action
        }
    except Exception as e:
        print(f"[WARN] Failed analyzing {ticker}: {e}")
        return None

# ==============================================================================
# 4. TELEGRAM ALERT FORMATTERS
# ==============================================================================
def format_entry_alert(d: dict, risk: dict) -> str:
    setup_dot = "🟢 [HIGH CONVICTION IGNITION]" if d["score"] >= 80 else "🟡 [EARLY COILING / ACCUMULATION]"
    horizon_dot = "🟢 [IMMINENT: < 7 DAYS]" if d["rvol"] >= 1.6 and d["nearest_dte"] <= 12 else "🟡 [DEVELOPING: 1–2 WEEKS]"
    risk_dot = risk["risk_dot"]
    hazards = "\n".join([f"  └ {h}" for h in risk["flags"]]) if risk["flags"] else "  └ Clean: No active S-3/ATM dilution or cash cliffs."
    stop_level = d["spot"] - (1.5 * d["atr_14"])

    return (
        f"🚀 <b>SQUEEZE RADAR: ${d['ticker']}</b> (${d['spot']:.2f})\n"
        f"🏷️ <b>STAGE:</b> {d['entry_tier']}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 <b>SETUP:</b>    {setup_dot} ({d['score']}/100)\n"
        f"⏳ <b>HORIZON:</b>  {horizon_dot}\n"
        f"🛡️ <b>RISK:</b>     {risk_dot}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>SQUEEZE & GAMMA METRICS:</b>\n"
        f"• Short Float: <b>{d['short_pct']}%</b> | Days to Cover: <b>{d['dtc']}d</b>\n"
        f"• Relative Volume: <b>{d['rvol']}x</b> | C/P Vol Ratio: <b>{d['cp_ratio']}x</b>\n"
        f"• OTM Call Ramp: <b>{d['otm_call_vol']:,} vol</b> vs <b>{d['otm_call_oi']:,} OI</b>\n"
        f"• Target Call Wall: <b>${d['call_wall']:.2f}</b> | Initial Stop (1.5x ATR): <b>${stop_level:.2f}</b>\n\n"
        f"🛡️ <b>RISK AUDIT:</b>\n{hazards}"
    )

def format_exit_alert(d: dict) -> str:
    reasons_str = "\n".join([f"  • {r}" for r in d["exit_reasons"]])
    pnl_str = ""
    if d.get("entry_price"):
        pnl_pct = ((d["spot"] - d["entry_price"]) / d["entry_price"]) * 100.0
        pnl_str = f" | PnL: <b>{pnl_pct:+.1f}%</b> (from ${d['entry_price']:.2f})"

    return (
        f"🔔 <b>ACTIVE TRADE EXIT RADAR: ${d['ticker']}</b> (${d['spot']:.2f}{pnl_str})\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>{d['exit_badge']}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🔎 <b>QUANTITATIVE TRIGGERS DETECTED:</b>\n"
        f"{reasons_str}\n\n"
        f"📉 <b>KEY LEVELS:</b>\n"
        f"• 5-Day EMA (Trail Stop): <b>${d['ema_5']:.2f}</b> | 14d ATR: <b>${d['atr_14']:.2f}</b>\n"
        f"• Call Wall Ceiling: <b>${d['call_wall']:.2f}</b> | RSI(14): <b>{d['rsi_14']}</b>\n\n"
        f"💡 <b>ACTION:</b> {d['exit_action']}"
    )

def run_pipeline():
    active_syms = list(ACTIVE_TRADES.keys())
    all_tickers = list(dict.fromkeys(active_syms + SQUEEZE_WATCHLIST))
    entry_alerts = []
    exit_alerts = []

    for sym in all_tickers:
        ep = ACTIVE_TRADES.get(sym)
        data = analyze_stock(sym, entry_price=ep)
        time.sleep(0.35)
        if not data:
            continue

        # 1. Check 3-Stage Exit Radar ONLY for symbols in ACTIVE_TRADES
        if sym in ACTIVE_TRADES and data["exit_stage"] > 0:
            exit_alerts.append(format_exit_alert(data))

        # 2. Check Noise-Filtered Squeeze Entry Setups
        if sym in SQUEEZE_WATCHLIST and data["entry_tier"] is not None:
            risk_info = audit_sec_and_fundamental_risks(sym, data["info"])
            # Filter out fatal dilution traps unless score is extreme (>=85)
            if not risk_info["fatal"] or data["score"] >= 85:
                entry_alerts.append(format_entry_alert(data, risk_info))

    messages = []
    if exit_alerts:
        messages.append("🚨 <b>ACTIVE TRADE EXIT ALERTS</b> 🚨\n\n" + "\n\n───────────────\n\n".join(exit_alerts))
    if entry_alerts:
        messages.append("🔥 <b>HIGH-CONVICTION SQUEEZE SETUPS</b> 🔥\n\n" + "\n\n───────────────\n\n".join(entry_alerts))

    if messages:
        send_telegram("\n\n═══════════════════════\n\n".join(messages))
    else:
        heartbeat = (
            f"✅ <b>Argon Squeeze Radar (Noise-Filtered v2.1)</b>\n"
            f"• <b>Watchlist Scanned:</b> {len(all_tickers)} symbols\n"
            f"• <b>Active Trades Monitored:</b> {', '.join(active_syms) if active_syms else 'None'}\n"
            f"• <b>Status:</b> Zero false positives. Standing by for confirmed breakout + gamma alignment."
        )
        send_telegram(heartbeat)

if __name__ == "__main__":
    run_pipeline()
