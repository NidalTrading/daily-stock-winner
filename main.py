# -*- coding: utf-8 -*-
"""
Fadi Ranking v12.1 – Entscheidungsanalyse (Fadi + Qussai + Analysten + Benchmark + Earnings)
Kombiniert:
  - Fadi-Score (9 Kriterien, gleichgewichtet)
  - Qussai-Methode (Sektor-KGV * Forward EPS)
  - Analysten-Heat (Upside + Rating + Revision)
  - 52W-Filter (Kurs >= 60 % der 52W-Range)
  - Zeitfenster-Ausschluss (1M/3M/6M >= -5 %, 1J > 0 %)
  - Benchmark-Filter (Aktie muss den jeweils relevanten Benchmark in 1M/3M/6M/1J/3J schlagen)
  - Earnings-Filter (Sperr-Zone vor dem nächsten Bericht & 1T Bestätigungs-Puffer danach)
  - Finale Liste: bester Kandidat pro Sektor, der ALLE Filter erfüllt
Inkl. Telegram, WhatsApp & E-Mail Benachrichtigung.

Änderungen v12.1 (gegenüber v12.0):
  - NEU: Earnings-Status über yfinance (get_earnings_dates + calendar Fallback)
  - NEU: Sperr-Filter (REQUIRE_EARNINGS_SAFE=True, vor=45T, nach>=1T, frisch<=14T)
  - NEU: Earnings-Badges in CSV, Konsole, Markdown-Report, Telegram, WhatsApp & E-Mail

Änderungen v12.0 (gegenüber v11.3):
  - FIX: Moat-Normierung – kumulative prozentuale Erfassung
  - FIX: Dow-Jones-Liste – WMT rein, DOW raus (30 Mitglieder)
  - FIX: Qussai-Logik konsistent (Score 0, target_upside=None bei fehlendem EPS-Wachstum)
  - FIX: Markdown-Report None-sicher (_fmt_num())
"""
import os, sys, time, logging, threading, smtplib, re
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from html import escape as html_escape

import pandas as pd
import numpy as np
import requests
import yfinance as yf

from dotenv import load_dotenv
load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
REPORTS_BASE_DIR = os.path.join(SCRIPT_DIR, "reports")
REPORTS_DIR = os.path.join(REPORTS_BASE_DIR, datetime.now().strftime("%Y-%m-%d"))
for p in (RESULTS_DIR, REPORTS_BASE_DIR, REPORTS_DIR):
    if os.path.isfile(p) or os.path.islink(p):
        os.remove(p)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_BASE_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

TODAY = datetime.now().strftime("%Y-%m-%d")
CSV_PATH = os.path.join(RESULTS_DIR, f"Fadi_Ranking_v121_{TODAY}.csv")
LOG_PATH = os.path.join(RESULTS_DIR, f"Fadi_Ranking_v121_{TODAY}.log")
REPORT_SUFFIX = "_fadi_ranking_v121.md"

# Messenger Konfiguration
ENABLE_TELEGRAM = True
ENABLE_WHATSAPP = True
ENABLE_EMAIL = True
EMAIL_RECIPIENT = "nidal.ali@gmail.com"
MAX_MSG_LEN = 3500

MAX_WORKERS = 3
REQUEST_DELAY = 0.4
BATCH_SIZE = 20
YF_RETRIES = 3
YF_RETRY_BACKOFF = 1.5
MIN_MARKET_CAP = 2_000_000_000
EXCLUDE_TICKERS = {"GOOG"}

# Schwellen für die 8 Basis-Kriterien
GROWTH_MIN = 0.0
GROWTH_MAX = 0.20
ROIC_MIN = 5.0
ROIC_MAX = 20.0
ROE_MIN = 5.0
ROE_MAX = 20.0
MOAT_MAX = 70
PEG_BEST = 1.2
PEG_WORST = 3.0
UPSIDE_WORST = -30.0
UPSIDE_BEST = 30.0

# Qussai-Methode Parameter
SECTOR_PE = {
    "Technology": 28.0,
    "Communication Services": 22.0,
    "Healthcare": 20.0,
    "Consumer Cyclical": 20.0,
    "Consumer Defensive": 19.0,
    "Industrials": 20.0,
    "Energy": 13.0,
    "Financial Services": 14.0,
    "Utilities": 16.0,
    "Real Estate": 18.0,
    "Basic Materials": 15.0,
}
QUSSAI_MAX_PE = 25.0
QUSSAI_MIN_PE = 10.0
QUSSAI_DISCOUNT = 0.85

# 9 Kriterien
CRITERIA = [
    "Gewinn", "Gewinntrend", "Wachstum", "Bilanz",
    "FCF", "Kapitaleffizienz", "Moat", "Bewertung", "Zielkurs_Qussai"
]

# Filter-Parameter
TOP_N_FADI = 100
MIN_QUSSAI_UPSIDE = 0.0
MAX_QUSSAI_UPSIDE = 500.0
MIN_52W_POSITION = 0.60
MIN_HEAT = 20.0
MIN_1Y_RETURN = 0.0
MIN_1M_RETURN = -5.0
MIN_3M_RETURN = -5.0
MIN_6M_RETURN = -5.0

# Benchmark-Filter: Wenn True, müssen ALLE fünf Zeitfenster (inkl. 3J)
# vergleichbar sein. Wenn False (Default), wird 3J nur geprüft, wenn beide
# Werte vorhanden sind.
REQUIRE_ALL_BENCHMARK_WINDOWS = False

# Earnings-Filter & Hinweise (v12.1)
REQUIRE_EARNINGS_SAFE = True      # True = Aktien in Sperr-Zone werden hart ausgeschlossen
EARNINGS_DAYS_BEFORE = 45         # Ausgewogener Puffer: X Tage VOR dem nächsten Bericht (60 für streng)
EARNINGS_MIN_DAYS_AFTER = 1       # Bestätigungs-Puffer: mindestens X Tag(e) NACH dem Bericht
EARNINGS_FRESH_DAYS = 14          # Sweet Spot: bis X Tage nach dem Bericht als "FRISCH" markieren

# Benchmarks & Zeitfenster
BENCHMARKS = {"SP500": "SPY", "NASDAQ100": "QQQ", "DOW": "DIA", "FALLBACK": "VTI"}
BENCHMARK_RETURNS = {}

# Globale Index-Sets (einmalig berechnet)
SP500_SET = set()
NDX_SET = set()
DOW_SET = set()

# Gewichte für Combined Score
WEIGHT_UPSIDE = 0.40
WEIGHT_RATING = 0.30
WEIGHT_REVISION = 0.30
WEIGHT_FADI_COMBINED = 0.50
WEIGHT_HEAT_COMBINED = 0.30
WEIGHT_MOMENTUM_COMBINED = 0.20

COLUMNS = (
    ["Ticker", "Name", "Sector", "Benchmark", "Price", "MarketCap_B"]
    + [f"Score_{c}" for c in CRITERIA]
    + ["Fadi_Gesamt_Score", "Ziele_100_Prozent", "Ziele_Mindestens_80",
       "Staerkstes_Kriterium", "Schwaechstes_Kriterium"]
    + ["EPS_2028_Est", "Sektor_PE", "Fair_PE_Used", "Target_Price_Qussai", "Upside_Qussai_%",
       "PEG", "Upside_DCF_%", "ROIC_%", "ROE_%", "NetMargin_%",
       "Fwd_EPS_Growth_%", "RevenueGrowth_%", "Hist_EPS_CAGR_%",
       "DebtToEquity_%", "CurrentRatio", "Fair_Value_DCF",
       "Heat_Score", "Upside_Heat_%", "Rating_Score", "Revision", "Mean_Target",
       "52W_High", "52W_Low", "52W_Pos_%", "Dist_52W_High_%",
       "Momentum_1M_%", "Momentum_3M_%", "Momentum_6M_%", "Momentum_1J_%", "Momentum_3J_%",
       "Benchmark_1M_%", "Benchmark_3M_%", "Benchmark_6M_%", "Benchmark_1J_%", "Benchmark_3J_%",
       "Rel_1M_%", "Rel_3M_%", "Rel_6M_%", "Rel_1J_%", "Rel_3J_%",
       "Combined_Score", "Analyst_Bestaetigt",
       "Last_Earnings", "Next_Earnings", "Days_Since_Earnings", "Days_To_Earnings",
       "Earnings_Status", "Earnings_Hint", "Earnings_OK"]
)

csv_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"),
              logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("fadi_ranking_v121")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
WIKI_HEADERS = {"User-Agent": "FadiRanking/12.1 (nidal.ali@gmail.com) Python-requests/2.31"}

# Zähler für Ausschlussgründe
EXCLUSION_COUNTS = {}
_excl_lock = threading.Lock()


def _excl(reason):
    with _excl_lock:
        EXCLUSION_COUNTS[reason] = EXCLUSION_COUNTS.get(reason, 0) + 1


# ============================================================
# HILFSFUNKTIONEN
# ============================================================

def safe_float(value, default=None):
    """Konvertiert zu float; gibt default bei None/NaN/Inf/Fehler zurück."""
    try:
        if value is None or pd.isna(value):
            return default
        r = float(value)
        if r != r or r in (float("inf"), float("-inf")):
            return default
        return r
    except (TypeError, ValueError):
        return default


def clamp(val, lo=0.0, hi=100.0):
    return max(lo, min(hi, val))


_TAG_RE = re.compile(r"<(/?)(b|code|i|u|s)>")


def _strip_unclosed_tags(text):
    """Schließt offene HTML-Tags in korrekter LIFO-Reihenfolge."""
    stack = []
    for m in _TAG_RE.finditer(text):
        closing, tag = m.group(1), m.group(2)
        if closing:
            if stack and stack[-1] == tag:
                stack.pop()
        else:
            stack.append(tag)
    for tag in reversed(stack):
        text += f"</{tag}>"
    if re.search(r"&[a-zA-Z]{0,3}$", text):
        if text.endswith("&"):
            text += "amp;"
        elif text.endswith("&a"):
            text += "mp;"
        elif text.endswith("&am"):
            text += "p;"
    return text


def truncate_msg(msg, max_len=MAX_MSG_LEN):
    if len(msg) <= max_len:
        return msg
    cut = msg[: max_len - 25] + "\n\n… (gekürzt)"
    return _strip_unclosed_tags(cut)


def normalize_sector(sector):
    if not sector:
        return "Unknown"
    s = str(sector).strip().lower()
    mapping = {
        "financial": "Financial Services", "financial services": "Financial Services",
        "financials": "Financial Services", "technology": "Technology",
        "tech": "Technology", "information technology": "Technology",
        "communication services": "Communication Services", "healthcare": "Healthcare",
        "health care": "Healthcare", "consumer cyclical": "Consumer Cyclical",
        "consumer defensive": "Consumer Defensive", "industrials": "Industrials",
        "energy": "Energy", "utilities": "Utilities", "real estate": "Real Estate",
        "basic materials": "Basic Materials",
    }
    return mapping.get(s, str(sector).strip())


def row_value(frame, labels):
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    for label in labels:
        if label in frame.index:
            s = pd.to_numeric(frame.loc[label], errors="coerce").dropna()
            if not s.empty:
                return s.sort_index(ascending=True)
    return pd.Series(dtype=float)


def growth_trend_ok(values, min_pos_ratio=0.5):
    values = [float(v) for v in values if pd.notna(v)]
    if len(values) < 2 or values[-1] <= values[0]:
        return False
    diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    return sum(1 for d in diffs if d > 0) >= len(diffs) * min_pos_ratio


def yf_get(ticker_obj, attr, default=None):
    for attempt in range(YF_RETRIES):
        try:
            val = getattr(ticker_obj, attr, None)
            if val is not None and (not hasattr(val, "empty") or not val.empty):
                return val
            return default if val is None else val
        except (KeyError, ValueError, TypeError, IndexError):
            if attempt == YF_RETRIES - 1:
                return default
            time.sleep(YF_RETRY_BACKOFF ** attempt)
    return default


def yf_get_info(ticker_obj):
    for attempt in range(YF_RETRIES):
        try:
            info = ticker_obj.info
            if info and isinstance(info, dict) and len(info) > 5:
                return info
            time.sleep(YF_RETRY_BACKOFF ** attempt)
        except (KeyError, ValueError, TypeError, IndexError):
            time.sleep(YF_RETRY_BACKOFF ** attempt)
    return {}


def safe_tz_naive_index(index):
    idx = pd.to_datetime(index, errors="coerce")
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    return idx


def _fmt_num(v, fmt=".1f", plus=False):
    """Sichere Formatierung für optionale Zahlen (None-sicher)."""
    if v is None:
        return "N/A"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "N/A"
    if f != f:  # NaN
        return "N/A"
    if plus and f > 0:
        return f"+{f:{fmt}}"
    return f"{f:{fmt}}"


# ============================================================
# TICKER-QUELLEN
# ============================================================

@lru_cache(maxsize=1)
def fetch_sp500_tickers():
    tickers = []
    try:
        url = ("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
               "main/data/constituents.csv")
        df = pd.read_csv(url)
        tickers = df["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
    except Exception as e:
        log.warning(f"S&P 500 CSV fehlgeschlagen: {e}")
    if not tickers:
        try:
            tables = pd.read_html(
                "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                storage_options=WIKI_HEADERS)
            tickers = tables[0]["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
        except Exception as e:
            log.warning(f"S&P 500 Wikipedia fehlgeschlagen: {e}")
    return tickers


@lru_cache(maxsize=1)
def fetch_nasdaq100_tickers():
    tickers = []
    try:
        tables = pd.read_html("https://www.slickcharts.com/nasdaq100",
                              storage_options={"User-Agent": USER_AGENT})
        for df in tables:
            if "Symbol" in df.columns:
                tickers = df["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
                if len(tickers) > 50:
                    break
    except Exception as e:
        log.warning(f"Nasdaq 100 fehlgeschlagen: {e}")
    return tickers


def fetch_dow_tickers():
    """
    Dow Jones Industrial Average – Stand 2025/2026 (30 Mitglieder).
    """
    return [
        "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
        "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK",
        "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT"
    ]


def fetch_combined_tickers():
    return sorted(set(fetch_sp500_tickers() + fetch_nasdaq100_tickers() + fetch_dow_tickers()) - EXCLUDE_TICKERS)


# ============================================================
# MARKT-DATEN & EARNINGS
# ============================================================

def get_fear_and_greed_index():
    headers = {"User-Agent": USER_AGENT,
               "Referer": "https://edition.cnn.com/markets/fear-and-greed",
               "Accept": "application/json"}
    try:
        res = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            headers=headers, timeout=10)
        if res.status_code == 200:
            payload = res.json()
            data = payload.get("fear_and_greed") or payload.get("fearandgreed") or {}
            score = safe_float(data.get("score"))
            rating = data.get("rating")
            if score and score > 0 and rating:
                return round(score, 1), str(rating).replace("_", " ").title()
    except Exception:
        pass
    return None, "N/A"


def check_52w_position(info, current_price):
    high = safe_float(info.get("fiftyTwoWeekHigh"))
    low = safe_float(info.get("fiftyTwoWeekLow"))
    if high is None or low is None or high <= low or current_price is None:
        return False, high, low, None, None
    position = (current_price - low) / (high - low)
    dist_to_high = ((high / current_price) - 1.0) * 100.0
    ok = position >= MIN_52W_POSITION
    return ok, round(high, 2), round(low, 2), round(position * 100.0, 1), round(dist_to_high, 2)


def calc_returns(ticker_obj, current_price, period="3y"):
    out = {"1M": None, "3M": None, "6M": None, "1J": None, "3J": None}
    try:
        hist = ticker_obj.history(period=period, auto_adjust=True)
        if hist is None or hist.empty or len(hist) < 2:
            return out
        closes = hist["Close"].dropna()
        last = safe_float(closes.iloc[-1]) or current_price
        if last is None or last <= 0:
            return out
        first = safe_float(closes.iloc[0])
        if first and first > 0:
            out["3J" if period == "3y" else "1J"] = round(((last / first) - 1.0) * 100.0, 1)
        for key, days in (("6M", 126), ("3M", 63), ("1M", 21), ("1J", 252)):
            if len(closes) > days:
                ref = safe_float(closes.iloc[-days - 1])
                if ref and ref > 0:
                    out[key] = round(((last / ref) - 1.0) * 100.0, 1)
    except Exception:
        pass
    return out


def calc_benchmark_returns(ticker_symbol):
    try:
        bm = yf.Ticker(ticker_symbol)
        hist = bm.history(period="3y", auto_adjust=True)
        if hist is None or hist.empty or len(hist) < 2:
            return {}
        closes = hist["Close"].dropna()
        last = safe_float(closes.iloc[-1])
        if last is None or last <= 0:
            return {}
        out = {"1M": None, "3M": None, "6M": None, "1J": None, "3J": None}
        first = safe_float(closes.iloc[0])
        if first and first > 0:
            out["3J"] = round(((last / first) - 1.0) * 100.0, 1)
        for key, days in (("6M", 126), ("3M", 63), ("1M", 21), ("1J", 252)):
            if len(closes) > days:
                ref = safe_float(closes.iloc[-days - 1])
                if ref and ref > 0:
                    out[key] = round(((last / ref) - 1.0) * 100.0, 1)
        return out
    except Exception:
        return {}


def assign_benchmark(ticker):
    """Priorität: DOW > NDX > SP500 > FALLBACK."""
    if ticker in DOW_SET:
        return BENCHMARKS["DOW"]
    if ticker in NDX_SET:
        return BENCHMARKS["NASDAQ100"]
    if ticker in SP500_SET:
        return BENCHMARKS["SP500"]
    return BENCHMARKS["FALLBACK"]


def get_earnings_status(ticker_obj):
    """
    Prüft letzten und nächsten Quartalsbericht über yfinance.
    Gibt Tage, Status-Code, Hinweis-Badge und Freigabe (Earnings_OK) zurück.
    """
    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    last_date = None
    next_date = None

    try:
        ed = ticker_obj.get_earnings_dates(limit=8)
        if ed is not None and not ed.empty:
            dates = sorted([
                d.to_pydatetime().astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
                for d in ed.index
            ])
            past = [d for d in dates if d <= now]
            future = [d for d in dates if d > now]
            if past:
                last_date = past[-1]
            if future:
                next_date = future[0]
    except Exception:
        pass

    if next_date is None:
        try:
            cal = ticker_obj.calendar
            if isinstance(cal, dict) and cal.get("Earnings Date"):
                cd = cal["Earnings Date"][0]
                next_date = datetime(cd.year, cd.month, cd.day, tzinfo=timezone.utc)
        except Exception:
            pass

    days_since_last = (now - last_date).days if last_date else None
    days_to_next = (next_date - now).days if next_date else None

    if days_to_next is not None and days_to_next <= EARNINGS_DAYS_BEFORE:
        status = "WAIT_BEFORE"
        hint = f"⚠️ Warten: Bericht in {days_to_next}T"
        trade_ok = False
    elif days_since_last is not None and days_since_last < EARNINGS_MIN_DAYS_AFTER:
        status = "WAIT_CONFIRM"
        hint = "⏳ Warten: Heute Zahlen (1T Bestätigung abwarten)"
        trade_ok = False
    elif days_since_last is not None and days_since_last <= EARNINGS_FRESH_DAYS:
        status = "FRESH_OK"
        next_txt = f" | Nächster in {days_to_next}T" if days_to_next is not None else ""
        hint = f"✅ Frisch ({days_since_last}T alt){next_txt}"
        trade_ok = True
    else:
        last_txt = f"{days_since_last}T alt" if days_since_last is not None else "n/a"
        next_txt = f"in {days_to_next}T" if days_to_next is not None else "n/a"
        status = "OK"
        hint = f"ℹ️ Letzter: {last_txt} | Nächster: {next_txt}"
        trade_ok = True

    return {
        "Last_Earnings": last_date.strftime("%Y-%m-%d") if last_date else None,
        "Next_Earnings": next_date.strftime("%Y-%m-%d") if next_date else None,
        "Days_Since_Earnings": days_since_last,
        "Days_To_Earnings": days_to_next,
        "Earnings_Status": status,
        "Earnings_Hint": hint,
        "Earnings_OK": trade_ok,
    }


# ============================================================
# 9 SCORE-FUNKTIONEN (Fadi + Qussai)
# ============================================================

def score_gewinn(net_income_latest):
    if net_income_latest is None:
        return 0.0
    return 100.0 if net_income_latest > 0 else 0.0


def score_gewinntrend(ni_values):
    vals = [float(v) for v in ni_values if pd.notna(v)]
    if len(vals) < 3:
        return 0.0
    positive_years = sum(1 for v in vals if v > 0)
    base = (positive_years / len(vals)) * 50
    if growth_trend_ok(vals, 0.5):
        base += 50
    elif positive_years == len(vals):
        base += 25
    return clamp(base)


def score_wachstum(fwd_eps_growth_pct, revenue_growth_pct):
    scores = []
    for v in (fwd_eps_growth_pct, revenue_growth_pct):
        if v is not None:
            scores.append(clamp((v - GROWTH_MIN * 100) / ((GROWTH_MAX - GROWTH_MIN) * 100) * 100))
    return sum(scores) / len(scores) if scores else 0.0


def score_bilanz(dte_pct, current_ratio, equity_rising):
    score = 0.0
    if dte_pct is not None:
        if dte_pct <= 50:
            score += 33
        elif dte_pct < 200:
            score += clamp(33 * (200 - dte_pct) / 150)
    if current_ratio is not None:
        if current_ratio >= 1.5:
            score += 33
        elif current_ratio > 0.8:
            score += clamp(33 * (current_ratio - 0.8) / 0.7)
    if equity_rising:
        score += 34
    return clamp(score)


def score_fcf(fcf_values):
    vals = [float(v) for v in fcf_values if pd.notna(v)]
    if len(vals) < 3:
        return 0.0
    positive_years = sum(1 for v in vals if v > 0)
    base = (positive_years / len(vals)) * 50
    if growth_trend_ok(vals, 0.5):
        base += 50
    elif positive_years == len(vals):
        base += 25
    return clamp(base)


def score_roic(roic_pct, roe_pct):
    scores = []
    for v, lo, hi in ((roic_pct, ROIC_MIN, ROIC_MAX), (roe_pct, ROE_MIN, ROE_MAX)):
        if v is not None:
            scores.append(clamp((v - lo) / (hi - lo) * 100))
    return sum(scores) / len(scores) if scores else 0.0


def score_moat(moat_score):
    if moat_score is None:
        return 0.0
    return clamp((moat_score / MOAT_MAX) * 100)


def score_bewertung(peg, upside_pct):
    peg_score = 0.0
    if peg is not None and peg > 0:
        if peg <= PEG_BEST:
            peg_score = 100.0
        elif peg < PEG_WORST:
            peg_score = clamp(100 * (PEG_WORST - peg) / (PEG_WORST - PEG_BEST))
    upside_score = 0.0
    if upside_pct is not None:
        if upside_pct >= UPSIDE_BEST:
            upside_score = 100.0
        elif upside_pct > UPSIDE_WORST:
            upside_score = clamp(100 * (upside_pct - UPSIDE_WORST) / (UPSIDE_BEST - UPSIDE_WORST))
    return (peg_score + upside_score) / 2


def score_qussai_kursziel(current_price, forward_eps, sector, eps_growth_pct):
    """
    Qussai-Methode: Sektor-KGV * Forward EPS * (1 + Wachstum)^2.
    """
    if forward_eps is None or forward_eps <= 0 or current_price is None or current_price <= 0:
        return 0.0, None, None, None, None
    if eps_growth_pct is None:
        return 0.0, None, SECTOR_PE.get(sector, 18.0), None, None
    sector_pe = SECTOR_PE.get(sector, 18.0)
    fair_pe = sector_pe * QUSSAI_DISCOUNT
    fair_pe = max(QUSSAI_MIN_PE, min(fair_pe, QUSSAI_MAX_PE))
    safe_growth = min(eps_growth_pct, 50.0)
    growth_factor = (1 + (safe_growth / 100.0)) ** 2
    eps_2028_est = forward_eps * growth_factor
    target_price = eps_2028_est * fair_pe
    upside_pct = ((target_price / current_price) - 1.0) * 100.0
    if upside_pct >= 50.0:
        score = 100.0
    elif upside_pct >= 30.0:
        score = 80.0
    elif upside_pct >= 0.0:
        score = 50.0
    else:
        score = 0.0
    return score, eps_2028_est, sector_pe, fair_pe, target_price


# ============================================================
# ANALYSTEN-HEAT-SCORE
# ============================================================

def _calc_revision_from_upgrades(ud):
    """Revision aus upgrades_downgrades – gewichtet, gedeckelt auf [-3, +3]."""
    if ud is None or ud.empty:
        return 0
    try:
        ud = ud.copy()
        ud.index = safe_tz_naive_index(ud.index)
        ud = ud[ud.index.notna()]
        recent = ud[ud.index >= pd.Timestamp.now() - pd.DateOffset(days=90)]
        if recent.empty:
            return 0
        if "Action" in recent.columns:
            actions = recent["Action"].astype(str).str.lower()
            ups = int(actions.isin(["up", "upgrade"]).sum())
            downs = int(actions.isin(["down", "downgrade"]).sum())
            return int(np.clip(ups - downs, -3, 3))
        if "ToGrade" in recent.columns and "FromGrade" in recent.columns:
            rank = {"strong buy": 2, "buy": 1, "outperform": 1, "overweight": 1,
                    "hold": 0, "neutral": 0, "market perform": 0,
                    "underperform": -1, "underweight": -1, "sell": -2, "strong sell": -2}
            def r(x):
                return rank.get(str(x).strip().lower(), 0)
            diff = recent["ToGrade"].map(r) - recent["FromGrade"].map(r)
            return int(np.clip(diff.sum(), -3, 3))
        return 0
    except Exception:
        return 0


def calc_heat(ticker_obj, info, current_price, market_cap):
    targets = yf_get(ticker_obj, "analyst_price_targets", {})
    if not targets or targets.get("mean") is None or targets.get("current") is None:
        return None
    mean_target = safe_float(targets.get("mean"))
    current_target = safe_float(targets.get("current")) or current_price
    if mean_target is None or current_target is None or current_target <= 0:
        return None
    upside = (mean_target - current_target) / current_target * 100.0

    recs = yf_get(ticker_obj, "recommendations")
    rating_score = 0.0
    if recs is not None and not recs.empty:
        latest = recs.iloc[0]
        total = (latest.get("strongBuy", 0) + latest.get("buy", 0) +
                 latest.get("hold", 0) + latest.get("sell", 0) +
                 latest.get("strongSell", 0))
        if total > 0:
            rating_score = (
                2 * latest.get("strongBuy", 0) + latest.get("buy", 0) -
                latest.get("sell", 0) - 2 * latest.get("strongSell", 0)
            ) / total

    ud = yf_get(ticker_obj, "upgrades_downgrades")
    revision = _calc_revision_from_upgrades(ud)

    heat = upside * WEIGHT_UPSIDE + rating_score * 100.0 * WEIGHT_RATING + revision * 10.0 * WEIGHT_REVISION
    return {
        "Heat_Score": round(heat, 2),
        "Upside_Heat_%": round(upside, 2),
        "Rating_Score": round(rating_score, 3),
        "Revision": revision,
        "Mean_Target": round(mean_target, 2),
    }


# ============================================================
# DATEN-SAMMLUNG (Fadi-Metriken)
# ============================================================

def collect_metrics(ticker_obj, info, sector):
    m = {}
    income = yf_get(ticker_obj, "income_stmt")
    cashflow = yf_get(ticker_obj, "cashflow")
    balance = yf_get(ticker_obj, "balance_sheet")

    ni = row_value(income, ["Net Income", "Net Income Common Stockholders", "NetIncome"])
    m["ni_latest"] = safe_float(ni.iloc[-1]) if not ni.empty else None
    m["ni_values"] = ni.tail(4).values.tolist() if not ni.empty else []

    rg = safe_float(info.get("revenueGrowth"))
    m["revenue_growth_pct"] = rg * 100.0 if rg is not None else None

    fwd_eps = safe_float(info.get("forwardEps"))
    trailing_eps = safe_float(info.get("trailingEps"))
    if fwd_eps and trailing_eps and trailing_eps > 0 and fwd_eps > 0:
        m["fwd_eps_growth_pct"] = ((fwd_eps / trailing_eps) - 1.0) * 100.0
    else:
        eg = safe_float(info.get("earningsGrowth"))
        m["fwd_eps_growth_pct"] = eg * 100.0 if eg is not None else None

    eps_series = row_value(income, ["Diluted EPS", "Basic EPS", "EPS"])
    m["eps_cagr_pct"] = None
    for n_years, tail in ((4, 5), (3, 3)):
        if len(eps_series) >= n_years:
            vals = eps_series.tail(tail).values
            if vals[0] > 0 and vals[-1] > 0:
                n = len(vals) - 1
                m["eps_cagr_pct"] = (((vals[-1] / vals[0]) ** (1 / n)) - 1) * 100.0
                break

    equity = row_value(balance, ["Stockholders Equity", "Total Stockholder Equity",
                                 "Common Stock Equity", "Total Equity"])
    eq_vals = equity.tail(4).values if not equity.empty else []
    m["equity_rising"] = growth_trend_ok(eq_vals, 0.5) if len(eq_vals) >= 2 else False
    td = row_value(balance, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
    total_debt = safe_float(td.iloc[-1], 0.0) if not td.empty else 0.0
    eq_last = safe_float(equity.iloc[-1], 0.0) if not equity.empty else 0.0
    m["dte_pct"] = (total_debt / eq_last * 100.0) if eq_last > 0 else None
    ca = row_value(balance, ["Current Assets", "Total Current Assets"])
    cl = row_value(balance, ["Current Liabilities", "Total Current Liabilities"])
    if not ca.empty and not cl.empty:
        cr_val = safe_float(ca.iloc[-1])
        cl_val = safe_float(cl.iloc[-1])
        m["current_ratio"] = round(cr_val / cl_val, 2) if cr_val and cl_val and cl_val > 0 else None
    else:
        m["current_ratio"] = None

    if sector == "Real Estate":
        fcf = row_value(cashflow, ["Funds From Operations", "FFO",
                                   "Cash Flow From Continuing Operating Activities"])
    else:
        fcf = row_value(cashflow, ["Free Cash Flow", "Free Cashflow"])
        if fcf.empty:
            ocf = row_value(cashflow, ["Operating Cash Flow",
                                       "Cash Flow From Continuing Operating Activities"])
            capex = row_value(cashflow, ["Capital Expenditure"])
            if not ocf.empty and not capex.empty:
                common = ocf.index.intersection(capex.index)
                fcf = ocf.loc[common] - capex.loc[common].abs()
    m["fcf_values"] = fcf.tail(4).values.tolist() if not fcf.empty else []

    if sector == "Financial Services":
        m["roic_pct"] = None
    else:
        ebit = row_value(income, ["EBIT", "Operating Income", "Operating Income Loss"])
        if not ebit.empty and safe_float(ebit.iloc[-1]) and safe_float(ebit.iloc[-1]) > 0:
            tax = row_value(income, ["Tax Provision", "Income Tax Expense"])
            pretax = row_value(income, ["Pretax Income", "Income Before Tax"])
            tax_rate = 0.21
            if not tax.empty and not pretax.empty:
                t = safe_float(tax.iloc[-1]); p = safe_float(pretax.iloc[-1])
                if t is not None and p and p > 0:
                    tax_rate = min(max(t / p, 0.0), 0.5)
            nopat = safe_float(ebit.iloc[-1]) * (1 - tax_rate)
            cash_s = row_value(balance, ["Cash And Cash Equivalents",
                                         "Cash Cash Equivalents And Short Term Investments"])
            cash = safe_float(cash_s.iloc[-1], 0.0) if not cash_s.empty else 0.0
            invested = eq_last + total_debt - cash
            m["roic_pct"] = round(nopat / invested * 100.0, 1) if invested > 0 else None
        else:
            m["roic_pct"] = None

    roe_raw = safe_float(info.get("returnOnEquity"))
    m["roe_pct"] = round(roe_raw * 100.0, 1) if roe_raw is not None else None

    revenue_growth = safe_float(info.get("revenueGrowth"))
    net_margin = safe_float(info.get("profitMargins"))
    roe = safe_float(info.get("returnOnEquity"))
    roic_val = m["roic_pct"]
    fcf_margin = None
    rev = row_value(income, ["Total Revenue", "Operating Revenue"])
    if not fcf.empty and not rev.empty:
        common = fcf.index.intersection(rev.index)
        if len(common) > 0:
            ratios = (fcf.loc[common] / rev.loc[common]).replace(
                [float("inf"), float("-inf")], pd.NA).dropna()
            if not ratios.empty:
                fcf_margin = float(ratios.tail(3).mean())

    moat_points = 0
    moat_possible = 0

    if net_margin is not None:
        moat_possible += 20
        moat_points += 20 if net_margin >= 0.20 else (12 if net_margin >= 0.12 else 0)
    if roe is not None:
        moat_possible += 15
        moat_points += 15 if roe >= 0.20 else (8 if roe >= 0.12 else 0)
    if roic_val is not None:
        moat_possible += 15
        moat_points += 15 if roic_val >= 20 else (8 if roic_val >= 12 else 0)
    if revenue_growth is not None:
        moat_possible += 15
        moat_points += 15 if revenue_growth >= 0.15 else (8 if revenue_growth >= 0.08 else 0)
    gross = safe_float(info.get("grossMargins"))
    if gross is not None:
        moat_possible += 12
        moat_points += 12 if gross >= 0.45 else (6 if gross >= 0.30 else 0)
    op = safe_float(info.get("operatingMargins"))
    if op is not None:
        moat_possible += 10
        moat_points += 10 if op >= 0.20 else (5 if op >= 0.10 else 0)
    if fcf_margin is not None:
        moat_possible += 8
        moat_points += 8 if fcf_margin >= 0.15 else (4 if fcf_margin >= 0.08 else 0)
    if m["current_ratio"] is not None:
        moat_possible += 5
        if m["current_ratio"] >= 1.5:
            moat_points += 5

    if moat_possible > 0:
        m["moat_score"] = round(min(100, moat_points / moat_possible * 100))
    else:
        m["moat_score"] = None
    m["moat_points"] = moat_points
    m["moat_possible"] = moat_possible

    growth_candidates = []
    if m["fwd_eps_growth_pct"] is not None and m["fwd_eps_growth_pct"] > 0:
        growth_candidates.append(min(m["fwd_eps_growth_pct"] / 100.0, 0.50))
    if m["revenue_growth_pct"] is not None and m["revenue_growth_pct"] > 0:
        growth_candidates.append(m["revenue_growth_pct"] / 100.0)
    if m["eps_cagr_pct"] is not None and m["eps_cagr_pct"] > 0:
        growth_candidates.append(min(m["eps_cagr_pct"] / 100.0, 0.50))
    base_growth = sum(growth_candidates) / len(growth_candidates) if growth_candidates else 0.08
    growth = min(max(base_growth, 0.0), 0.15)
    forward_pe = safe_float(info.get("forwardPE"), 0.0)
    m["peg"] = round(forward_pe / (growth * 100.0), 2) if (forward_pe > 0 and growth > 0) else None

    fcf_vals = [float(v) for v in m["fcf_values"] if pd.notna(v) and float(v) > 0]
    m["upside_pct"] = None
    m["fair_value"] = None
    if fcf_vals:
        fcf_base = fcf_vals[-1]
        if len(fcf_vals) >= 3:
            fcf_cagr = (fcf_vals[-1] / fcf_vals[0]) ** (1 / (len(fcf_vals) - 1)) - 1
        else:
            fcf_cagr = 0.08
        dcf_growth = min(max(fcf_cagr, 0.0), 0.15)
        pv = sum(fcf_base * ((1 + dcf_growth) ** y) / ((1 + 0.10) ** y) for y in range(1, 21))
        fcf_term = fcf_base * ((1 + dcf_growth) ** 20) * (1 + 0.025)
        tv = fcf_term / (0.10 - 0.025)
        pv_tv = tv / ((1 + 0.10) ** 20)
        ev = pv + pv_tv
        cash_s = row_value(balance, ["Cash And Cash Equivalents",
                                     "Cash Cash Equivalents And Short Term Investments"])
        cash = safe_float(cash_s.iloc[-1], 0.0) if not cash_s.empty else 0.0
        equity_value = ev - total_debt + cash
        shares = safe_float(info.get("sharesOutstanding"))
        if shares and shares > 0:
            fair = equity_value / shares
            if fair > 0:
                current_price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
                m["fair_value"] = round(fair, 2)
                m["upside_pct"] = round(((fair / current_price) - 1) * 100.0, 1) if current_price else 0.0

    m["forward_eps"] = fwd_eps
    m["forward_pe"] = forward_pe

    return m


# ============================================================
# KOMBINIERTE ANALYSE
# ============================================================

def analyze_ticker(ticker):
    try:
        ticker_obj = yf.Ticker(ticker)
        info = yf_get_info(ticker_obj)
        if not info:
            _excl("keine_info")
            return None
        current_price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        market_cap = safe_float(info.get("marketCap"))
        if not current_price or not market_cap or market_cap < MIN_MARKET_CAP:
            _excl("market_cap_zu_klein")
            return None

        sector = normalize_sector(info.get("sector", ""))
        ok_52w, w52_high, w52_low, pos_52w, dist_high = check_52w_position(info, current_price)

        returns = calc_returns(ticker_obj, current_price, period="3y")
        r1m = returns["1M"]; r3m = returns["3M"]; r6m = returns["6M"]
        r1j = returns["1J"]; r3j = returns["3J"]

        if r1m is None or r1m < MIN_1M_RETURN:
            _excl("momentum_1M")
            return None
        if r3m is None or r3m < MIN_3M_RETURN:
            _excl("momentum_3M")
            return None
        if r6m is None or r6m < MIN_6M_RETURN:
            _excl("momentum_6M")
            return None
        if r1j is None or r1j <= MIN_1Y_RETURN:
            _excl("momentum_1J")
            return None

        bm_symbol = assign_benchmark(ticker)
        bm_returns = BENCHMARK_RETURNS.get(bm_symbol, {})
        if not bm_returns:
            _excl("benchmark_leer")
            return None
        for key, val in (("1M", r1m), ("3M", r3m), ("6M", r6m), ("1J", r1j), ("3J", r3j)):
            bm_val = bm_returns.get(key)
            if key == "3J" and not REQUIRE_ALL_BENCHMARK_WINDOWS:
                if bm_val is not None and val is not None and val < bm_val:
                    _excl("benchmark_3J")
                    return None
                continue
            if bm_val is None or val is None:
                _excl(f"benchmark_{key}_nicht_vergleichbar")
                return None
            if val < bm_val:
                _excl(f"benchmark_{key}")
                return None

        heat_data = calc_heat(ticker_obj, info, current_price, market_cap)

        earnings = get_earnings_status(ticker_obj)
        if REQUIRE_EARNINGS_SAFE and not earnings["Earnings_OK"]:
            _excl(f"earnings_{earnings['Earnings_Status']}")
            return None

        m = collect_metrics(ticker_obj, info, sector)

        s1 = score_gewinn(m["ni_latest"])
        s2 = score_gewinntrend(m["ni_values"])
        s3 = score_wachstum(m["fwd_eps_growth_pct"], m["revenue_growth_pct"])
        s4 = score_bilanz(m["dte_pct"], m["current_ratio"], m["equity_rising"])
        s5 = score_fcf(m["fcf_values"])
        s6 = score_roic(m["roic_pct"], m["roe_pct"])
        s7 = score_moat(m["moat_score"])
        s8 = score_bewertung(m["peg"], m["upside_pct"])
        s9, eps_2028, sector_pe, fair_pe, target_qussai = score_qussai_kursziel(
            current_price, m["forward_eps"], sector, m["fwd_eps_growth_pct"]
        )

        scores = {
            "Gewinn": s1, "Gewinntrend": s2, "Wachstum": s3, "Bilanz": s4,
            "FCF": s5, "Kapitaleffizienz": s6, "Moat": s7, "Bewertung": s8,
            "Zielkurs_Qussai": s9
        }
        total = sum(scores.values()) / 9.0
        ziele_100 = sum(1 for v in scores.values() if v >= 99.9)
        ziele_80 = sum(1 for v in scores.values() if v >= 80)

        best_names = [k for k, v in scores.items() if v >= 99.9]
        worst_names = [k for k, v in scores.items() if v <= 0.1]
        best_str = ", ".join(best_names) if best_names else max(scores, key=scores.get)
        worst_str = ", ".join(worst_names) if worst_names else min(scores, key=scores.get)

        target_upside = None
        if target_qussai and current_price:
            target_upside = round(((target_qussai / current_price) - 1) * 100.0, 1)

        heat_score = heat_data["Heat_Score"] if heat_data else None
        upside_heat = heat_data["Upside_Heat_%"] if heat_data else None
        rating_score = heat_data["Rating_Score"] if heat_data else None
        revision = heat_data["Revision"] if heat_data else None
        mean_target = heat_data["Mean_Target"] if heat_data else None

        analyst_ok = (
            heat_data is not None and
            pos_52w is not None and pos_52w >= MIN_52W_POSITION * 100.0 and
            target_upside is not None and
            MIN_QUSSAI_UPSIDE < target_upside < MAX_QUSSAI_UPSIDE and
            heat_score is not None and heat_score >= MIN_HEAT
        )

        combined = (
            WEIGHT_FADI_COMBINED * total +
            WEIGHT_HEAT_COMBINED * (clamp(heat_score * 0.8) if heat_score is not None else 0.0) +
            WEIGHT_MOMENTUM_COMBINED * (clamp(r1j * 1.0) if r1j is not None else 0.0)
        )

        def _rel(a, b):
            return round(a - b, 1) if (a is not None and b is not None) else None

        profit_margin = safe_float(info.get("profitMargins"))
        return {
            "Ticker": ticker,
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Sector": sector,
            "Benchmark": bm_symbol,
            "Price": round(current_price, 2),
            "MarketCap_B": round(market_cap / 1e9, 2),
            **{f"Score_{c}": round(v, 1) for c, v in scores.items()},
            "Fadi_Gesamt_Score": round(total, 1),
            "Ziele_100_Prozent": ziele_100,
            "Ziele_Mindestens_80": ziele_80,
            "Staerkstes_Kriterium": best_str,
            "Schwaechstes_Kriterium": worst_str,
            "EPS_2028_Est": round(eps_2028, 2) if eps_2028 else None,
            "Sektor_PE": round(sector_pe, 1) if sector_pe else None,
            "Fair_PE_Used": round(fair_pe, 1) if fair_pe else None,
            "Target_Price_Qussai": round(target_qussai, 2) if target_qussai else None,
            "Upside_Qussai_%": target_upside,
            "PEG": m["peg"],
            "Upside_DCF_%": m["upside_pct"],
            "ROIC_%": m["roic_pct"],
            "ROE_%": m["roe_pct"],
            "NetMargin_%": round(profit_margin * 100.0, 1) if profit_margin is not None else None,
            "Fwd_EPS_Growth_%": round(m["fwd_eps_growth_pct"], 1) if m["fwd_eps_growth_pct"] is not None else None,
            "RevenueGrowth_%": round(m["revenue_growth_pct"], 1) if m["revenue_growth_pct"] is not None else None,
            "Hist_EPS_CAGR_%": round(m["eps_cagr_pct"], 1) if m["eps_cagr_pct"] is not None else None,
            "DebtToEquity_%": round(m["dte_pct"], 1) if m["dte_pct"] is not None else None,
            "CurrentRatio": m["current_ratio"],
            "Fair_Value_DCF": m["fair_value"],
            "Heat_Score": heat_score,
            "Upside_Heat_%": upside_heat,
            "Rating_Score": rating_score,
            "Revision": revision,
            "Mean_Target": mean_target,
            "52W_High": w52_high,
            "52W_Low": w52_low,
            "52W_Pos_%": pos_52w,
            "Dist_52W_High_%": dist_high,
            "Momentum_1M_%": r1m,
            "Momentum_3M_%": r3m,
            "Momentum_6M_%": r6m,
            "Momentum_1J_%": r1j,
            "Momentum_3J_%": r3j,
            "Benchmark_1M_%": bm_returns.get("1M"),
            "Benchmark_3M_%": bm_returns.get("3M"),
            "Benchmark_6M_%": bm_returns.get("6M"),
            "Benchmark_1J_%": bm_returns.get("1J"),
            "Benchmark_3J_%": bm_returns.get("3J"),
            "Rel_1M_%": _rel(r1m, bm_returns.get("1M")),
            "Rel_3M_%": _rel(r3m, bm_returns.get("3M")),
            "Rel_6M_%": _rel(r6m, bm_returns.get("6M")),
            "Rel_1J_%": _rel(r1j, bm_returns.get("1J")),
            "Rel_3J_%": _rel(r3j, bm_returns.get("3J")),
            "Combined_Score": round(combined, 2),
            "Analyst_Bestaetigt": analyst_ok,
            **earnings,
        }
    except Exception as exc:
        log.debug(f"{ticker}: Fehler {exc}")
        _excl("exception")
        return None


# ============================================================
# FINALE LISTE: bester pro Sektor
# ============================================================

def build_best_per_sector(confirmed):
    if confirmed.empty:
        return confirmed
    confirmed = confirmed[confirmed["Analyst_Bestaetigt"] == True].copy()
    if confirmed.empty:
        return confirmed
    df = confirmed.sort_values(
        by=["Combined_Score", "Fadi_Gesamt_Score", "Heat_Score"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    best_per_sector = df.drop_duplicates(subset="Sector", keep="first").reset_index(drop=True)
    best_per_sector = best_per_sector.sort_values(
        by=["Combined_Score", "Fadi_Gesamt_Score"],
        ascending=[False, False]
    ).reset_index(drop=True)
    best_per_sector.index = best_per_sector.index + 1
    return best_per_sector


# ============================================================
# MESSENGER (TELEGRAM, WHATSAPP & E-MAIL)
# ============================================================

def _telegram_post(token, chat_id, text, parse_mode=None):
    payload = {"chat_id": chat_id, "text": text}
    if parse_mode:
        payload["parse_mode"] = parse_mode
    try:
        res = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                            json=payload, timeout=15)
        try:
            body = res.json()
        except Exception:
            body = {}
        ok = res.status_code == 200 and body.get("ok", True)
        if not ok:
            log.warning(f"Telegram Fehler: HTTP {res.status_code} | {body.get('description', res.text[:300])}")
        return ok
    except requests.RequestException as exc:
        log.warning(f"Telegram Request fehlgeschlagen: {exc}")
        return False


def send_telegram(text):
    if not ENABLE_TELEGRAM:
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.info("Telegram nicht konfiguriert – übersprungen.")
        return
    truncated = truncate_msg(text)
    if _telegram_post(token, chat_id, truncated, parse_mode="HTML"):
        return
    plain = re.sub(r"<[^>]+>", "", text).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    plain = truncate_msg(plain)
    if not _telegram_post(token, chat_id, plain, parse_mode=None):
        log.error("Telegram konnte auch im Plain-Text-Fallback nicht gesendet werden.")


def send_whatsapp(text):
    if not ENABLE_WHATSAPP:
        return
    phone = os.getenv("WHATSAPP_PHONE")
    apikey = os.getenv("WHATSAPP_API_KEY")
    if not phone or not apikey:
        log.warning("WhatsApp nicht konfiguriert: WHATSAPP_PHONE oder WHATSAPP_API_KEY fehlt.")
        return
    phone = phone.strip()
    if not phone.startswith("+"):
        phone = "+" + phone.lstrip("+")
    message = truncate_msg(text)
    for attempt in range(1, 4):
        try:
            res = requests.get("https://api.callmebot.com/whatsapp.php",
                               params={"phone": phone, "text": message, "apikey": apikey},
                               timeout=20)
            body = res.text.strip()
            if res.status_code == 200 and "Message queued" in body:
                log.info("WhatsApp Nachricht erfolgreich an CallMeBot übergeben.")
                return
            log.warning("WhatsApp Versuch %d/3 fehlgeschlagen: HTTP %s | Antwort: %s",
                        attempt, res.status_code, body[:500])
        except requests.RequestException as exc:
            log.warning("WhatsApp Versuch %d/3 fehlgeschlagen: %s", attempt, exc)
        time.sleep(3)
    log.error("WhatsApp konnte nach 3 Versuchen nicht gesendet werden.")


def send_email(subject, text):
    if not ENABLE_EMAIL:
        return
    sender = os.getenv("EMAIL_SENDER")
    password = os.getenv("EMAIL_PASSWORD")
    recipient = EMAIL_RECIPIENT
    if not sender or not password:
        log.warning("E-Mail nicht konfiguriert: EMAIL_SENDER oder EMAIL_PASSWORD fehlt.")
        return
    try:
        msg = MIMEMultipart()
        msg["From"] = sender
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.attach(MIMEText(text, "plain", "utf-8"))
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
        log.info(f"E-Mail erfolgreich an {recipient} gesendet.")
    except Exception as exc:
        log.error(f"E-Mail Versand fehlgeschlagen: {exc}")


def format_messenger_summary(final_df, total_tickers, fg_score, fg_rating):
    fg_text = f"{fg_score} ({fg_rating})" if fg_score is not None else "N/A"

    lines = [
        f"🏆 <b>Fadi Ranking v12.1 | {TODAY}</b>",
        f"F&amp;G: {html_escape(str(fg_text))} | Ticker: {total_tickers} | Final: {len(final_df)}",
        f"<i>Earnings-Filter: vor≥{EARNINGS_DAYS_BEFORE}T | nach≥{EARNINGS_MIN_DAYS_AFTER}T</i>",
        "",
        "<b>🏅 Bester pro Sektor (alle Filter)</b>",
    ]

    tickers_summary = []

    for idx, (_, r) in enumerate(final_df.iterrows(), start=1):
        upside = r.get('Upside_Qussai_%')
        rev_val = r.get('Revision')
        rev = int(rev_val) if pd.notna(rev_val) else 0
        ticker_html = html_escape(str(r['Ticker']))
        sector_html = html_escape(str(r['Sector']))
        tickers_summary.append(str(r['Ticker']))

        lines.append(
            f"{idx}. <b>{ticker_html}</b> ({sector_html}) | "
            f"Combined: <b>{_fmt_num(r.get('Combined_Score'))}</b>"
        )
        lines.append(
            f"   Fadi: {_fmt_num(r.get('Fadi_Gesamt_Score'))}% "
            f"({int(r.get('Ziele_100_Prozent', 0))}/9) | "
            f"Heat: {_fmt_num(r.get('Heat_Score'))} | "
            f"Qussai: {_fmt_num(upside, plus=True)}% | Rev: {rev:+d}"
        )
        lines.append(
            f"   1J: {_fmt_num(r.get('Momentum_1J_%'), plus=True)}% | "
            f"3J: {_fmt_num(r.get('Momentum_3J_%'), plus=True)}% | "
            f"52W-Pos: {_fmt_num(r.get('52W_Pos_%'))}%"
        )
        earnings_hint = html_escape(str(r.get("Earnings_Hint", "ℹ️ Earnings: n/a")))
        lines.append(f"   📅 {earnings_hint}")

    lines.append("")
    lines.append(f"📄 Report: {REPORT_SUFFIX}")
    lines.append("")
    summary_html = html_escape(", ".join(tickers_summary))
    lines.append(f"<b>📌 Zusammenfassung:</b> {summary_html}")

    text_telegram = "\n".join(lines)

    text_whatsapp = (
        text_telegram
        .replace("<b>", "*")
        .replace("</b>", "*")
        .replace("<i>", "_")
        .replace("</i>", "_")
        .replace("&amp;", "&")
    )
    return text_telegram, text_whatsapp


# ============================================================
# MAIN
# ============================================================

def main():
    global BENCHMARK_RETURNS, SP500_SET, NDX_SET, DOW_SET
    log.info(f"Starte Fadi Ranking v12.1 (Fadi + Qussai + Analysten + Benchmark + Earnings) für {TODAY}")
    log.info(f"Earnings-Filter: REQUIRE_EARNINGS_SAFE={REQUIRE_EARNINGS_SAFE} "
             f"(vor={EARNINGS_DAYS_BEFORE}T, nach>={EARNINGS_MIN_DAYS_AFTER}T, frisch<={EARNINGS_FRESH_DAYS}T)")

    SP500_SET = set(fetch_sp500_tickers())
    NDX_SET = set(fetch_nasdaq100_tickers())
    DOW_SET = set(fetch_dow_tickers())
    log.info(f"Index-Sets: SP500={len(SP500_SET)}, NDX={len(NDX_SET)}, DOW={len(DOW_SET)}")

    fg_score, fg_rating = get_fear_and_greed_index()

    log.info("Lade Benchmark-Performance (SPY, QQQ, DIA, VTI)...")
    for name, sym in BENCHMARKS.items():
        BENCHMARK_RETURNS[sym] = calc_benchmark_returns(sym)
        log.info(f"  {sym}: {BENCHMARK_RETURNS[sym]}")

    for sym, rets in BENCHMARK_RETURNS.items():
        if not rets:
            log.warning(f"Benchmark {sym} lieferte keine Renditen – Ticker mit diesem Benchmark werden verworfen.")

    tickers = fetch_combined_tickers()
    log.info(f"Gesamtanzahl Ticker: {len(tickers)}")

    results = []
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i: i + BATCH_SIZE]
        log.info(f"Verarbeite Batch {i // BATCH_SIZE + 1} ({len(batch)} Ticker)...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(analyze_ticker, t): t for t in batch}
            for future in as_completed(futures):
                t = futures[future]
                row = future.result()
                if row is not None:
                    results.append(row)
                time.sleep(REQUEST_DELAY)

    if EXCLUSION_COUNTS:
        log.info("Ausschlussgründe (Top):")
        for reason, cnt in sorted(EXCLUSION_COUNTS.items(), key=lambda x: -x[1])[:15]:
            log.info(f"  {reason}: {cnt}")

    df = pd.DataFrame(results)
    if df.empty:
        log.error("Keine Daten – Abbruch.")
        return

    df = df[
        (df["Momentum_1M_%"].notna()) & (df["Momentum_1M_%"] >= MIN_1M_RETURN) &
        (df["Momentum_3M_%"].notna()) & (df["Momentum_3M_%"] >= MIN_3M_RETURN) &
        (df["Momentum_6M_%"].notna()) & (df["Momentum_6M_%"] >= MIN_6M_RETURN) &
        (df["Momentum_1J_%"].notna()) & (df["Momentum_1J_%"] > MIN_1Y_RETURN)
    ].reset_index(drop=True)

    df_fadi_top = df.sort_values(by=["Fadi_Gesamt_Score", "Ziele_100_Prozent"],
                                 ascending=[False, False]).head(TOP_N_FADI).reset_index(drop=True)

    confirmed = df_fadi_top[df_fadi_top["Analyst_Bestaetigt"]].copy()

    final = build_best_per_sector(confirmed)

    with csv_lock:
        df.to_csv(CSV_PATH, index=False, encoding="utf-8")
        df_fadi_top.to_csv(CSV_PATH.replace(".csv", "_fadi_top100.csv"), index=False, encoding="utf-8")
        confirmed.to_csv(CSV_PATH.replace(".csv", "_confirmed.csv"), index=False, encoding="utf-8")
        final.to_csv(CSV_PATH.replace(".csv", "_final.csv"), index=False, encoding="utf-8")

    report_path = os.path.join(REPORTS_DIR, f"{TODAY}{REPORT_SUFFIX}")

    lines = [
        f"# Fadi Ranking v12.1 (Qussai + Analysten + Benchmark + Earnings) – {TODAY}",
        f"- **Fear & Greed Index:** {fg_score} ({fg_rating})",
        f"- **Bewertete Ticker:** {len(df)} / {len(tickers)}",
        f"- **Ausschluss:** 1M/3M/6M ≥ {MIN_1M_RETURN} %, 1J > {MIN_1Y_RETURN} %",
        f"- **Benchmark-Filter:** Aktie ≥ zugewiesener Benchmark in 1M/3M/6M/1J "
        f"(3J optional, REQUIRE_ALL={REQUIRE_ALL_BENCHMARK_WINDOWS})",
        f"- **Earnings-Filter:** `REQUIRE_EARNINGS_SAFE={REQUIRE_EARNINGS_SAFE}` "
        f"(vor={EARNINGS_DAYS_BEFORE}T, nach≥{EARNINGS_MIN_DAYS_AFTER}T, frisch≤{EARNINGS_FRESH_DAYS}T)",
        f"- **Bestätigt:** {len(confirmed)} | **Final (1 pro Sektor):** {len(final)}",
        "",
        "## Ausschlussgründe (Top 15)",
        "",
    ]
    for reason, cnt in sorted(EXCLUSION_COUNTS.items(), key=lambda x: -x[1])[:15]:
        lines.append(f"- `{reason}`: {cnt}")

    lines += [
        "",
        "## Finale Liste (bester pro Sektor, alle Filter erfüllt)",
        "",
    ]
    for i, (_, r) in enumerate(final.iterrows(), 1):
        rev = int(r['Revision']) if pd.notna(r['Revision']) else 0
        lines.append(
            f"{i}. **{r['Ticker']}** ({r['Name']}) – **{r['Sector']}** | "
            f"Benchmark: {r['Benchmark']} | Combined: **{_fmt_num(r['Combined_Score'])}** | "
            f"Fadi: {_fmt_num(r['Fadi_Gesamt_Score'])}% ({int(r['Ziele_100_Prozent'])}/9) | "
            f"Heat: {_fmt_num(r['Heat_Score'])} | 1J: {_fmt_num(r['Momentum_1J_%'], plus=True)}% | "
            f"3J: {_fmt_num(r['Momentum_3J_%'], plus=True)}% | 52W-Pos: {_fmt_num(r['52W_Pos_%'])}% | "
            f"Qussai-Upside: {_fmt_num(r['Upside_Qussai_%'], plus=True)}% | Rev: {rev:+d} | "
            f"Earnings: {r.get('Earnings_Hint', 'n/a')}"
        )

    tickers_only = ", ".join(final["Ticker"].astype(str).tolist())
    lines.append("")
    lines.append(f"**📌 Zusammenfassung:** {tickers_only}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "=" * 110)
    print(f"FERTIG. {len(df)} Ticker nach Ausschluss → {len(confirmed)} bestätigt → {len(final)} final (1 pro Sektor).")
    print("\nFinale Liste (1 bester pro Sektor, alle Filter erfüllt):")
    for i, (_, r) in enumerate(final.iterrows(), 1):
        print(f"  {i:2d}. {r['Ticker']:6s} | {r['Sector']:22s} | BM: {r['Benchmark']:4s} | "
              f"Combined: {_fmt_num(r['Combined_Score'], '.2f')} | "
              f"Fadi: {_fmt_num(r['Fadi_Gesamt_Score'])}% | "
              f"Heat: {_fmt_num(r['Heat_Score'], '.2f')} | "
              f"1J: {_fmt_num(r['Momentum_1J_%'], '+.1f')}% | "
              f"{r.get('Earnings_Hint', '')}")
    print("=" * 110)
    print(f"Zusammenfassung: {tickers_only}")
    print(f"CSV (all): {CSV_PATH}")
    print(f"CSV (Top 100 Fadi): {CSV_PATH.replace('.csv', '_fadi_top100.csv')}")
    print(f"CSV (bestätigt): {CSV_PATH.replace('.csv', '_confirmed.csv')}")
    print(f"CSV (final): {CSV_PATH.replace('.csv', '_final.csv')}")
    print(f"Report: {report_path}")

    if not final.empty:
        log.info("Sende Messenger-Benachrichtigungen...")
        msg_tg, msg_wa = format_messenger_summary(final, len(tickers), fg_score, fg_rating)
        send_telegram(msg_tg)
        send_whatsapp(msg_wa)
        send_email(f"Fadi Ranking v12.1 – {TODAY}", msg_wa)


if __name__ == "__main__":
    main()
