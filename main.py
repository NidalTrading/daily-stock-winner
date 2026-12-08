# -*- coding: utf-8 -*-
"""
Fadi-Final Aktien-Screener – S&P 500 + Nasdaq 100
DeepSeek-Edition v3.3 (Fadi-konform + Qualitäts-/Bewertungs-Split + WhatsApp/Telegram)

Fadi-Prinzipien:
1. Langfristig (5+ Jahre) zählt Qualität – kurzfristig ist der Markt irrational.
2. 5 Jahre profitabel, 4 positiv, Trend steigend, Forward-EPS-Wachstum positiv.
3. Positiver Free Cashflow über mehrere Jahre.
4. Starke Bilanz: steigendes Eigenkapital, Debt nicht hoch, Current Ratio > 1.2.
5. Moat: WIDE / NARROW / NONE (Margins, ROE, ROIC, FCF-Margin).
6. ROIC und ROE – Management-Effizienz.
7. Earnings Quality: OCF / Net Income > 0.8.
8. Preis ≠ Wert: Fair Value mit 5-Jahres-Horizont + Diskontierung.
9. Kein Daytrading – 5+ Jahre halten, Paper-Trading zuerst.

v3.3-Änderungen (aus KI-Review):
- EPS-CAGR aus historischen Daten statt Quartals-YoY (PEG-Fix)
- FCF: OCF - abs(Capex)
- Fair Value: 15% Growth-Cap, 10% Diskont, kein Upside-Cap (Roh-Wert zusätzlich)
- Fadi_Score = 70% Quality + 30% Valuation
- Current Ratio & Equity-Trend als Soft-Filter
- ROIC/OCF-NI für Financials/REITs ausgesetzt
- Spezifische Exceptions statt pauschalem try/except

Keine Anlageberatung.
"""

import os
import sys
import time
import logging
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache

import pandas as pd
import requests
import yfinance as yf

# ==========================================
# KONFIGURATION
# ==========================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
REPORTS_BASE_DIR = os.path.join(SCRIPT_DIR, "reports")
REPORTS_DIR = os.path.join(REPORTS_BASE_DIR, datetime.now().strftime("%Y-%m-%d"))

for p in (RESULTS_DIR, REPORTS_BASE_DIR, REPORTS_DIR):
    if os.path.isfile(p) or os.path.islink(p):
        os.remove(p)

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

TODAY = datetime.now().strftime("%Y-%m-%d")
CSV_PATH = os.path.join(RESULTS_DIR, f"DeepSeek_Fadi_Screener_{TODAY}.csv")
LOG_PATH = os.path.join(RESULTS_DIR, f"DeepSeek_Fadi_Screener_{TODAY}.log")
REPORT_SUFFIX = "_deepseek_fadi.md"

MAX_WORKERS = 3
REQUEST_DELAY = 0.4
BATCH_SIZE = 20
YF_RETRIES = 3
YF_RETRY_BACKOFF = 1.5

MIN_MARKET_CAP = 2_000_000_000

# --- Profit-Filter: 5 Jahre, 4 positiv, Trend steigend ---
USE_PROFIT_FILTER = True
REQUIRED_PROFIT_YEARS = 5
MIN_AVAILABLE_YEARS = 4
MIN_POSITIVE_PROFIT_YEARS = 4
MIN_REVENUE_GROWTH_PCT = 5.0
MIN_FORWARD_EPS_GROWTH_PCT = 3.0
MIN_PROFIT_TREND_RATIO = 0.6

# --- FCF ---
USE_FCF_FILTER = True
FCF_MIN_YEARS = 3
FCF_REQUIRE_POSITIVE_LATEST = True

# --- Bilanz: SOFT-Filter (fließen ins Scoring ein) ---
USE_EQUITY_TREND_FILTER = False
EQUITY_MIN_YEARS = 3
MAX_DEBT_TO_EQUITY = 150.0
MIN_CURRENT_RATIO = 1.0
SOFT_BALANCE_FILTER = True

# --- Earnings Quality (OCF / NI) ---
USE_EARNINGS_QUALITY_FILTER = True
MIN_OCF_TO_NI = 0.8
EARNINGS_QUALITY_YEARS = 3
EXCLUDE_OCF_FOR_SECTORS = {"Financial Services", "Real Estate"}

# --- Bewertung: 5-Jahres-Horizont ---
SCENARIO_HORIZON_YEARS = 5
DISCOUNT_RATE = 0.10
EPS_GROWTH_CAP = 0.15
MAX_PEG_FILTER = 3.0
UPSIDE_CAP_PCT = None

# --- Fadi_Score-Split ---
QUALITY_WEIGHT = 0.70
VALUATION_WEIGHT = 0.30

SECTOR_TARGET_PE = {
    "Technology": 28,
    "Communication Services": 24,
    "Healthcare": 22,
    "Consumer Cyclical": 20,
    "Consumer Defensive": 21,
    "Industrials": 20,
    "Energy": 14,
    "Financial Services": 15,
    "Utilities": 18,
    "Real Estate": 20,
    "Basic Materials": 16,
}
DEFAULT_TARGET_PE = 20

EXCLUDE_TICKERS = {"GOOG"}

# --- Top-10-Ausgabe ---
TOP10_SIZE = 10
MAX_PER_SECTOR_TOP10 = 2
MIN_UPSIDE_FOR_TOP10 = 0.0

# --- Benachrichtigungen ---
ENABLE_TELEGRAM = True
ENABLE_WHATSAPP = True
MAX_MSG_LEN = 2500

COLUMNS = [
    "Ticker", "Name", "Sector", "Price", "MarketCap_B",
    "Fadi_Rating", "Fadi_Score", "Quality_Score", "Valuation_Score",
    "RevenueGrowth_%", "EPS_CAGR_%",
    "NetMargin_%", "ROE_%", "ROIC_%", "CurrentRatio",
    "OCF_to_NI", "Forward_PE", "PEG",
    "Equity_B", "Fair_Value_Base", "Target_PE",
    "Upside_Base_%", "Upside_Raw_%",
    "Profit_Positive_Years", "FCF_Positive_Years",
    "Moat_Score", "Moat_Category"
]
REV_COLUMNS = [f"Rev_{year}" for year in range(2016, 2030)]
ALL_COLUMNS = COLUMNS + REV_COLUMNS

csv_lock = threading.Lock()
rejection_counter = Counter()
rejection_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("deepseek_fadi_screener")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
WIKI_HEADERS = {
    "User-Agent": (
        "DeepSeekFadiStockScreener/3.3 "
        "(https://github.com/NidalTrading; nidal.ali@gmail.com) "
        "Python-requests/2.31"
    )
}


# ==========================================
# HILFSFUNKTIONEN
# ==========================================

def safe_float(value, default=None):
    try:
        if value is None or pd.isna(value):
            return default
        result = float(value)
        if result != result or result in (float("inf"), float("-inf")):
            return default
        return result
    except (TypeError, ValueError):
        return default


def normalize_sector(sector):
    if not sector:
        return "Unknown"
    s = str(sector).strip().lower()
    mapping = {
        "financial": "Financial Services",
        "financial services": "Financial Services",
        "financials": "Financial Services",
        "technology": "Technology",
        "tech": "Technology",
        "information technology": "Technology",
        "communication services": "Communication Services",
        "healthcare": "Healthcare",
        "health care": "Healthcare",
        "consumer cyclical": "Consumer Cyclical",
        "consumer defensive": "Consumer Defensive",
        "industrials": "Industrials",
        "energy": "Energy",
        "utilities": "Utilities",
        "real estate": "Real Estate",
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


def growth_trend_ok(values, min_positive_ratio=MIN_PROFIT_TREND_RATIO):
    values = [float(v) for v in values if pd.notna(v)]
    if len(values) < 2:
        return False
    if values[-1] <= values[0]:
        return False
    diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    positive = sum(1 for d in diffs if d > 0)
    return positive >= len(diffs) * min_positive_ratio


def format_revenue_short(row, max_years=3):
    rev_cols = sorted([c for c in row.index if str(c).startswith("Rev_")])
    parts = []
    for c in rev_cols:
        v = row.get(c)
        if pd.notna(v) and str(v).strip().lower() not in ("", "nan", "n/a"):
            year = c.replace("Rev_", "")[-2:]
            parts.append(f"{year}:{v}")
    if not parts:
        return "N/A"
    return " → ".join(parts[-max_years:])


def get_fadi_rating(fadi_score, upside, peg):
    if fadi_score >= 80 and upside >= 20 and (peg is None or peg <= 1.8):
        return "STRONG BUY"
    if fadi_score >= 65 and upside >= 5 and (peg is None or peg <= 2.2):
        return "BUY"
    if fadi_score >= 50 and upside >= -15:
        return "HOLD"
    return "AVOID"


def moat_category(score):
    if score >= 70:
        return "WIDE"
    if score >= 40:
        return "NARROW"
    return "NONE"


def reject(ticker, reason):
    with rejection_lock:
        rejection_counter[reason] += 1
    log.info(f"{ticker}: übersprungen ({reason})")


def truncate_msg(msg, max_len=MAX_MSG_LEN):
    if len(msg) <= max_len:
        return msg
    return msg[: max_len - 20] + "\n\n… (gekürzt)"


# ==========================================
# YFINANCE ROBUST WRAPPER
# ==========================================

def yf_get(ticker_obj, attr, default=None):
    for attempt in range(YF_RETRIES):
        try:
            val = getattr(ticker_obj, attr, None)
            if val is not None and (not hasattr(val, "empty") or not val.empty):
                return val
            return default if val is None else val
        except (KeyError, ValueError, TypeError, IndexError) as e:
            if attempt == YF_RETRIES - 1:
                log.debug(f"yf_get({attr}) failed: {e}")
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
        except (KeyError, ValueError, TypeError, IndexError) as e:
            log.debug(f"yf_get_info failed: {e}")
            time.sleep(YF_RETRY_BACKOFF ** attempt)
    return {}


# ==========================================
# TICKER-LISTE & MARKTDATEN
# ==========================================

@lru_cache(maxsize=1)
def fetch_sp500_tickers():
    tickers = []
    try:
        url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
        df = pd.read_csv(url)
        tickers = df["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
        log.info(f"S&P 500 Ticker geladen: {len(tickers)}")
    except (requests.RequestException, pd.errors.ParserError) as error:
        log.warning(f"S&P 500 CSV fehlgeschlagen: {error}")
    if not tickers:
        try:
            tables = pd.read_html(
                "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                storage_options=WIKI_HEADERS
            )
            tickers = tables[0]["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
            log.info(f"S&P 500 Wikipedia Ticker geladen: {len(tickers)}")
        except (requests.RequestException, ValueError, IndexError) as error:
            log.warning(f"S&P 500 Wikipedia fehlgeschlagen: {error}")
    return tickers


@lru_cache(maxsize=1)
def fetch_nasdaq100_tickers():
    tickers = []
    try:
        tables = pd.read_html(
            "https://www.slickcharts.com/nasdaq100",
            storage_options={"User-Agent": USER_AGENT}
        )
        for df in tables:
            if "Symbol" in df.columns:
                tickers = df["Symbol"].dropna().astype(str).str.replace(".", "-", regex=False).tolist()
                if len(tickers) > 50:
                    break
        log.info(f"Nasdaq 100 Ticker geladen: {len(tickers)}")
    except (requests.RequestException, ValueError) as error:
        log.warning(f"Nasdaq 100 fehlgeschlagen: {error}")
    return tickers


def fetch_combined_tickers():
    sp500 = fetch_sp500_tickers()
    nasdaq100 = fetch_nasdaq100_tickers()
    return sorted(set(sp500 + nasdaq100) - EXCLUDE_TICKERS)


def get_fear_and_greed_index():
    for attempt in range(2):
        try:
            res = requests.get(
                "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
                headers={"User-Agent": USER_AGENT},
                timeout=10
            )
            if res.status_code == 200:
                data = res.json().get("fearandgreed", {})
                return round(float(data.get("score", 0)), 1), str(data.get("rating", "N/A")).replace("_", " ").title()
        except (requests.RequestException, ValueError, KeyError) as error:
            log.warning(f"Fear & Greed Index fehlgeschlagen (Versuch {attempt+1}): {error}")
    return None, "N/A"


# ==========================================
# EPS-CAGR & FADI-PRÜFUNGEN
# ==========================================

def historical_eps_cagr(ticker_obj, info, years=4):
    try:
        income = yf_get(ticker_obj, "income_stmt")
        eps = row_value(income, ["Basic EPS", "Diluted EPS", "EPS"])
        if len(eps) >= 3:
            vals = eps.tail(years + 1).values
            if vals[0] > 0 and vals[-1] > 0:
                n = len(vals) - 1
                cagr = (vals[-1] / vals[0]) ** (1 / n) - 1
                return min(max(cagr, -0.20), EPS_GROWTH_CAP)
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        pass

    try:
        forward_eps = safe_float(info.get("forwardEps"))
        trailing_eps = safe_float(info.get("trailingEps"))
        if forward_eps and trailing_eps and trailing_eps > 0 and forward_eps > 0:
            cagr = (forward_eps / trailing_eps) - 1
            return min(max(cagr, -0.20), EPS_GROWTH_CAP)
    except (ValueError, TypeError, ZeroDivisionError):
        pass

    return None


def check_profitability(ticker_obj, info, eps_cagr):
    try:
        income = yf_get(ticker_obj, "income_stmt")
        if income is None or (hasattr(income, "empty") and income.empty):
            return False, 0, {}, 0.0

        net_income = row_value(income, ["Net Income", "Net Income Common Stockholders", "NetIncome"])
        revenue = row_value(income, ["Total Revenue", "Operating Revenue", "Revenue"])

        if net_income.empty or revenue.empty:
            return False, 0, {}, 0.0
        if len(net_income) < MIN_AVAILABLE_YEARS or len(revenue) < MIN_AVAILABLE_YEARS:
            return False, 0, {}, 0.0

        n_years = min(REQUIRED_PROFIT_YEARS, len(net_income))
        ni_tail = net_income.tail(n_years)
        rev_tail = revenue.tail(n_years)

        positive_profit_years = sum(1 for v in ni_tail.values if v > 0)

        if positive_profit_years < MIN_POSITIVE_PROFIT_YEARS:
            return False, positive_profit_years, {}, 0.0
        if ni_tail.iloc[-1] <= 0:
            return False, positive_profit_years, {}, 0.0
        if not growth_trend_ok(rev_tail.values, MIN_PROFIT_TREND_RATIO):
            return False, positive_profit_years, {}, 0.0

        rev_growth_pct = safe_float(info.get("revenueGrowth"), 0.0) * 100.0
        eps_growth_pct = (eps_cagr or 0.0) * 100.0

        if rev_growth_pct < MIN_REVENUE_GROWTH_PCT:
            return False, positive_profit_years, {}, eps_growth_pct
        if eps_growth_pct < MIN_FORWARD_EPS_GROWTH_PCT:
            return False, positive_profit_years, {}, eps_growth_pct

        revenue_history = {}
        for idx, val in rev_tail.items():
            year = str(idx.year) if hasattr(idx, "year") else str(idx)[:4]
            revenue_history[f"Rev_{year}"] = round(float(val) / 1e9, 2)

        return True, positive_profit_years, revenue_history, eps_growth_pct
    except (KeyError, ValueError, TypeError, IndexError) as error:
        log.debug(f"Profitability Fehler: {error}")
        return False, 0, {}, 0.0


def check_fcf(ticker_obj, info, sector):
    if sector == "Financial Services":
        return True, FCF_MIN_YEARS
    try:
        cashflow = yf_get(ticker_obj, "cashflow")
        fcf = row_value(cashflow, ["Free Cash Flow", "Free Cashflow"])
        if fcf.empty:
            ocf = row_value(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
            capex = row_value(cashflow, ["Capital Expenditure"])
            if not ocf.empty and not capex.empty:
                common = ocf.index.intersection(capex.index)
                fcf = ocf.loc[common] - capex.loc[common].abs()
        if fcf.empty or len(fcf) < FCF_MIN_YEARS:
            fcf_info = safe_float(info.get("freeCashflow"))
            if fcf_info and fcf_info > 0:
                return True, 1
            return False, 0
        recent = fcf.tail(FCF_MIN_YEARS)
        positive_years = sum(1 for v in recent.values if v > 0)
        if recent.sum() <= 0:
            return False, positive_years
        if FCF_REQUIRE_POSITIVE_LATEST and recent.iloc[-1] <= 0:
            return False, positive_years
        return True, positive_years
    except (KeyError, ValueError, TypeError, IndexError) as error:
        log.debug(f"FCF Fehler: {error}")
        return False, 0


def check_balance_sheet(ticker_obj, info, sector):
    try:
        balance = yf_get(ticker_obj, "balance_sheet")
        equity = row_value(balance, [
            "Stockholders Equity", "Total Stockholder Equity",
            "Common Stock Equity", "Total Equity"
        ])
        if equity.empty or len(equity) < EQUITY_MIN_YEARS:
            return False, 0.0, 999.0, None
        vals = equity.tail(EQUITY_MIN_YEARS).values
        if any(v <= 0 for v in vals):
            return False, float(vals[-1]), 999.0, None

        total_debt_series = row_value(balance, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
        total_debt = safe_float(total_debt_series.iloc[-1], 0.0) if not total_debt_series.empty else 0.0
        dte = (total_debt / vals[-1]) * 100.0 if vals[-1] > 0 else 999.0

        ca = row_value(balance, ["Current Assets", "Total Current Assets"])
        cl = row_value(balance, ["Current Liabilities", "Total Current Liabilities"])
        current_ratio = None
        if not ca.empty and not cl.empty:
            cr_val = safe_float(ca.iloc[-1])
            cl_val = safe_float(cl.iloc[-1])
            if cr_val and cl_val and cl_val > 0:
                current_ratio = round(cr_val / cl_val, 2)

        if SOFT_BALANCE_FILTER:
            if sector != "Financial Services" and dte > 300:
                return False, float(vals[-1]), dte, current_ratio
            if sector != "Financial Services" and current_ratio is not None and current_ratio < 0.5:
                return False, float(vals[-1]), dte, current_ratio
            if not growth_trend_ok(vals, 0.3):
                return False, float(vals[-1]), dte, current_ratio
        else:
            if sector != "Financial Services" and dte > MAX_DEBT_TO_EQUITY:
                return False, float(vals[-1]), dte, current_ratio
            if sector != "Financial Services" and current_ratio is not None and current_ratio < MIN_CURRENT_RATIO:
                return False, float(vals[-1]), dte, current_ratio
            if not growth_trend_ok(vals, MIN_PROFIT_TREND_RATIO):
                return False, float(vals[-1]), dte, current_ratio

        return True, float(vals[-1]), dte, current_ratio
    except (KeyError, ValueError, TypeError, IndexError) as error:
        log.debug(f"Balance Sheet Fehler: {error}")
        return False, 0.0, 999.0, None


def check_earnings_quality(ticker_obj, sector):
    if sector in EXCLUDE_OCF_FOR_SECTORS:
        return None
    try:
        income = yf_get(ticker_obj, "income_stmt")
        cashflow = yf_get(ticker_obj, "cashflow")
        ni = row_value(income, ["Net Income", "Net Income Common Stockholders"])
        ocf = row_value(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        if ni.empty or ocf.empty:
            return None
        common = ni.index.intersection(ocf.index)
        if len(common) == 0:
            return None
        ratios = (ocf.loc[common] / ni.loc[common]).replace([float("inf"), float("-inf")], pd.NA).dropna()
        if ratios.empty:
            return None
        return round(float(ratios.tail(EARNINGS_QUALITY_YEARS).mean()), 2)
    except (KeyError, ValueError, TypeError, IndexError) as error:
        log.debug(f"Earnings Quality Fehler: {error}")
        return None


def calculate_roic(ticker_obj, sector):
    if sector == "Financial Services":
        return None
    try:
        income = yf_get(ticker_obj, "income_stmt")
        balance = yf_get(ticker_obj, "balance_sheet")

        ebit = row_value(income, ["EBIT", "Operating Income", "Operating Income Loss"])
        tax = row_value(income, ["Tax Provision", "Income Tax Expense"])
        pretax = row_value(income, ["Pretax Income", "Income Before Tax"])

        if ebit.empty:
            return None

        ebit_last = safe_float(ebit.iloc[-1])
        if ebit_last is None or ebit_last <= 0:
            return None

        tax_rate = 0.21
        if not tax.empty and not pretax.empty:
            t = safe_float(tax.iloc[-1])
            p = safe_float(pretax.iloc[-1])
            if t is not None and p and p > 0:
                tax_rate = min(max(t / p, 0.0), 0.5)

        nopat = ebit_last * (1 - tax_rate)

        equity = row_value(balance, ["Stockholders Equity", "Total Stockholder Equity", "Total Equity"])
        total_debt_series = row_value(balance, ["Total Debt"])
        cash = row_value(balance, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])

        if equity.empty:
            return None
        eq = safe_float(equity.iloc[-1], 0.0)
        debt = safe_float(total_debt_series.iloc[-1], 0.0) if not total_debt_series.empty else 0.0
        cash_val = safe_float(cash.iloc[-1], 0.0) if not cash.empty else 0.0

        invested = eq + debt - cash_val
        if invested <= 0:
            return None
        return round((nopat / invested) * 100.0, 1)
    except (KeyError, ValueError, TypeError, IndexError) as error:
        log.debug(f"ROIC Fehler: {error}")
        return None


def calculate_fcf_margin(ticker_obj, info):
    try:
        cashflow = yf_get(ticker_obj, "cashflow")
        income = yf_get(ticker_obj, "income_stmt")
        fcf = row_value(cashflow, ["Free Cash Flow", "Free Cashflow"])
        revenue = row_value(income, ["Total Revenue", "Operating Revenue"])
        if fcf.empty or revenue.empty:
            fcf_info = safe_float(info.get("freeCashflow"))
            mcap = safe_float(info.get("marketCap"))
            if fcf_info and mcap and mcap > 0:
                return fcf_info / mcap
            return None
        common = fcf.index.intersection(revenue.index)
        if len(common) == 0:
            return None
        ratios = (fcf.loc[common] / revenue.loc[common]).replace
