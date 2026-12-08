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
    return " -> ".join(parts[-max_years:])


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
        ratios = (fcf.loc[common] / revenue.loc[common]).replace([float("inf"), float("-inf")], pd.NA).dropna()
        return float(ratios.tail(3).mean()) if not ratios.empty else None
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def calculate_moat_score(info, revenue_growth, net_margin, roe, roic, fcf_margin, current_ratio):
    score = 0

    if net_margin >= 0.20:
        score += 20
    elif net_margin >= 0.12:
        score += 12

    if roe >= 0.20:
        score += 15
    elif roe >= 0.12:
        score += 8

    if roic is not None:
        if roic >= 20:
            score += 15
        elif roic >= 12:
            score += 8

    if revenue_growth >= 0.15:
        score += 15
    elif revenue_growth >= 0.08:
        score += 8

    gross = safe_float(info.get("grossMargins"), 0)
    if gross >= 0.45:
        score += 12
    elif gross >= 0.30:
        score += 6

    op = safe_float(info.get("operatingMargins"), 0)
    if op >= 0.20:
        score += 10
    elif op >= 0.10:
        score += 5

    if fcf_margin is not None:
        if fcf_margin >= 0.15:
            score += 8
        elif fcf_margin >= 0.08:
            score += 4

    if current_ratio is not None and current_ratio >= 1.5:
        score += 5

    return min(score, 100)


def calculate_fair_value(info, current_price, forward_eps, eps_cagr, sector):
    growth = eps_cagr if eps_cagr is not None else 0.08
    growth = min(max(growth, -0.20), EPS_GROWTH_CAP)

    forward_pe = safe_float(info.get("forwardPE"), 0.0)
    peg = None
    if forward_pe > 0 and growth > 0:
        peg = round(forward_pe / (growth * 100.0), 2)

    if not forward_eps or forward_eps <= 0 or not current_price or current_price <= 0:
        return {
            "Target_PE": 0.0, "Fair_Value_Base": 0.0,
            "Upside_Base_%": 0.0, "Upside_Raw_%": 0.0,
            "PEG": peg, "Growth_Used_%": round(growth * 100, 1)
        }

    eps_future = forward_eps * ((1 + growth) ** SCENARIO_HORIZON_YEARS)
    sector_pe = SECTOR_TARGET_PE.get(sector, DEFAULT_TARGET_PE)
    pe_anchor = forward_pe if forward_pe > 0 else sector_pe
    target_pe = max(min((sector_pe * 0.6 + pe_anchor * 0.4), 35.0), 8.0)
    discount_factor = (1.0 + DISCOUNT_RATE) ** SCENARIO_HORIZON_YEARS
    fair_value = (eps_future * target_pe) / discount_factor
    upside_raw = ((fair_value / current_price) - 1.0) * 100.0
    upside = upside_raw
    if UPSIDE_CAP_PCT is not None:
        upside = min(upside, UPSIDE_CAP_PCT)

    return {
        "Target_PE": round(target_pe, 1),
        "Fair_Value_Base": round(fair_value, 2),
        "Upside_Base_%": round(upside, 1),
        "Upside_Raw_%": round(upside_raw, 1),
        "PEG": peg,
        "Growth_Used_%": round(growth * 100, 1)
    }


def calculate_quality_score(profit_years, fcf_years, moat_score,
                            equity_ok, roic, earnings_quality,
                            current_ratio, roe_pct, margin_pct):
    profit_component = (min(profit_years, REQUIRED_PROFIT_YEARS) / REQUIRED_PROFIT_YEARS) * 20
    fcf_component = (min(fcf_years, FCF_MIN_YEARS) / FCF_MIN_YEARS) * 15
    equity_component = 10 if equity_ok else 0
    moat_component = (min(moat_score, 100) / 100.0) * 25

    roic_component = 0
    if roic is not None:
        if roic >= 20:
            roic_component = 12
        elif roic >= 12:
            roic_component = 8
        elif roic >= 8:
            roic_component = 4

    eq_component = 0
    if earnings_quality is not None:
        if earnings_quality >= 1.0:
            eq_component = 10
        elif earnings_quality >= 0.8:
            eq_component = 7
        elif earnings_quality >= 0.6:
            eq_component = 3

    cr_component = 0
    if current_ratio is not None:
        if current_ratio >= 2.0:
            cr_component = 4
        elif current_ratio >= 1.5:
            cr_component = 3
        elif current_ratio >= 1.0:
            cr_component = 1

    roe_component = 0
    if roe_pct >= 25:
        roe_component = 2
    elif roe_pct >= 15:
        roe_component = 1

    score = (
        profit_component + fcf_component + equity_component + moat_component
        + roic_component + eq_component + cr_component + roe_component
    )
    return round(min(score, 100), 1)


def calculate_valuation_score(upside, peg, forward_pe):
    score = 0

    if upside >= 100:
        score += 50
    elif upside >= 50:
        score += 40
    elif upside >= 25:
        score += 30
    elif upside >= 10:
        score += 20
    elif upside >= 0:
        score += 10
    elif upside >= -10:
        score += 5

    if peg is not None:
        if 0 < peg <= 0.75:
            score += 30
        elif peg <= 1.0:
            score += 24
        elif peg <= 1.5:
            score += 18
        elif peg <= 2.0:
            score += 12
        elif peg <= 3.0:
            score += 6

    if 0 < forward_pe < 15:
        score += 20
    elif forward_pe < 20:
        score += 15
    elif forward_pe < 25:
        score += 10
    elif forward_pe < 30:
        score += 5

    return round(min(score, 100), 1)


def calculate_fadi_score(quality_score, valuation_score):
    score = quality_score * QUALITY_WEIGHT + valuation_score * VALUATION_WEIGHT
    return round(min(score, 100), 1)


# ==========================================
# AKTIE ANALYSIEREN, REPORT & MESSENGER
# ==========================================

def analyze_ticker(ticker):
    try:
        ticker_obj = yf.Ticker(ticker)
        info = yf_get_info(ticker_obj)
        if not info:
            return None, "keine Info"

        current_price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        market_cap = safe_float(info.get("marketCap"))
        if not current_price:
            return None, "kein Kurs"
        if not market_cap or market_cap < MIN_MARKET_CAP:
            return None, "Marktkapitalisierung zu klein"

        sector = normalize_sector(info.get("sector", ""))
        eps_cagr = historical_eps_cagr(ticker_obj, info, years=4)

        balance_ok, equity_value, dte_pct, current_ratio = check_balance_sheet(ticker_obj, info, sector)
        if not balance_ok:
            return None, "Bilanz hard-fail (extrem)"

        profit_ok, profit_years, revenue_history, eps_growth_pct = check_profitability(ticker_obj, info, eps_cagr)
        if USE_PROFIT_FILTER and not profit_ok:
            return None, "Profitabilität fail"

        fcf_ok, fcf_years = check_fcf(ticker_obj, info, sector)
        if USE_FCF_FILTER and not fcf_ok:
            return None, "FCF fail"

        earnings_quality = check_earnings_quality(ticker_obj, sector)
        if USE_EARNINGS_QUALITY_FILTER and earnings_quality is not None:
            if earnings_quality < MIN_OCF_TO_NI:
                return None, f"Earnings Quality fail ({earnings_quality})"

        roic = calculate_roic(ticker_obj, sector)
        fcf_margin = calculate_fcf_margin(ticker_obj, info)

        revenue_growth = safe_float(info.get("revenueGrowth"), 0.0)
        net_margin = safe_float(info.get("profitMargins"), 0.0)
        roe = safe_float(info.get("returnOnEquity"), 0.0)
        forward_pe = safe_float(info.get("forwardPE"), 0.0)
        forward_eps = safe_float(info.get("forwardEps"))

        moat_score = calculate_moat_score(
            info, revenue_growth, net_margin, roe, roic, fcf_margin, current_ratio
        )
        moat_cat = moat_category(moat_score)

        valuation = calculate_fair_value(
            info, current_price, forward_eps, eps_cagr, sector
        )

        if MAX_PEG_FILTER is not None and valuation["PEG"] is not None:
            if valuation["PEG"] > MAX_PEG_FILTER:
                return None, f"PEG zu hoch ({valuation['PEG']})"

        equity_trend_ok = growth_trend_ok(
            row_value(yf_get(ticker_obj, "balance_sheet"), ["Stockholders Equity", "Total Stockholder Equity", "Total Equity"]).tail(EQUITY_MIN_YEARS).values,
            MIN_PROFIT_TREND_RATIO
        ) if not USE_EQUITY_TREND_FILTER else True

        margin_pct = round(net_margin * 100.0, 1)
        roe_pct = round(roe * 100.0, 1)

        quality_score = calculate_quality_score(
            profit_years, fcf_years, moat_score,
            equity_trend_ok, roic, earnings_quality,
            current_ratio, roe_pct, margin_pct
        )
        valuation_score = calculate_valuation_score(
            valuation["Upside_Base_%"], valuation["PEG"], forward_pe
        )
        fadi_score = calculate_fadi_score(quality_score, valuation_score)
        rating = get_fadi_rating(fadi_score, valuation["Upside_Base_%"], valuation["PEG"])

        row = {
            "Ticker": ticker,
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Sector": sector,
            "Price": round(current_price, 2),
            "MarketCap_B": round(market_cap / 1e9, 2),
            "Fadi_Rating": rating,
            "Fadi_Score": fadi_score,
            "Quality_Score": quality_score,
            "Valuation_Score": valuation_score,
            "RevenueGrowth_%": round(revenue_growth * 100.0, 1),
            "EPS_CAGR_%": round(eps_growth_pct, 1),
            "NetMargin_%": margin_pct,
            "ROE_%": roe_pct,
            "ROIC_%": roic,
            "CurrentRatio": current_ratio,
            "OCF_to_NI": earnings_quality,
            "Forward_PE": round(forward_pe, 1) if forward_pe else None,
            "PEG": valuation["PEG"],
            "Equity_B": round(equity_value / 1e9, 2),
            "Fair_Value_Base": valuation["Fair_Value_Base"],
            "Target_PE": valuation["Target_PE"],
            "Upside_Base_%": valuation["Upside_Base_%"],
            "Upside_Raw_%": valuation["Upside_Raw_%"],
            "Profit_Positive_Years": profit_years,
            "FCF_Positive_Years": fcf_years,
            "Moat_Score": moat_score,
            "Moat_Category": moat_cat,
        }
        for col in REV_COLUMNS:
            row[col] = revenue_history.get(col)

        return row, None
    except Exception as exc:
        log.debug(f"{ticker} unerwarteter Fehler: {exc}")
        return None, f"Fehler: {type(exc).__name__}"


def select_top10(df):
    if df.empty:
        return df
    filtered = df[df["Upside_Base_%"] >= MIN_UPSIDE_FOR_TOP10].sort_values(
        by=["Fadi_Score", "Quality_Score", "Upside_Base_%"],
        ascending=[False, False, False]
    )
    sector_counts = Counter()
    selected = []
    for _, r in filtered.iterrows():
        sec = r.get("Sector", "Unknown")
        if sector_counts[sec] >= MAX_PER_SECTOR_TOP10:
            continue
        sector_counts[sec] += 1
        selected.append(r)
        if len(selected) >= TOP10_SIZE:
            break
    return pd.DataFrame(selected)


def format_messenger_summary(df, top10, total_tickers, fg_score, fg_rating):
    """Kompakte, gut lesbare Ausgabe für Telegram und WhatsApp."""
    fg_text = f"{fg_score} ({fg_rating})" if fg_score is not None else "N/A"
    lines = [
        f"Fadi Screener v3.3 | {TODAY}",
        f"Treffer: {len(df)}/{total_tickers} | F&G: {fg_text}",
        "",
        "TOP 10",
    ]

    if top10.empty:
        lines.append("Keine Treffer.")
    else:
        for idx, (_, r) in enumerate(top10.iterrows(), start=1):
            upside = r["Upside_Base_%"]
            sign = "+" if upside > 0 else ""
            lines.append(
                f"{idx}. {r['Ticker']} | Score {r['Fadi_Score']} (Q{r['Quality_Score']}/V{r['Valuation_Score']}) | "
                f"${r['Price']} -> ${r['Fair_Value_Base']} ({sign}{upside}%)"
            )
            lines.append(f"   Rev ($B): {format_revenue_short(r)}")

    if rejection_counter:
        grouped = Counter()
        for reason, count in rejection_counter.items():
            base_reason = reason.split(" (")[0]
            grouped[base_reason] += count
        top_reasons = ", ".join(f"{k}: {v}" for k, v in grouped.most_common(4))
        lines.append("")
        lines.append(f"Filter: {top_reasons}")

    return "\n".join(lines)


def send_telegram(text):
    if not ENABLE_TELEGRAM:
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.info("Telegram nicht konfiguriert – übersprungen.")
        return
    try:
        res = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": truncate_msg(text)},
            timeout=15
        )
        if res.status_code != 200:
            log.warning(f"Telegram Fehler: {res.status_code} {res.text}")
    except requests.RequestException as exc:
        log.warning(f"Telegram Request fehlgeschlagen: {exc}")


def send_whatsapp(text):
    if not ENABLE_WHATSAPP:
        return
    url = os.getenv("WHATSAPP_WEBHOOK_URL")
    if not url:
        log.info("WhatsApp nicht konfiguriert – übersprungen.")
        return
    try:
        res = requests.post(url, json={"message": truncate_msg(text)}, timeout=15)
        if res.status_code >= 300:
            log.warning(f"WhatsApp Fehler: {res.status_code} {res.text}")
    except requests.RequestException as exc:
        log.warning(f"WhatsApp Request fehlgeschlagen: {exc}")


def main():
    log.info(f"Starte DeepSeek Fadi Screener v3.3 für {TODAY}")
    fg_score, fg_rating = get_fear_and_greed_index()
    log.info(f"CNN Fear & Greed Index: {fg_score} ({fg_rating})")

    tickers = fetch_combined_tickers()
    log.info(f"Gesamtanzahl Ticker: {len(tickers)}")
    if not tickers:
        log.error("Keine Ticker geladen – Abbruch.")
        return

    results = []
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        log.info(f"Verarbeite Batch {i // BATCH_SIZE + 1} ({len(batch)} Ticker)...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(analyze_ticker, t): t for t in batch}
            for future in as_completed(futures):
                t = futures[future]
                row, reason = future.result()
                if row is not None:
                    results.append(row)
                else:
                    reject(t, reason or "unbekannt")
                time.sleep(REQUEST_DELAY)

    df = pd.DataFrame(results, columns=ALL_COLUMNS)
    if not df.empty:
        df = df.sort_values(by=["Fadi_Score", "Quality_Score"], ascending=[False, False])

    with csv_lock:
        df.to_csv(CSV_PATH, index=False, encoding="utf-8")

    top10 = select_top10(df)
    report_path = os.path.join(REPORTS_DIR, f"{TODAY}{REPORT_SUFFIX}")

    lines = [
        f"# DeepSeek Fadi Screener v3.3 – {TODAY}",
        f"- **Fear & Greed Index:** {fg_score} ({fg_rating})",
        f"- **Treffer gesamt:** {len(df)} / {len(tickers)} Ticker",
        f"- **CSV:** `{os.path.basename(CSV_PATH)}`",
        "",
        "## Top 10",
    ]

    if top10.empty:
        lines.append("_Keine Kandidaten für Top 10 gefunden._")
    else:
        for idx, (_, r) in enumerate(top10.iterrows(), start=1):
            lines.append(
                f"{idx}. **{r['Ticker']}** ({r['Name']}) – {r['Fadi_Rating']} | "
                f"Fadi: **{r['Fadi_Score']}** (Q: {r['Quality_Score']}, V: {r['Valuation_Score']}) | "
                f"Kurs: ${r['Price']} | Fair Value: ${r['Fair_Value_Base']} ({r['Upside_Base_%']}%) | "
                f"Rev: {format_revenue_short(r, max_years=4)}"
            )

    lines.append("")
    lines.append("## Ablehnungsgründe")
    for reason, count in rejection_counter.most_common():
        lines.append(f"- {reason}: {count}")

    report_text = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    messenger_text = format_messenger_summary(df, top10, len(tickers), fg_score, fg_rating)
    log.info(f"Report gespeichert unter: {report_path}")
    send_telegram(messenger_text)
    send_whatsapp(messenger_text)


if __name__ == "__main__":
    main()
