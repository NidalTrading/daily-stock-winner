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
REPORTS_DIR = os.path.join(SCRIPT_DIR, "reports", datetime.now().strftime("%Y-%m-%d"))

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
MIN_FORWARD_EPS_GROWTH_PCT = 3.0   # gelockert (v3.3)
MIN_PROFIT_TREND_RATIO = 0.6

# --- FCF ---
USE_FCF_FILTER = True
FCF_MIN_YEARS = 3
FCF_REQUIRE_POSITIVE_LATEST = True

# --- Bilanz: jetzt SOFT-Filter (fließen ins Scoring ein) ---
USE_EQUITY_TREND_FILTER = False   # SOFT – nur Score, kein Hard-Fail
EQUITY_MIN_YEARS = 3
MAX_DEBT_TO_EQUITY = 150.0        # gelockert
MIN_CURRENT_RATIO = 1.0           # gelockert (Soft)
SOFT_BALANCE_FILTER = True        # NEU: nur extreme Verstöße ausschließen

# --- Earnings Quality (OCF / NI) ---
USE_EARNINGS_QUALITY_FILTER = True
MIN_OCF_TO_NI = 0.8
EARNINGS_QUALITY_YEARS = 3
EXCLUDE_OCF_FOR_SECTORS = {"Financial Services", "Real Estate"}  # NEU

# --- Bewertung: 5-Jahres-Horizont ---
SCENARIO_HORIZON_YEARS = 5
DISCOUNT_RATE = 0.10              # v3.3: 8% → 10%
EPS_GROWTH_CAP = 0.15             # v3.3: 25% → 15%
MAX_PEG_FILTER = 3.0
UPSIDE_CAP_PCT = None             # v3.3: Cap entfernt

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
MAX_PER_SECTOR_TOP10 = 2          # v3.3: 4 → 2 (Diversifikation)
MIN_UPSIDE_FOR_TOP10 = 0.0

# --- Benachrichtigungen ---
ENABLE_TELEGRAM = True
ENABLE_WHATSAPP = True
MAX_MSG_LEN = 3800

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
        logging.StreamHandler()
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


def format_revenue_full(row):
    rev_cols = [c for c in row.index if str(c).startswith("Rev_")]
    if not rev_cols:
        return "N/A"
    parts = []
    for c in sorted(rev_cols):
        v = row.get(c)
        if pd.notna(v) and str(v).strip().lower() not in ("", "nan", "n/a"):
            year = c.replace("Rev_", "")
            parts.append(f"{year}: {v}")
    return " -> ".join(parts) if parts else "N/A"


def format_revenue_short(row, max_years=4):
    rev_cols = sorted([c for c in row.index if str(c).startswith("Rev_")])
    parts = []
    for c in rev_cols:
        v = row.get(c)
        if pd.notna(v) and str(v).strip().lower() not in ("", "nan", "n/a"):
            year = c.replace("Rev_", "")
            parts.append(f"{year}: {v}")
    if not parts:
        return "N/A"
    return " ➔ ".join(parts[-max_years:])


def format_rev_string(row):
    return format_revenue_short(row, max_years=4)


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
# TICKER-LISTE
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
                data = res.json().get("fear_and_greed", {})
                return round(float(data.get("score", 0)), 1), str(data.get("rating", "N/A")).replace("_", " ").title()
        except (requests.RequestException, ValueError, KeyError) as error:
            log.warning(f"Fear & Greed Index fehlgeschlagen (Versuch {attempt+1}): {error}")
    return None, "N/A"


# ==========================================
# EPS-CAGR (v3.3: zentrale, konsistente Berechnung)
# ==========================================

def historical_eps_cagr(ticker_obj, info, years=4):
    """
    v3.3: Primär aus income_stmt (4+ Jahre), Fallback Forward/Trailing EPS.
    Vermeidet Quartals-YoY-Artefakte aus info["earningsGrowth"].
    """
    # 1) Aus income_stmt
    try:
        income = yf_get(ticker_obj, "income_stmt")
        eps = row_value(income, ["Basic EPS", "Diluted EPS", "EPS"])
        if len(eps) >= 3:  # mind. 3 Datenpunkte = 2 Jahre
            vals = eps.tail(years + 1).values
            if vals[0] > 0 and vals[-1] > 0:
                n = len(vals) - 1
                cagr = (vals[-1] / vals[0]) ** (1 / n) - 1
                return min(max(cagr, -0.20), EPS_GROWTH_CAP)
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        pass

    # 2) Fallback: Forward-EPS / Trailing-EPS
    try:
        forward_eps = safe_float(info.get("forwardEps"))
        trailing_eps = safe_float(info.get("trailingEps"))
        if forward_eps and trailing_eps and trailing_eps > 0 and forward_eps > 0:
            cagr = (forward_eps / trailing_eps) ** (1 / 1.0) - 1  # 1-Jahres-Proxy
            return min(max(cagr, -0.20), EPS_GROWTH_CAP)
    except (ValueError, TypeError, ZeroDivisionError):
        pass

    return None


# ==========================================
# FADI-PRÜFUNGEN
# ==========================================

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
            revenue_history[f"Rev_{year}"] = val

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
                # v3.3-Fix: OCF - abs(Capex) statt OCF + Capex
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
    """
    v3.3: SOFT-Filter. Nur extreme Verstöße (negatives EK, D/E > 300, CR < 0.5)
    führen zum Hard-Fail. Sonst fließen die Werte ins Scoring ein.
    """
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

        # Harte Verstöße nur bei extremen Werten
        if SOFT_BALANCE_FILTER:
            if sector != "Financial Services" and dte > 300:
                return False, float(vals[-1]), dte, current_ratio
            if sector != "Financial Services" and current_ratio is not None and current_ratio < 0.5:
                return False, float(vals[-1]), dte, current_ratio
            if not growth_trend_ok(vals, 0.3):  # nur extreme Trendbrüche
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
    """v3.3: Für Financials/REITs ausgesetzt."""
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
    """v3.3: Für Financials ausgesetzt."""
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

    if net_margin >= 0.20: score += 20
    elif net_margin >= 0.12: score += 12

    if roe >= 0.20: score += 15
    elif roe >= 0.12: score += 8

    if roic is not None:
        if roic >= 20: score += 15
        elif roic >= 12: score += 8

    if revenue_growth >= 0.15: score += 15
    elif revenue_growth >= 0.08: score += 8

    gross = safe_float(info.get("grossMargins"), 0)
    if gross >= 0.45: score += 12
    elif gross >= 0.30: score += 6

    op = safe_float(info.get("operatingMargins"), 0)
    if op >= 0.20: score += 10
    elif op >= 0.10: score += 5

    if fcf_margin is not None:
        if fcf_margin >= 0.15: score += 8
        elif fcf_margin >= 0.08: score += 4

    if current_ratio is not None and current_ratio >= 1.5:
        score += 5

    return min(score, 100)


def calculate_fair_value(info, current_price, forward_eps, eps_cagr, sector):
    """
    v3.3: Nutzt historische EPS-CAGR statt Quartals-YoY.
    Growth-Cap 15%, Diskont 10%, kein Upside-Cap.
    """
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
    """v3.3: Quality-Score (0-100) – reine Qualität, keine Bewertung."""
    profit_component = (min(profit_years, REQUIRED_PROFIT_YEARS) / REQUIRED_PROFIT_YEARS) * 20
    fcf_component = (min(fcf_years, FCF_MIN_YEARS) / FCF_MIN_YEARS) * 15
    equity_component = 10 if equity_ok else 0
    moat_component = (min(moat_score, 100) / 100.0) * 25

    roic_component = 0
    if roic is not None:
        if roic >= 20: roic_component = 12
        elif roic >= 12: roic_component = 8
        elif roic >= 8: roic_component = 4

    eq_component = 0
    if earnings_quality is not None:
        if earnings_quality >= 1.0: eq_component = 10
        elif earnings_quality >= 0.8: eq_component = 7
        elif earnings_quality >= 0.6: eq_component = 3

    cr_component = 0
    if current_ratio is not None:
        if current_ratio >= 2.0: cr_component = 4
        elif current_ratio >= 1.5: cr_component = 3
        elif current_ratio >= 1.0: cr_component = 1

    roe_component = 0
    if roe_pct >= 25: roe_component = 2
    elif roe_pct >= 15: roe_component = 1

    score = (
        profit_component + fcf_component + equity_component + moat_component
        + roic_component + eq_component + cr_component + roe_component
    )
    return round(min(score, 100), 1)


def calculate_valuation_score(upside, peg, forward_pe):
    """v3.3: Valuation-Score (0-100) – reine Bewertung."""
    score = 0

    # Upside (0-50 Punkte)
    if upside >= 100: score += 50
    elif upside >= 50: score += 40
    elif upside >= 25: score += 30
    elif upside >= 10: score += 20
    elif upside >= 0: score += 10
    elif upside >= -10: score += 5

    # PEG (0-30 Punkte)
    if peg is not None:
        if 0 < peg <= 0.75: score += 30
        elif peg <= 1.0: score += 24
        elif peg <= 1.5: score += 18
        elif peg <= 2.0: score += 12
        elif peg <= 3.0: score += 6

    # Forward P/E (0-20 Punkte)
    if 0 < forward_pe < 15: score += 20
    elif forward_pe < 20: score += 15
    elif forward_pe < 25: score += 10
    elif forward_pe < 30: score += 5

    return round(min(score, 100), 1)


def calculate_fadi_score(quality_score, valuation_score):
    """v3.3: 70% Quality + 30% Valuation."""
    score = quality_score * QUALITY_WEIGHT + valuation_score * VALUATION_WEIGHT
    return round(min(score, 100), 1)


# ==========================================
# AKTIE ANALYSIEREN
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

        # 1) EPS-CAGR früh berechnen (wird in Profitability + Fair Value genutzt)
        eps_cagr = historical_eps_cagr(ticker_obj, info, years=4)

        # 2) Bilanz (Soft-Filter)
        balance_ok, equity_value, dte_pct, current_ratio = check_balance_sheet(ticker_obj, info, sector)
        if not balance_ok:
            return None, "Bilanz hard-fail (extrem)"

        # 3) Profitabilität
        profit_ok, profit_years, revenue_history, eps_growth_pct = check_profitability(ticker_obj, info, eps_cagr)
        if USE_PROFIT_FILTER and not profit_ok:
            return None, "Profitabilität fail"

        # 4) FCF
        fcf_ok, fcf_years = check_fcf(ticker_obj, info, sector)
        if USE_FCF_FILTER and not fcf_ok:
            return None, "FCF fail"

        # 5) Earnings Quality (nicht für Financials/REITs)
        earnings_quality = check_earnings_quality(ticker_obj, sector)
        if USE_EARNINGS_QUALITY_FILTER and earnings_quality is not None:
            if earnings_quality < MIN_OCF_TO_NI:
                return None, f"Earnings Quality fail ({earnings_quality})"

        # 6) ROIC (nicht für Financials)
        roic = calculate_roic(ticker_obj, sector)
        fcf_margin = calculate_fcf_margin(ticker_obj, info)

        revenue_growth = safe_float(info.get("revenueGrowth"), 0)
        net_margin = safe_float(info.get("profitMargins"), 0)
        roe = safe_float(info.get("returnOnEquity"), 0)
        forward_pe = safe_float(info.get("forwardPE"), 0)
        forward_eps = safe_float(info.get("forwardEps"))

        moat_score = calculate_moat_score(
            info, revenue_growth, net_margin, roe, roic, fcf_margin, current_ratio
        )
        moat_cat = moat_category(moat_score)

        # 7) Fair Value mit EPS-CAGR
        valuation = calculate_fair_value(
            info, current_price, forward_eps, eps_cagr, sector
        )

        if MAX_PEG_FILTER is not None and valuation["PEG"] is not None:
            if valuation["PEG"] > MAX_PEG_FILTER:
                return None, f"PEG>{MAX_PEG_FILTER}"

        # 8) Quality- und Valuation-Score getrennt
        quality_score = calculate_quality_score(
            profit_years=profit_years,
            fcf_years=fcf_years,
            moat_score=moat_score,
            equity_ok=balance_ok,
            roic=roic,
            earnings_quality=earnings_quality,
            current_ratio=current_ratio,
            roe_pct=roe * 100,
            margin_pct=net_margin * 100,
        )
        valuation_score = calculate_valuation_score(
            upside=valuation["Upside_Base_%"],
            peg=valuation["PEG"],
            forward_pe=forward_pe,
        )
        fadi_score = calculate_fadi_score(quality_score, valuation_score)
        rating = get_fadi_rating(fadi_score, valuation["Upside_Base_%"], valuation["PEG"])

        result = {
            "Ticker": ticker,
            "Name": info.get("shortName", ticker),
            "Sector": sector,
            "Price": round(current_price, 2),
            "MarketCap_B": round(market_cap / 1e9, 2),
            "Fadi_Rating": rating,
            "Fadi_Score": fadi_score,
            "Quality_Score": quality_score,
            "Valuation_Score": valuation_score,
            "RevenueGrowth_%": round(revenue_growth * 100, 2),
            "EPS_CAGR_%": round((eps_cagr or 0) * 100, 2),
            "NetMargin_%": round(net_margin * 100, 2),
            "ROE_%": round(roe * 100, 1),
            "ROIC_%": roic if roic is not None else None,
            "CurrentRatio": current_ratio,
            "OCF_to_NI": earnings_quality,
            "Forward_PE": round(forward_pe, 1),
            "PEG": valuation["PEG"],
            "Equity_B": round(equity_value / 1e9, 2) if equity_value else None,
            "Fair_Value_Base": valuation["Fair_Value_Base"],
            "Target_PE": valuation["Target_PE"],
            "Upside_Base_%": valuation["Upside_Base_%"],
            "Upside_Raw_%": valuation["Upside_Raw_%"],
            "Profit_Positive_Years": profit_years,
            "FCF_Positive_Years": fcf_years,
            "Moat_Score": moat_score,
            "Moat_Category": moat_cat
        }
        for key, value in revenue_history.items():
            result[key] = f"${value / 1e9:.2f}B" if value else "N/A"
        return result, "OK"
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as error:
        return None, f"Fehler: {error}"


def process_batch(batch):
    results = []
    for ticker in batch:
        time.sleep(REQUEST_DELAY)
        result, status = analyze_ticker(ticker)
        if result:
            for column in ALL_COLUMNS:
                result.setdefault(column, None)
            results.append({column: result.get(column) for column in ALL_COLUMNS})
        else:
            reject(ticker, status)

    if results:
        df = pd.DataFrame(results, columns=ALL_COLUMNS)
        with csv_lock:
            header_needed = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0
            df.to_csv(CSV_PATH, mode="a", header=header_needed, index=False, encoding="utf-8-sig")
    return len(results)


# ==========================================
# TOP 10 & AUSGABE
# ==========================================

def select_top10(df):
    selected = []
    sector_count = {}
    df = df.sort_values(by="Fadi_Score", ascending=False)
    for _, row in df.iterrows():
        upside = safe_float(row.get("Upside_Base_%"), -999)
        if upside < MIN_UPSIDE_FOR_TOP10:
            continue
        sector = row.get("Sector", "Unknown")
        if sector_count.get(sector, 0) >= MAX_PER_SECTOR_TOP10:
            continue
        selected.append(row)
        sector_count[sector] = sector_count.get(sector, 0) + 1
        if len(selected) >= TOP10_SIZE:
            break
    return pd.DataFrame(selected)


def print_top10(top10, fg_score=None, fg_rating="N/A"):
    print("\n" + "=" * 70)
    print(f"🏆 TOP {len(top10)} AKTIEN (Fadi v3.3 – Quality 70% / Valuation 30%) 🏆")
    if fg_score is not None:
        print(f"🌐 F&G: {fg_score} ({fg_rating})")
    print("=" * 70 + "\n")

    for i, (_, row) in enumerate(top10.iterrows(), start=1):
        ticker = row["Ticker"]
        rating = row["Fadi_Rating"]
        score = safe_float(row["Fadi_Score"], 0)
        q_score = safe_float(row.get("Quality_Score"), 0)
        v_score = safe_float(row.get("Valuation_Score"), 0)
        sector = row["Sector"]
        upside = safe_float(row["Upside_Base_%"], 0)
        upside_raw = safe_float(row.get("Upside_Raw_%"), upside)
        peg = safe_float(row["PEG"])
        moat = row.get("Moat_Category", "N/A")
        moat_score = safe_float(row.get("Moat_Score"), 0)
        revenue = format_revenue_short(row, max_years=4)

        peg_display = f"{peg:.2f}" if peg is not None else "N/A"
        upside_display = f"{upside:.0f}% (roh {upside_raw:.0f}%)" if upside_raw != upside else f"{upside:.0f}%"

        print(f"{i}. {ticker} ({rating}) | Score {score:.0f} = Q {q_score:.0f}×0.7 + V {v_score:.0f}×0.3")
        print(f"• {sector} | Upside: {upside_display} | Moat: {moat} ({int(moat_score)})")
        print(f"• PEG: {peg_display} | Umsätze: {revenue}...")
        print()

    print("=" * 70)


def create_fadi_report(row):
    ticker = row["Ticker"]

    def fmt(val, suffix=""):
        if val is None or pd.isna(val):
            return "N/A"
        return f"{val}{suffix}"

    report = f"""# {ticker} – Fadi-Analyse ({TODAY}) [DeepSeek v3.3]

**Fadi Rating:** {row['Fadi_Rating']}  
**Fadi Score:** {row['Fadi_Score']} / 100  
**Quality Score:** {row['Quality_Score']} / 100 (70 %)  
**Valuation Score:** {row['Valuation_Score']} / 100 (30 %)  
**Sektor:** {row['Sector']}  
**Moat:** {row['Moat_Category']} ({int(row['Moat_Score'])}/100)

> ⚠️ **Fadi-Prinzip:** Teste diese Strategie zuerst 3–6 Monate im Paper-Trading-Account. Empfohlene Haltedauer: **5+ Jahre**.

## Profitabilität (5 Jahre)

- **Positive Gewinnjahre:** {int(row['Profit_Positive_Years'])} von 5 (Fadi: ≥4)
- **Umsatzwachstum TTM:** {row['RevenueGrowth_%']:.1f}%
- **EPS-CAGR (hist.):** {fmt(row.get('EPS_CAGR_%'), '%')} (v3.3: 4-Jahres-CAGR)
- **Nettomarge:** {row['NetMargin_%']:.1f}%
- **ROE:** {row['ROE_%']:.1f}%
- **ROIC:** {fmt(row.get('ROIC_%'), '%')} (nicht für Financials)
- **Earnings Quality (OCF/NI):** {fmt(row.get('OCF_to_NI'))} (nicht für Financials/REITs)

## Bilanz und Cashflow

- **Eigenkapital:** ${row['Equity_B']} Mrd.
- **Current Ratio:** {fmt(row.get('CurrentRatio'))}
- **Positive FCF-Jahre:** {int(row['FCF_Positive_Years'])} (Fadi: ≥3)

## Moat

- **Kategorie:** {row['Moat_Category']}
- **Score:** {int(row['Moat_Score'])}/100

## Bewertung (5-Jahres-Horizont, Diskont 10 %)

- **Kurs:** ${row['Price']:.2f}
- **Forward P/E:** {row['Forward_PE']:.1f}
- **PEG:** {row['PEG'] if pd.notna(row['PEG']) else 'N/A'}
- **Fair Value:** ${row['Fair_Value_Base']:.2f}
- **Upside (Basis):** {row['Upside_Base_%']:.1f}%
- **Upside (roh):** {row.get('Upside_Raw_%', row['Upside_Base_%']):.1f}%

## Umsatzhistorie

- {format_revenue_full(row).replace(' -> ', chr(10) + '- ')}

*Keine Anlageberatung.*
"""
    path = os.path.join(REPORTS_DIR, f"{ticker}{REPORT_SUFFIX}")
    with open(path, "w", encoding="utf-8") as file:
        file.write(report)
    return path


# ==========================================
# BENACHRICHTIGUNGEN
# ==========================================

def build_telegram_message(top10, fg_score, fg_rating):
    lines = [
        f"🏆 *DEEPSEEK FADI TOP {len(top10)}* ({TODAY}) [v3.3]",
        f"🌐 F&G: {fg_score} ({fg_rating})",
        "",
    ]
    for i, (_, row) in enumerate(top10.iterrows(), start=1):
        ticker = row["Ticker"]
        rating = row["Fadi_Rating"]
        score = safe_float(row["Fadi_Score"], 0)
        q_score = safe_float(row.get("Quality_Score"), 0)
        v_score = safe_float(row.get("Valuation_Score"), 0)
        sector = row["Sector"]
        upside = safe_float(row["Upside_Base_%"], 0)
        upside_raw = safe_float(row.get("Upside_Raw_%"), upside)
        peg = safe_float(row["PEG"])
        moat = row.get("Moat_Category", "N/A")
        rev = format_rev_string(row)
        peg_str = f"{peg:.2f}" if peg is not None else "N/A"
        upside_str = f"{upside:.0f}% (roh {upside_raw:.0f}%)" if upside_raw != upside else f"{upside:.0f}%"

        lines.append(f"{i}. *{ticker}* ({rating}) – Score {score:.0f} [Q{q_score:.0f}/V{v_score:.0f}]")
        lines.append(f"   • {sector} | Upside {upside_str} | Moat {moat}")
        lines.append(f"   • PEG: {peg_str}")
        lines.append(f"   • Umsätze: {rev}")
        lines.append("")
    lines.append("_Keine Anlageberatung._")
    return truncate_msg("\n".join(lines))


def build_whatsapp_message(top10, fg_score, fg_rating):
    lines = [
        f"🏆 DEEPSEEK FADI TOP {len(top10)} ({TODAY}) [v3.3]",
        f"🌐 F&G: {fg_score} ({fg_rating})",
        "",
    ]
    for i, (_, row) in enumerate(top10.iterrows(), start=1):
        ticker = row["Ticker"]
        rating = row["Fadi_Rating"]
        score = safe_float(row["Fadi_Score"], 0)
        q_score = safe_float(row.get("Quality_Score"), 0)
        v_score = safe_float(row.get("Valuation_Score"), 0)
        sector = row["Sector"]
        upside = safe_float(row["Upside_Base_%"], 0)
        upside_raw = safe_float(row.get("Upside_Raw_%"), upside)
        peg = safe_float(row["PEG"])
        moat = row.get("Moat_Category", "N/A")
        rev = format_rev_string(row)
        peg_str = f"{peg:.2f}" if peg is not None else "N/A"
        upside_str = f"{upside:.0f}% (roh {upside_raw:.0f}%)" if upside_raw != upside else f"{upside:.0f}%"

        lines.append(f"{i}. {ticker} ({rating}) – Score {score:.0f} [Q{q_score:.0f}/V{v_score:.0f}]")
        lines.append(f"   • {sector} | Upside {upside_str} | Moat {moat}")
        lines.append(f"   • PEG: {peg_str}")
        lines.append(f"   • Umsätze: {rev}")
        lines.append("")
    lines.append("Keine Anlageberatung.")
    return truncate_msg("\n".join(lines))


def send_telegram(msg, retries=2):
    if not ENABLE_TELEGRAM:
        return False
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.info("Telegram: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID nicht gesetzt – übersprungen.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg, "parse_mode": "Markdown", "disable_web_page_preview": True}
    for attempt in range(retries + 1):
        try:
            res = requests.post(url, json=payload, timeout=15)
            if res.status_code == 200:
                log.info("Telegram: Nachricht gesendet.")
                return True
            log.warning(f"Telegram Fehler {res.status_code}: {res.text[:200]} (Versuch {attempt+1}/{retries+1})")
        except requests.RequestException as error:
            log.warning(f"Telegram Exception (Versuch {attempt+1}/{retries+1}): {error}")
        time.sleep(1.5 ** attempt)
    return False


def send_whatsapp(msg, retries=2):
    if not ENABLE_WHATSAPP:
        return False
    phone = os.getenv("WHATSAPP_PHONE")
    apikey = os.getenv("WHATSAPP_API_KEY")
    if not phone or not apikey:
        log.info("WhatsApp: WHATSAPP_PHONE / WHATSAPP_API_KEY nicht gesetzt – übersprungen.")
        return False

    url = "https://api.callmebot.com/whatsapp.php"
    params = {"phone": phone, "text": msg, "apikey": apikey}
    for attempt in range(retries + 1):
        try:
            res = requests.get(url, params=params, timeout=15)
            if res.status_code == 200:
                log.info("WhatsApp: Nachricht gesendet.")
                return True
            log.warning(f"WhatsApp Fehler {res.status_code}: {res.text[:200]} (Versuch {attempt+1}/{retries+1})")
        except requests.RequestException as error:
            log.warning(f"WhatsApp Exception (Versuch {attempt+1}/{retries+1}): {error}")
        time.sleep(1.5 ** attempt)
    return False


def send_notifications(top10, fg_score, fg_rating):
    if top10 is None or top10.empty:
        return
    send_telegram(build_telegram_message(top10, fg_score, fg_rating))
    send_whatsapp(build_whatsapp_message(top10, fg_score, fg_rating))


# ==========================================
# AUSWERTUNG
# ==========================================

def evaluate_and_report():
    if not os.path.exists(CSV_PATH):
        log.warning("Keine Ergebnis-CSV gefunden.")
        return

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        log.warning("Keine Aktie hat alle Fadi-Filter bestanden.")
        return

    df = df.sort_values(by="Fadi_Score", ascending=False)
    log.info(f"{len(df)} Aktien haben alle Fadi-Filter bestanden.")

    if rejection_counter:
        log.info("Ablehnungsgründe:")
        for reason, count in rejection_counter.most_common():
            log.info(f"  - {reason}: {count}")

    top10 = select_top10(df)
    if top10.empty:
        log.warning("Keine Aktien erfüllen die Top-10-Kriterien.")
        return

    report_paths = [create_fadi_report(row) for _, row in top10.iterrows()]
    fg_score, fg_rating = get_fear_and_greed_index()
    print_top10(top10, fg_score, fg_rating)

    print(f"CSV: {CSV_PATH}")
    print(f"Reports: {REPORTS_DIR}")
    print("=" * 70)

    send_notifications(top10, fg_score, fg_rating)
    log.info(f"{len(report_paths)} Fadi-Reports erstellt: {REPORTS_DIR}")


# ==========================================
# MAIN (v3.3: vollständig + executor.shutdown)
# ==========================================

def main():
    log.info("Lade Ticker...")
    tickers = fetch_combined_tickers()

    if not tickers:
        log.error("Keine Ticker geladen. Abbruch.")
        return

    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)

    log.info(f"Analysiere {len(tickers)} Ticker mit Fadi-Filtern v3.3...")

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]

    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    try:
        futures = [executor.submit(process_batch, b) for b in batches]
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                passed = future.result()
                log.info(f"Fortschritt: {index}/{len(batches)} | Bestanden im Batch: {passed}")
            except Exception as error:
                log.error(f"Batch-Fehler: {error}")
    finally:
        executor.shutdown(wait=True)

    log.info("Erstelle Fadi-Reports und Top-10-Ausgabe...")
    evaluate_and_report()
    log.info("Fertig!")


if __name__ == "__main__":
    main()
