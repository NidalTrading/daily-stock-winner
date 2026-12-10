# -*- coding: utf-8 -*-
"""
Fadi Ranking v10.2 – Entscheidungsanalyse nach Fadi-Kriterien
9 Kriterien (inkl. Qussai-Methode: Sektor-KGV * Forward EPS), gleichgewichtet.
Bewertet ALLE Ticker (kein Filter) und rankt sie nach gewichtetem Score.
Inkl. Telegram & WhatsApp Benachrichtigung.
"""
import os, sys, time, logging, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache

import pandas as pd
import requests
import yfinance as yf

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
CSV_PATH = os.path.join(RESULTS_DIR, f"Fadi_Ranking_v102_{TODAY}.csv")
LOG_PATH = os.path.join(RESULTS_DIR, f"Fadi_Ranking_v102_{TODAY}.log")
REPORT_SUFFIX = "_fadi_ranking_v102.md"

# Messenger Konfiguration
ENABLE_TELEGRAM = True
ENABLE_WHATSAPP = True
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
QUSSAI_MAX_PE = 25.0  # Konservatives Deckel-KGV
QUSSAI_MIN_PE = 10.0
QUSSAI_DISCOUNT = 0.85 # 15% Abschlag auf Sektor-KGV

# 9 Kriterien
CRITERIA = [
    "Gewinn", "Gewinntrend", "Wachstum", "Bilanz",
    "FCF", "Kapitaleffizienz", "Moat", "Bewertung", "Zielkurs_Qussai"
]

COLUMNS = (
    ["Ticker", "Name", "Sector", "Price", "MarketCap_B"]
    + [f"Score_{c}" for c in CRITERIA]
    + ["Fadi_Gesamt_Score", "Ziele_100_Prozent", "Ziele_Mindestens_80",
       "Staerkstes_Kriterium", "Schwaechstes_Kriterium"]
    + ["EPS_2028_Est", "Sektor_PE", "Fair_PE_Used", "Target_Price_Qussai", "Upside_Qussai_%",
       "PEG", "Upside_DCF_%", "ROIC_%", "ROE_%", "NetMargin_%", 
       "Fwd_EPS_Growth_%", "RevenueGrowth_%", "Hist_EPS_CAGR_%", 
       "DebtToEquity_%", "CurrentRatio", "Fair_Value_DCF"]
)

csv_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"),
              logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("fadi_ranking_v102")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
WIKI_HEADERS = {"User-Agent": "FadiRanking/10.2 (nidal.ali@gmail.com) Python-requests/2.31"}


def safe_float(value, default=None):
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


def truncate_msg(msg, max_len=MAX_MSG_LEN):
    return msg if len(msg) <= max_len else msg[: max_len - 25] + "\n\n… (gekürzt)"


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


def fetch_combined_tickers():
    return sorted(set(fetch_sp500_tickers() + fetch_nasdaq100_tickers()) - EXCLUDE_TICKERS)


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


# ============================================================
# 9 SCORE-FUNKTIONEN
# ============================================================

def score_gewinn(net_income_latest):
    if net_income_latest is None:
        return 0.0
    return 100.0 if net_income_latest > 0 else 0.0


def score_gewinntrend(ni_values):
    if not ni_values or len(ni_values) < 3:
        return 0.0
    vals = [float(v) for v in ni_values if pd.notna(v)]
    if len(vals) < 3:
        return 0.0
    positive_years = sum(1 for v in vals if v > 0)
    total_years = len(vals)
    base = (positive_years / total_years) * 50
    if growth_trend_ok(vals, 0.5):
        base += 50
    elif positive_years == total_years:
        base += 25
    return clamp(base)


def score_wachstum(fwd_eps_growth_pct, revenue_growth_pct):
    scores = []
    if fwd_eps_growth_pct is not None:
        s = clamp((fwd_eps_growth_pct - GROWTH_MIN*100) / ((GROWTH_MAX - GROWTH_MIN)*100) * 100)
        scores.append(s)
    if revenue_growth_pct is not None:
        s = clamp((revenue_growth_pct - GROWTH_MIN*100) / ((GROWTH_MAX - GROWTH_MIN)*100) * 100)
        scores.append(s)
    return sum(scores) / len(scores) if scores else 0.0


def score_bilanz(dte_pct, current_ratio, equity_rising):
    score = 0.0
    if dte_pct is not None:
        if dte_pct <= 50: score += 33
        elif dte_pct >= 200: score += 0
        else: score += clamp(33 * (200 - dte_pct) / 150)
    if current_ratio is not None:
        if current_ratio >= 1.5: score += 33
        elif current_ratio <= 0.8: score += 0
        else: score += clamp(33 * (current_ratio - 0.8) / 0.7)
    score += 34 if equity_rising else 0
    return clamp(score)


def score_fcf(fcf_values):
    if not fcf_values or len(fcf_values) < 3:
        return 0.0
    vals = [float(v) for v in fcf_values if pd.notna(v)]
    if len(vals) < 3:
        return 0.0
    positive_years = sum(1 for v in vals if v > 0)
    total_years = len(vals)
    base = (positive_years / total_years) * 50
    if growth_trend_ok(vals, 0.5):
        base += 50
    elif positive_years == total_years:
        base += 25
    return clamp(base)


def score_roic(roic_pct, roe_pct):
    scores = []
    if roic_pct is not None:
        scores.append(clamp((roic_pct - ROIC_MIN) / (ROIC_MAX - ROIC_MIN) * 100))
    if roe_pct is not None:
        scores.append(clamp((roe_pct - ROE_MIN) / (ROE_MAX - ROE_MIN) * 100))
    return sum(scores) / len(scores) if scores else 0.0


def score_moat(moat_score):
    if moat_score is None:
        return 0.0
    return clamp((moat_score / MOAT_MAX) * 100)


def score_bewertung(peg, upside_pct):
    peg_score = 0.0
    if peg is not None and peg > 0:
        if peg <= PEG_BEST: peg_score = 100.0
        elif peg >= PEG_WORST: peg_score = 0.0
        else: peg_score = clamp(100 * (PEG_WORST - peg) / (PEG_WORST - PEG_BEST))
    upside_score = 0.0
    if upside_pct is not None:
        if upside_pct >= UPSIDE_BEST: upside_score = 100.0
        elif upside_pct <= UPSIDE_WORST: upside_score = 0.0
        else: upside_score = clamp(100 * (upside_pct - UPSIDE_WORST) / (UPSIDE_BEST - UPSIDE_WORST))
    return (peg_score + upside_score) / 2


def score_qussai_kursziel(current_price, forward_eps, sector, eps_growth_pct):
    """
    Qussai-Methode: Kursziel = Zukunftsgewinn (2 Jahre) * faires Sektor-KGV
    """
    if forward_eps is None or forward_eps <= 0 or current_price is None or current_price <= 0:
        return 50.0, None, None, None, None

    # 1. Sektor-KGV ermitteln
    sector_pe = SECTOR_PE.get(sector, 18.0)

    # 2. Konservativer Abschlag (Qussai: "oft konservativer als Peer-Durchschnitt")
    fair_pe = sector_pe * QUSSAI_DISCOUNT

    # 3. Deckelung
    fair_pe = max(QUSSAI_MIN_PE, min(fair_pe, QUSSAI_MAX_PE))

    # 4. Zukunftsgewinn extrapolieren (2 Jahre)
    if eps_growth_pct is None:
        eps_growth_pct = 10.0
    safe_growth = min(eps_growth_pct, 50.0) 
    growth_factor = (1 + (safe_growth / 100.0)) ** 2
    eps_2028_est = forward_eps * growth_factor

    # 5. Kursziel berechnen
    target_price = eps_2028_est * fair_pe

    # 6. Upside berechnen
    upside_pct = ((target_price / current_price) - 1.0) * 100.0

    # 7. Score vergeben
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
# DATEN-SAMMLUNG
# ============================================================

def collect_metrics(ticker_obj, info, sector):
    m = {}
    income = yf_get(ticker_obj, "income_stmt")
    cashflow = yf_get(ticker_obj, "cashflow")
    balance = yf_get(ticker_obj, "balance_sheet")

    ni = row_value(income, ["Net Income", "Net Income Common Stockholders", "NetIncome"])
    m["ni_latest"] = safe_float(ni.iloc[-1]) if not ni.empty else None
    m["ni_values"] = ni.tail(4).values.tolist() if not ni.empty else []

    m["revenue_growth_pct"] = safe_float(info.get("revenueGrowth"), 0.0) * 100.0

    fwd_eps = safe_float(info.get("forwardEps"))
    trailing_eps = safe_float(info.get("trailingEps"))
    if fwd_eps and trailing_eps and trailing_eps > 0 and fwd_eps > 0:
        m["fwd_eps_growth_pct"] = ((fwd_eps / trailing_eps) - 1.0) * 100.0
    else:
        eg = safe_float(info.get("earningsGrowth"))
        m["fwd_eps_growth_pct"] = eg * 100.0 if eg is not None else None

    eps_series = row_value(income, ["Diluted EPS", "Basic EPS", "EPS"])
    m["eps_cagr_pct"] = None
    if len(eps_series) >= 4:
        vals = eps_series.tail(5).values
        if vals[0] > 0 and vals[-1] > 0:
            n = len(vals) - 1
            m["eps_cagr_pct"] = (((vals[-1] / vals[0]) ** (1 / n)) - 1) * 100.0
    elif len(eps_series) >= 3:
        vals = eps_series.tail(3).values
        if vals[0] > 0 and vals[-1] > 0:
            n = len(vals) - 1
            m["eps_cagr_pct"] = (((vals[-1] / vals[0]) ** (1 / n)) - 1) * 100.0

    equity = row_value(balance, ["Stockholders Equity", "Total Stockholder Equity",
                                 "Common Stock Equity", "Total Equity"])
    eq_vals = equity.tail(4).values if not equity.empty else []
    m["equity_rising"] = growth_trend_ok(eq_vals, 0.5) if len(eq_vals) >= 2 else False
    td = row_value(balance, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
    total_debt = safe_float(td.iloc[-1], 0.0) if not td.empty else 0.0
    eq_last = safe_float(equity.iloc[-1], 0.0) if not equity.empty else 0.0
    m["dte_pct"] = (total_debt / eq_last * 100.0) if eq_last > 0 else 999.0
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

    m["roe_pct"] = round(safe_float(info.get("returnOnEquity"), 0.0) * 100.0, 1)

    revenue_growth = safe_float(info.get("revenueGrowth"), 0.0)
    net_margin = safe_float(info.get("profitMargins"), 0.0)
    roe = safe_float(info.get("returnOnEquity"), 0.0)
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
    moat_score = 0
    if net_margin >= 0.20: moat_score += 20
    elif net_margin >= 0.12: moat_score += 12
    if roe >= 0.20: moat_score += 15
    elif roe >= 0.12: moat_score += 8
    if roic_val is not None:
        if roic_val >= 20: moat_score += 15
        elif roic_val >= 12: moat_score += 8
    if revenue_growth >= 0.15: moat_score += 15
    elif revenue_growth >= 0.08: moat_score += 8
    gross = safe_float(info.get("grossMargins"), 0)
    if gross >= 0.45: moat_score += 12
    elif gross >= 0.30: moat_score += 6
    op = safe_float(info.get("operatingMargins"), 0)
    if op >= 0.20: moat_score += 10
    elif op >= 0.10: moat_score += 5
    if fcf_margin is not None:
        if fcf_margin >= 0.15: moat_score += 8
        elif fcf_margin >= 0.08: moat_score += 4
    if m["current_ratio"] is not None and m["current_ratio"] >= 1.5:
        moat_score += 5
    m["moat_score"] = min(moat_score, 100)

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
            n = len(fcf_vals) - 1
            fcf_cagr = (fcf_vals[-1] / fcf_vals[0]) ** (1 / n) - 1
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


def analyze_ticker(ticker):
    try:
        ticker_obj = yf.Ticker(ticker)
        info = yf_get_info(ticker_obj)
        if not info:
            return None
        current_price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        market_cap = safe_float(info.get("marketCap"))
        if not current_price or not market_cap or market_cap < MIN_MARKET_CAP:
            return None
        sector = normalize_sector(info.get("sector", ""))
        m = collect_metrics(ticker_obj, info, sector)

        # 9 Kriterien-Scores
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
        
        # Gleichgewichtung: 9 Kriterien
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

        return {
            "Ticker": ticker,
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Sector": sector,
            "Price": round(current_price, 2),
            "MarketCap_B": round(market_cap / 1e9, 2),
            "Score_Gewinn": round(s1, 1),
            "Score_Gewinntrend": round(s2, 1),
            "Score_Wachstum": round(s3, 1),
            "Score_Bilanz": round(s4, 1),
            "Score_FCF": round(s5, 1),
            "Score_Kapitaleffizienz": round(s6, 1),
            "Score_Moat": round(s7, 1),
            "Score_Bewertung": round(s8, 1),
            "Score_Zielkurs_Qussai": round(s9, 1),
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
            "NetMargin_%": round(safe_float(info.get("profitMargins"), 0.0) * 100.0, 1),
            "Fwd_EPS_Growth_%": round(m["fwd_eps_growth_pct"], 1) if m["fwd_eps_growth_pct"] is not None else None,
            "RevenueGrowth_%": round(m["revenue_growth_pct"], 1) if m["revenue_growth_pct"] is not None else None,
            "Hist_EPS_CAGR_%": round(m["eps_cagr_pct"], 1) if m["eps_cagr_pct"] is not None else None,
            "DebtToEquity_%": round(m["dte_pct"], 1) if m["dte_pct"] < 900 else None,
            "CurrentRatio": m["current_ratio"],
            "Fair_Value_DCF": m["fair_value"],
        }
    except Exception as exc:
        log.debug(f"{ticker}: Fehler {exc}")
        return None


# ============================================================
# MESSENGER (TELEGRAM & WHATSAPP)
# ============================================================

def send_telegram(text):
    if not ENABLE_TELEGRAM:
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.info("Telegram nicht konfiguriert – übersprungen.")
        return
    try:
        res = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                            json={"chat_id": chat_id, "text": truncate_msg(text), "parse_mode": "HTML"}, 
                            timeout=15)
        if res.status_code != 200:
            log.warning(f"Telegram Fehler: {res.status_code} {res.text}")
    except requests.RequestException as exc:
        log.warning(f"Telegram Request fehlgeschlagen: {exc}")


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


def format_messenger_summary(df, top_n, total_tickers, fg_score, fg_rating):
    """Erstellt die formatierte Nachricht für Telegram/WhatsApp."""
    fg_text = f"{fg_score} ({fg_rating})" if fg_score is not None else "N/A"
    
    lines = [
        f"<b>🏆 Fadi Ranking v10.2 (Qussai) | {TODAY}</b>",
        f"Treffer: {len(df)}/{total_tickers} | F&G: {fg_text}",
        "",
        f"<b>Top {top_n} (nach Fadi-Gesamtscore)</b>",
    ]

    for idx, (_, r) in enumerate(df.head(top_n).iterrows(), start=1):
        upside = r['Upside_Qussai_%']
        sign = "+" if upside and upside > 0 else ""
        upside_str = f"{sign}{upside}%" if upside is not None else "N/A"
        ziele = int(r['Ziele_100_Prozent'])
        
        lines.append(
            f"{idx}. <b>{r['Ticker']}</b> ({r['Sector']}) | Score: <b>{r['Fadi_Gesamt_Score']}%</b> | "
            f"Ziele: {ziele}/9 | Qussai-Upside: <b>{upside_str}</b>"
        )
        lines.append(f"   Kurs: ${r['Price']} -> Qussai-Ziel: ${r['Target_Price_Qussai']}")

    lines.append("")
    lines.append(f"Details im Report: {REPORT_SUFFIX}")
    
    # Telegram mag HTML, WhatsApp nicht so sehr. Wir machen es simpel.
    # Für WhatsApp entfernen wir die HTML-Tags.
    text_telegram = "\n".join(lines)
    text_whatsapp = text_telegram.replace("<b>", "").replace("</b>", "")
    
    return text_telegram, text_whatsapp


def main():
    log.info(f"Starte Fadi Ranking v10.2 (Qussai + Messenger) für {TODAY}")
    fg_score, fg_rating = get_fear_and_greed_index()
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

    df = pd.DataFrame(results, columns=COLUMNS)
    if not df.empty:
        df = df.sort_values(by=["Fadi_Gesamt_Score", "Ziele_100_Prozent", "Ziele_Mindestens_80"],
                            ascending=[False, False, False])

    with csv_lock:
        df.to_csv(CSV_PATH, index=False, encoding="utf-8")

    report_path = os.path.join(REPORTS_DIR, f"{TODAY}{REPORT_SUFFIX}")

    if not df.empty:
        dist = df["Ziele_100_Prozent"].value_counts().sort_index(ascending=False)
        dist_lines = [f"  - **{int(k)}/9 Ziele zu 100 %:** {v} Aktien" for k, v in dist.items()]
    else:
        dist_lines = ["  - keine Daten"]

    lines = [
        f"# Fadi Ranking v10.2 (Qussai Sektor-KGV) – {TODAY}",
        f"- **Fear & Greed Index:** {fg_score} ({fg_rating})",
        f"- **Bewertete Ticker:** {len(df)} / {len(tickers)}",
        f"- **Gewichtung:** 9 Kriterien à 11,1 % (Zielkurs via Sektor-KGV)",
        "",
        "## Verteilung: Wie viele Aktien erreichen wie viele Ziele zu 100 %?",
    ] + dist_lines + [
        "",
        "## Top 20 nach Fadi-Gesamt-Score",
    ]

    if df.empty:
        lines.append("_Keine Daten._")
    else:
        for idx, (_, r) in enumerate(df.head(20).iterrows(), start=1):
            lines.append(
                f"{idx}. **{r['Ticker']}** ({r['Name']}) – {r['Sector']} | "
                f"**Gesamt: {r['Fadi_Gesamt_Score']} %** | "
                f"**{int(r['Ziele_100_Prozent'])}/9 Ziele zu 100 %** | "
                f"Qussai-Kursziel: ${r['Target_Price_Qussai']} ({r['Upside_Qussai_%']}%) | "
                f"Stärkstes: {r['Staerkstes_Kriterium']} | "
                f"Schwächstes: {r['Schwaechstes_Kriterium']}"
            )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    print("\n" + "="*70)
    print(f"FERTIG. {len(df)} Aktien bewertet.")
    if not df.empty:
        top = df.iloc[0]
        print(f"\nBESTE AKTIE: {top['Ticker']} ({top['Name']})")
        print(f"  Fadi-Gesamt-Score: {top['Fadi_Gesamt_Score']} %")
        print(f"  Ziele zu 100 %:    {int(top['Ziele_100_Prozent'])}/9")
        print(f"  Qussai-Upside:     {top['Upside_Qussai_%']} %")
        print("\nTop 10:")
        for i, (_, r) in enumerate(df.head(10).iterrows(), 1):
            print(f"  {i}. {r['Ticker']:6s} {r['Fadi_Gesamt_Score']:5.1f}%  "
                  f"({int(r['Ziele_100_Prozent'])}/9 Ziele)  |  Upside: {r['Upside_Qussai_%']}%")
    print("="*70)

    # --- MESSENGER SENDEN ---
    if not df.empty:
        log.info("Sende Messenger-Benachrichtigungen...")
        msg_tg, msg_wa = format_messenger_summary(df, 10, len(tickers), fg_score, fg_rating)
        send_telegram(msg_tg)
        send_whatsapp(msg_wa)


if __name__ == "__main__":
    main()
