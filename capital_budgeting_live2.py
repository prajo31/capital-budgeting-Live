"""
Real-Data Capital Budgeting — WACC, DCF valuation, and a project analyzer built
on live company fundamentals.

DATA SOURCES
------------
  * yfinance (default) — no API key at all, so nothing for students to set up.
    Trade-off: Yahoo can rate-limit the shared Streamlit Cloud IP if a whole
    class hammers it. The 24-hour shared cache below is the main defense — 25
    students analyzing the same company hit Yahoo once, not 25 times.
  * FMP (fallback) — needs a free key (financialmodelingprep.com), but is
    reliable from the cloud. Flip to this in the sidebar if Yahoo blocks you.

Both sources feed ONE normalized company record, so the whole UI is identical
regardless of which you pick.

WHAT THIS DOES (and can't)
--------------------------
Public data is company-level, not project-level, so this does the three things
live data genuinely supports, all on the same NPV/IRR engine:
  1. WACC        — the real discount rate, from live market data.
  2. DCF value   — the company as one "project": project its free cash flow,
                   discount at WACC, compare to the live share price.
  3. New project — a hypothetical project pre-seeded with the company's real
                   WACC and tax rate.

requirements.txt:  streamlit, pandas, numpy, yfinance, requests

NOT INVESTMENT ADVICE. A DCF is only as good as its assumptions; the app shows
every input and the raw pulled numbers so you can judge them yourself.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except Exception:  # pragma: no cover
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
    except Exception:
        def get_script_run_ctx():  # type: ignore
            return None

STABLE_BASE = "https://financialmodelingprep.com/stable"
LEGACY_BASE = "https://financialmodelingprep.com/api/v3"


# ========================================================================== #
#  SMALL HELPERS
# ========================================================================== #
def _num(x, default=np.nan) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        return v if not (isinstance(v, float) and np.isnan(v)) else default
    except (TypeError, ValueError):
        return default


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def pick(d: dict, *keys, default=None):
    if not isinstance(d, dict):
        return default
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return default


def _row(df, *cands, col: int = 0, default=np.nan) -> float:
    """Look up a value in a yfinance statement DataFrame by row label.

    Tries exact (case-insensitive) label matches first, then substring matches,
    so it survives Yahoo's occasional relabelling. ``col`` is the period index
    (0 = most recent)."""
    if df is None or getattr(df, "empty", True):
        return default
    idx = {str(i).lower().strip(): i for i in df.index}
    for c in cands:
        key = c.lower().strip()
        if key in idx:
            try:
                v = df.loc[idx[key]].iloc[col]
                return float(v) if pd.notna(v) else default
            except Exception:
                pass
    for c in cands:
        key = c.lower().strip()
        for k, orig in idx.items():
            if key in k:
                try:
                    v = df.loc[orig].iloc[col]
                    if pd.notna(v):
                        return float(v)
                except Exception:
                    continue
    return default


# ========================================================================== #
#  DATA SOURCE 1 — yfinance
# ========================================================================== #
def _fetch_yf_raw(symbol: str, tries: int = 3):
    """Network fetch via yfinance with simple retry/backoff. Returns raw pieces."""
    import yfinance as yf  # imported lazily so the module imports without it

    last_err = None
    for attempt in range(tries):
        try:
            t = yf.Ticker(symbol)
            fi = t.fast_info
            fast = {
                "price": _safe(lambda: float(fi.last_price)),
                "market_cap": _safe(lambda: float(fi.market_cap)),
                "shares": _safe(lambda: float(fi.shares)),
                "currency": _safe(lambda: fi.currency),
            }
            income = _safe(lambda: t.income_stmt)
            balance = _safe(lambda: t.balance_sheet)
            cashflow = _safe(lambda: t.cashflow)
            info = _safe(lambda: t.info, default={}) or {}

            has_statements = income is not None and not getattr(income, "empty", True)
            if not has_statements and not info and fast["price"] is None:
                raise RuntimeError("No data returned")
            return info, fast, income, balance, cashflow
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(
        f"yfinance couldn't fetch '{symbol}' after {tries} tries "
        f"(last error: {last_err}). Yahoo may be rate-limiting this app — wait a "
        f"few minutes, or switch the data source to FMP in the sidebar."
    )


def _yf_fcf_history(cf) -> pd.DataFrame:
    if cf is None or getattr(cf, "empty", True):
        return pd.DataFrame(columns=["Year", "Free Cash Flow"])
    cols = list(cf.columns)  # most recent first
    rows = []
    for i in range(len(cols) - 1, -1, -1):  # oldest -> newest
        fcf = _row(cf, "Free Cash Flow", col=i)
        if np.isnan(fcf):
            ocf = _row(cf, "Operating Cash Flow", col=i)
            capex = _row(cf, "Capital Expenditure", col=i)  # NaN default, not 0 —
            # a genuinely missing OCF or CapEx means we cannot compute FCF for this
            # period; treating a missing value as $0 would fabricate a number
            # (e.g. Apple never had $0 FCF) rather than reporting the real gap.
            if np.isnan(ocf) and np.isnan(capex):
                continue  # no usable data for this period at all — skip the row
            fcf = (0.0 if np.isnan(ocf) else ocf) + (0.0 if np.isnan(capex) else capex)
        c = cols[i]
        year = str(c.date()) if hasattr(c, "date") else str(c)
        rows.append({"Year": year, "Free Cash Flow": fcf})
    return pd.DataFrame(rows)


def normalize_yf(symbol: str, info: dict, fast: dict, income, balance, cashflow) -> dict:
    """Turn raw yfinance pieces into the shared normalized company record (pure)."""
    price = _num(fast.get("price"))
    if np.isnan(price):
        price = _num(pick(info, "currentPrice", "regularMarketPrice"))
    market_cap = _num(fast.get("market_cap"), default=_num(info.get("marketCap")))
    shares = _num(fast.get("shares"), default=_num(info.get("sharesOutstanding")))
    beta = _num(info.get("beta"), default=1.0)
    currency = fast.get("currency") or info.get("currency") or "USD"
    name = info.get("longName") or info.get("shortName") or symbol
    sector = info.get("sector") or "—"
    industry = info.get("industry") or "—"

    revenue = _row(income, "Total Revenue", "Revenue")
    operating_income = _row(income, "Operating Income", "EBIT")
    depreciation_amort = _row(cashflow, "Depreciation And Amortization", "Depreciation Amortization Depletion", default=0.0)
    interest_expense = abs(_row(income, "Interest Expense", "Interest Expense Non Operating", default=0.0))
    pretax = _row(income, "Pretax Income", "Income Before Tax")
    tax_expense = _row(income, "Tax Provision", "Income Tax Expense", default=0.0)
    net_income = _row(income, "Net Income", "Net Income Common Stockholders")

    total_debt = _row(balance, "Total Debt")
    if np.isnan(total_debt):
        std = _row(balance, "Current Debt", "Short Term Debt", default=0.0)
        ltd = _row(balance, "Long Term Debt", default=0.0)
        total_debt = (0.0 if np.isnan(std) else std) + (0.0 if np.isnan(ltd) else ltd)
    cash = _row(balance, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", default=0.0)
    net_debt = _row(balance, "Net Debt")
    if np.isnan(net_debt):
        net_debt = (0.0 if np.isnan(total_debt) else total_debt) - (0.0 if np.isnan(cash) else cash)
    equity_book = _row(balance, "Stockholders Equity", "Total Equity Gross Minority Interest")

    if np.isnan(shares) and price and market_cap and price != 0:
        shares = market_cap / price

    ocf = _row(cashflow, "Operating Cash Flow")
    capex = _row(cashflow, "Capital Expenditure")  # NaN default — see note below
    fcf = _row(cashflow, "Free Cash Flow")
    if np.isnan(fcf):
        # Only fabricate a $0 for whichever single piece is missing if the OTHER
        # piece is real; if both are missing there is no data for this period at
        # all, and reporting fcf=0 would be a fake number silently feeding the
        # DCF's starting cash flow. Leave it NaN so the UI shows "N/A" instead.
        fcf = np.nan if (np.isnan(ocf) and np.isnan(capex)) else (0.0 if np.isnan(ocf) else ocf) + (0.0 if np.isnan(capex) else capex)

    return _assemble(
        source="yfinance", symbol=symbol, name=name, sector=sector, industry=industry,
        currency=currency, price=price, beta=beta, market_cap=market_cap, shares=shares,
        total_debt=total_debt, cash=cash, net_debt=net_debt, equity_book=equity_book,
        revenue=revenue, operating_income=operating_income, net_income=net_income,
        interest_expense=interest_expense, pretax=pretax, tax_expense=tax_expense,
        ocf=ocf, capex=capex, fcf=fcf, fcf_history=_yf_fcf_history(cashflow),
        depreciation_amort=depreciation_amort,
    )


@st.cache_data(ttl=86400, show_spinner=False)  # 24h shared cache
def fetch_yf(symbol: str) -> dict:
    symbol = symbol.strip().upper()
    info, fast, income, balance, cashflow = _fetch_yf_raw(symbol)
    return normalize_yf(symbol, info, fast, income, balance, cashflow)


# ========================================================================== #
#  DATA SOURCE 2 — FMP (fallback)
# ========================================================================== #
def _fmp_get(endpoint, symbol, api_key, legacy=False, **params):
    if legacy:
        url = f"{LEGACY_BASE}/{endpoint}/{symbol}"
        query = {"apikey": api_key, **params}
    else:
        url = f"{STABLE_BASE}/{endpoint}"
        query = {"symbol": symbol, "apikey": api_key, **params}
    resp = requests.get(url, params=query, timeout=25)
    if resp.status_code in (401, 403):
        raise RuntimeError("FMP rejected the key (unauthorized). Check the API key.")
    if resp.status_code == 429:
        raise RuntimeError("FMP rate limit hit (250/day on the free plan).")
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and ("Error Message" in data or "error" in data):
        raise RuntimeError(data.get("Error Message") or data.get("error"))
    return data


def normalize_fmp(symbol, profile, income, balance, cashflow) -> dict:
    p = profile[0] if isinstance(profile, list) else profile
    inc0, bal0, cf0 = income[0], balance[0], cashflow[0]

    price = _num(pick(p, "price"))
    beta = _num(pick(p, "beta"), default=1.0)
    market_cap = _num(pick(p, "marketCap", "mktCap"))
    name = pick(p, "companyName", default=symbol)
    sector = pick(p, "sector", default="—")
    industry = pick(p, "industry", default="—")
    currency = pick(p, "currency", default="USD")

    total_debt = _num(pick(bal0, "totalDebt"))
    if np.isnan(total_debt):
        total_debt = _num(pick(bal0, "shortTermDebt"), 0.0) + _num(pick(bal0, "longTermDebt"), 0.0)
    cash = _num(pick(bal0, "cashAndShortTermInvestments", "cashAndCashEquivalents"), 0.0)
    net_debt = _num(pick(bal0, "netDebt"), default=total_debt - cash)
    equity_book = _num(pick(bal0, "totalStockholdersEquity", "totalEquity"))

    interest_expense = abs(_num(pick(inc0, "interestExpense"), 0.0))
    pretax = _num(pick(inc0, "incomeBeforeTax", "pretaxIncome"))
    tax_expense = _num(pick(inc0, "incomeTaxExpense"), 0.0)
    net_income = _num(pick(inc0, "netIncome"))
    operating_income = _num(pick(inc0, "operatingIncome"))
    depreciation_amort = _num(pick(cf0, "depreciationAndAmortization"), 0.0)
    revenue = _num(pick(inc0, "revenue"))
    shares = _num(pick(inc0, "weightedAverageShsOutDil", "weightedAverageShsOut"))
    if np.isnan(shares) and price and market_cap and price != 0:
        shares = market_cap / price

    ocf = _num(pick(cf0, "operatingCashFlow", "netCashProvidedByOperatingActivities"))
    capex = _num(pick(cf0, "capitalExpenditure"))  # NaN default, not 0 — see yfinance note above
    fcf = _num(pick(cf0, "freeCashFlow"))
    if np.isnan(fcf):
        fcf = np.nan if (np.isnan(ocf) and np.isnan(capex)) else (0.0 if np.isnan(ocf) else ocf) + (0.0 if np.isnan(capex) else capex)

    hist_rows = []
    for cf in reversed(cashflow):
        o = _num(pick(cf, "operatingCashFlow", "netCashProvidedByOperatingActivities"))
        cx = _num(pick(cf, "capitalExpenditure"))
        fc = _num(pick(cf, "freeCashFlow"))
        if np.isnan(fc):
            if np.isnan(o) and np.isnan(cx):
                continue  # no usable data for this period — skip rather than fabricate 0
            fc = (0.0 if np.isnan(o) else o) + (0.0 if np.isnan(cx) else cx)
        hist_rows.append({"Year": pick(cf, "date", "calendarYear", default=""), "Free Cash Flow": fc})

    return _assemble(
        source="FMP", symbol=symbol, name=name, sector=sector, industry=industry,
        currency=currency, price=price, beta=beta, market_cap=market_cap, shares=shares,
        total_debt=total_debt, cash=cash, net_debt=net_debt, equity_book=equity_book,
        revenue=revenue, operating_income=operating_income, net_income=net_income,
        interest_expense=interest_expense, pretax=pretax, tax_expense=tax_expense,
        ocf=ocf, capex=capex, fcf=fcf, fcf_history=pd.DataFrame(hist_rows),
        depreciation_amort=depreciation_amort,
    )


@st.cache_data(ttl=21600, show_spinner=False)  # 6h shared cache
def fetch_fmp(symbol: str, api_key: str, legacy: bool) -> dict:
    symbol = symbol.strip().upper()
    profile = _fmp_get("profile", symbol, api_key, legacy)
    income = _fmp_get("income-statement", symbol, api_key, legacy, limit=5)
    balance = _fmp_get("balance-sheet-statement", symbol, api_key, legacy, limit=5)
    cashflow = _fmp_get("cash-flow-statement", symbol, api_key, legacy, limit=5)
    if not profile:
        raise RuntimeError(f"No profile for '{symbol}'. Is the ticker correct?")
    if not income or not balance or not cashflow:
        raise RuntimeError(f"Statements missing for '{symbol}'. FMP free plan is US listings, ~5y.")
    return normalize_fmp(symbol, profile, income, balance, cashflow)


# ========================================================================== #
#  NORMALIZED RECORD + DERIVED FIELDS
# ========================================================================== #
def _assemble(**kw) -> dict:
    """Finish a normalized record: add effective tax rate, cost of debt, EBITDA, EPS, timestamp."""
    pretax, tax_expense = kw.get("pretax"), kw.get("tax_expense")
    total_debt, interest_expense = kw.get("total_debt"), kw.get("interest_expense")

    eff_tax = 0.21
    if pretax is not None and not np.isnan(pretax) and pretax > 0 and tax_expense is not None and not np.isnan(tax_expense):
        eff_tax = min(max(tax_expense / pretax, 0.0), 0.50)

    cost_of_debt = np.nan
    if total_debt is not None and not np.isnan(total_debt) and total_debt > 0 and interest_expense is not None:
        cost_of_debt = min(max(interest_expense / total_debt, 0.0), 0.25)

    op_inc, da = kw.get("operating_income"), kw.get("depreciation_amort")
    ebitda = np.nan
    if op_inc is not None and not np.isnan(op_inc):
        ebitda = op_inc + (da if da is not None and not np.isnan(da) else 0.0)

    net_income, shares = kw.get("net_income"), kw.get("shares")
    eps = np.nan
    if net_income is not None and shares and not np.isnan(net_income) and not np.isnan(shares) and shares > 0:
        eps = net_income / shares

    kw["eff_tax"] = eff_tax
    kw["cost_of_debt"] = cost_of_debt
    kw["ebitda"] = ebitda
    kw["eps"] = eps
    kw["fetched_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return kw


def enterprise_value_of(company: dict) -> float:
    """EV = market cap + net debt."""
    mc, nd = company.get("market_cap"), company.get("net_debt")
    if mc is None or np.isnan(mc):
        return np.nan
    return mc + (nd if nd is not None and not np.isnan(nd) else 0.0)


def pe_ratio_of(company: dict) -> float:
    ni = company.get("net_income")
    mc = company.get("market_cap")
    if ni is None or mc is None or np.isnan(ni) or np.isnan(mc) or ni <= 0:
        return np.nan
    return mc / ni


def ev_ebitda_of(company: dict) -> float:
    ebitda = company.get("ebitda")
    if ebitda is None or np.isnan(ebitda) or ebitda <= 0:
        return np.nan
    return enterprise_value_of(company) / ebitda


def peer_multiples_value(target: dict, peers: list) -> dict:
    """Implied per-share value from the average P/E and EV/EBITDA of a peer group.

    ``peers`` is a list of normalized company dicts (same shape as ``target``).
    Returns whichever of the two multiples has usable peer data; omits the rest.
    """
    out = {}
    pe_vals = [v for v in (pe_ratio_of(p) for p in peers) if not np.isnan(v)]
    if pe_vals and target.get("net_income") and not np.isnan(target["net_income"]) and target["net_income"] > 0:
        avg_pe = float(np.mean(pe_vals))
        implied_equity = avg_pe * target["net_income"]
        out["avg_peer_pe"] = avg_pe
        out["pe_implied_price"] = implied_equity / target["shares"] if target.get("shares") else np.nan

    ee_vals = [v for v in (ev_ebitda_of(p) for p in peers) if not np.isnan(v)]
    if ee_vals and target.get("ebitda") and not np.isnan(target["ebitda"]) and target["ebitda"] > 0:
        avg_ee = float(np.mean(ee_vals))
        implied_ev = avg_ee * target["ebitda"]
        implied_equity = implied_ev - (target.get("net_debt") or 0.0)
        out["avg_peer_ev_ebitda"] = avg_ee
        out["ev_ebitda_implied_price"] = implied_equity / target["shares"] if target.get("shares") else np.nan

    return out


# ========================================================================== #
#  TTM (trailing twelve months) FCF — fresher alternative to last annual
# ========================================================================== #
def _yf_ttm_fcf(ticker) -> float:
    """Trailing-twelve-month FCF via yfinance's built-in ttm_cashflow property."""
    ttm = _safe(lambda: ticker.ttm_cashflow)
    if ttm is None or getattr(ttm, "empty", True):
        return np.nan
    fcf = _row(ttm, "Free Cash Flow", col=0)
    if np.isnan(fcf):
        ocf = _row(ttm, "Operating Cash Flow", col=0)
        capex = _row(ttm, "Capital Expenditure", col=0)
        if np.isnan(ocf) and np.isnan(capex):
            return np.nan
        fcf = (0.0 if np.isnan(ocf) else ocf) + (0.0 if np.isnan(capex) else capex)
    return fcf


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_yf_ttm_fcf(symbol: str) -> float:
    """Cached standalone TTM FCF lookup (separate call so it doesn't slow down the main fetch)."""
    import yfinance as yf
    try:
        t = yf.Ticker(symbol.strip().upper())
        return _yf_ttm_fcf(t)
    except Exception:
        return np.nan


# ========================================================================== #
#  PEER FETCH — used by the comparison tab; tolerates a single bad ticker
#  without failing the whole batch
# ========================================================================== #
def fetch_peers(symbols: list, use_yf: bool, api_key: str = "", legacy: bool = False) -> tuple:
    """Fetch several tickers, reusing the existing single-ticker fetchers.

    Returns (companies, errors) — companies that failed are reported in errors
    rather than aborting the whole comparison.
    """
    companies, errors = [], {}
    for sym in symbols:
        sym = sym.strip().upper()
        if not sym:
            continue
        try:
            companies.append(fetch_yf(sym) if use_yf else fetch_fmp(sym, api_key, legacy))
        except Exception as e:  # noqa: BLE001
            errors[sym] = str(e)
    return companies, errors


# ========================================================================== #
#  BETA REGRESSION — compute beta from real price history instead of trusting
#  the vendor-supplied number
# ========================================================================== #
def returns_from_prices(prices) -> np.ndarray:
    """Simple period-over-period returns from a price series (oldest -> newest)."""
    p = np.asarray(prices, dtype=float)
    if len(p) < 2:
        return np.array([])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (p[1:] - p[:-1]) / p[:-1]
    return r


def compute_beta(stock_returns, market_returns) -> dict:
    """OLS beta of stock returns on market returns: beta = cov(rs,rm) / var(rm).

    Returns {"beta","alpha","r_squared","n_obs"} or {"error": ...} if there isn't
    enough usable data. Needs at least 10 overlapping, non-NaN observations —
    fewer than that makes the regression unstable and easy to over-read.
    """
    rs = np.asarray(stock_returns, dtype=float)
    rm = np.asarray(market_returns, dtype=float)
    n = min(len(rs), len(rm))
    rs, rm = rs[:n], rm[:n]
    mask = ~(np.isnan(rs) | np.isnan(rm))
    rs, rm = rs[mask], rm[mask]
    if len(rs) < 10:
        return {"error": f"Only {len(rs)} overlapping return observations — need at least 10 for a stable regression."}
    var_m = np.var(rm, ddof=1)
    if var_m < 1e-12:  # effectively zero — floating-point variance of a near-constant
        # series is never exactly 0.0 (e.g. ~1e-35), so exact equality would miss this
        return {"error": "Market returns have zero variance over this window — cannot compute beta."}
    cov = float(np.cov(rs, rm, ddof=1)[0][1])
    beta = cov / var_m
    alpha = float(np.mean(rs) - beta * np.mean(rm))
    pred = alpha + beta * rm
    ss_res = float(np.sum((rs - pred) ** 2))
    ss_tot = float(np.sum((rs - np.mean(rs)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    return {"beta": float(beta), "alpha": alpha, "r_squared": float(r2), "n_obs": int(len(rs))}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_beta_regression(symbol: str, period: str = "3y", interval: str = "1wk", market_symbol: str = "^GSPC") -> dict:
    """Fetch stock + market price history via yfinance and run the beta regression."""
    import yfinance as yf
    try:
        stock_hist = yf.Ticker(symbol.strip().upper()).history(period=period, interval=interval)
        market_hist = yf.Ticker(market_symbol).history(period=period, interval=interval)
    except Exception as e:  # noqa: BLE001
        return {"error": f"Couldn't fetch price history: {e}"}
    if stock_hist is None or stock_hist.empty or market_hist is None or market_hist.empty:
        return {"error": "No price history returned for one or both series."}
    # Align on shared dates so the two return series correspond to the same periods.
    joined = pd.DataFrame({"stock": stock_hist["Close"], "market": market_hist["Close"]}).dropna()
    if len(joined) < 11:
        return {"error": f"Only {len(joined)} aligned price points — need more history to regress reliably."}
    rs = returns_from_prices(joined["stock"].values)
    rm = returns_from_prices(joined["market"].values)
    result = compute_beta(rs, rm)
    result["interval"] = interval
    result["period"] = period
    return result


# ========================================================================== #
#  FINRA BOND YIELD (experimental) — replaces the interest-expense/debt cost-
#  of-debt proxy with a real traded bond yield, when one can be found.
#
#  NOTE ON RELIABILITY: FINRA's public API uses an OAuth2 client-credentials
#  flow, not a simple API-key query param. This implementation is best-effort
#  and has NOT been verified against a live key (unlike everything else in
#  this file). If it fails, the app falls back to the interest-expense/debt
#  estimate automatically — nothing else depends on this working. Treat this
#  as an experimental convenience, not a guaranteed feature; the safe path is
#  still typing in a yield looked up manually at finra.org (see the UI note).
# ========================================================================== #
def _finra_get_token(client_id: str, client_secret: str) -> str:
    url = "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token"
    resp = requests.post(url, params={"grant_type": "client_credentials"}, auth=(client_id, client_secret), timeout=20)
    resp.raise_for_status()
    return resp.json()["access_token"]


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_finra_bond_yield(symbol: str, client_id: str, client_secret: str) -> dict:
    """Best-effort: look up recent TRACE trade data for a company's bonds by issuer
    symbol and return an average reported yield. Returns {"error": ...} on any
    failure so the caller can fall back cleanly."""
    try:
        token = _finra_get_token(client_id, client_secret)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        url = "https://api.finra.org/data/group/otcMarket/name/traceCorporateBond"
        body = {
            "compareFilters": [{"fieldName": "issuerSymbol", "fieldValue": symbol.strip().upper(), "compareType": "EQUAL"}],
            "limit": 25,
            "sortFields": ["-tradeDate"],
        }
        resp = requests.post(url, headers=headers, json=body, timeout=25)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return {"error": f"No TRACE bond trades found for issuer symbol '{symbol}'. Not every company has public bonds."}
        yields = [float(r["yield"]) for r in rows if r.get("yield") not in (None, "")]
        if not yields:
            return {"error": "Bond trades found, but none included a reported yield."}
        return {"yield": float(np.mean(yields)) / 100.0, "n_trades": len(yields), "raw_sample": rows[0]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"FINRA lookup failed ({e}). This integration is experimental — "
                          f"use the manual entry field instead, looked up at finra.org/finra-data/fixed-income."}


# ========================================================================== #
#  HOMEWORK REPORT (docx)
# ========================================================================== #
def build_report_docx(company: dict, cur: str, wacc_info: dict, dcf_info: dict, project_info: dict = None) -> bytes:
    """Build a Word summary of the analysis: company snapshot, WACC breakdown,
    DCF assumptions and result, and (if run) the New Project verdict."""
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from io import BytesIO

    doc = Document()
    doc.add_heading(f"{company['name']} ({company['symbol']}) — Capital Budgeting Analysis", level=1)
    meta = doc.add_paragraph(f"Data source: {company['source']}  ·  Pulled: {company['fetched_at']}")
    meta.runs[0].italic = True
    note = doc.add_paragraph("For analysis and education only — not investment advice.")
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(9)

    def add_table(rows):
        t = doc.add_table(rows=0, cols=2)
        t.style = "Light Grid Accent 1"
        for label, val in rows:
            cells = t.add_row().cells
            cells[0].text, cells[1].text = str(label), str(val)
        return t

    doc.add_heading("Company Snapshot", level=2)
    add_table([
        ("Sector / Industry", f"{company.get('sector','—')} / {company.get('industry','—')}"),
        ("Share price", money(company["price"], cur, 2)),
        ("Market cap", money(company["market_cap"], cur)),
        ("Beta (vendor)", f"{company['beta']:.2f}" if not np.isnan(company["beta"]) else "N/A"),
        ("Latest FCF", money(company["fcf"], cur)),
        ("Total debt", money(company["total_debt"], cur)),
        ("Net income", money(company["net_income"], cur)),
    ])

    if wacc_info:
        doc.add_heading("Weighted Average Cost of Capital", level=2)
        add_table([
            ("Risk-free rate", pct(wacc_info.get("rf"))),
            ("Beta used", f"{wacc_info.get('beta', float('nan')):.2f}"),
            ("Equity risk premium", pct(wacc_info.get("erp"))),
            ("Cost of equity", pct(wacc_info.get("cost_of_equity"))),
            ("Cost of debt (pre-tax)", pct(wacc_info.get("cost_of_debt"))),
            ("Tax rate", pct(wacc_info.get("tax_rate"))),
            ("WACC", pct(wacc_info.get("wacc"))),
        ])

    if dcf_info:
        doc.add_heading("DCF Valuation", level=2)
        add_table([
            ("Projection method", dcf_info.get("method", "—")),
            ("Projection years", dcf_info.get("years", "—")),
            ("Terminal growth", pct(dcf_info.get("term_growth"))),
            ("Enterprise value", money(dcf_info.get("enterprise_value"), cur)),
            ("Equity value", money(dcf_info.get("equity_value"), cur)),
            ("Value per share", money(dcf_info.get("per_share"), cur, 2)),
            ("Market price", money(company["price"], cur, 2)),
        ])
        if dcf_info.get("verdict"):
            doc.add_paragraph(dcf_info["verdict"])

    if project_info:
        doc.add_heading("New Project Analysis", level=2)
        add_table([
            ("Discount rate", pct(project_info.get("disc"))),
            ("Initial investment", money(project_info.get("initial"), cur)),
            ("NPV", money(project_info.get("npv"), cur)),
            ("IRR", pct(project_info.get("irr")) if project_info.get("irr") is not None else "N/A"),
            ("Payback", f"{project_info['payback']:.2f} yrs" if project_info.get("payback") is not None else "Never"),
            ("Decision", "ACCEPT" if project_info.get("npv", 0) > 0 else "REJECT"),
        ])

    footer = doc.add_paragraph(f"Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by the Real-Data Capital Budgeting Toolkit.")
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.runs[0].font.size = Pt(8)
    footer.runs[0].italic = True

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ========================================================================== #
#  FINANCE (pure functions — tested)
# ========================================================================== #
def wacc(cost_of_equity, cost_of_debt, tax_rate, equity_value, debt_value) -> Optional[float]:
    v = equity_value + debt_value
    if v <= 0:
        return None
    we, wd = equity_value / v, debt_value / v
    return we * cost_of_equity + wd * cost_of_debt * (1 - tax_rate)


def dcf_value(base_fcf, growth, terminal_growth, discount_rate, years, net_debt, shares):
    if discount_rate <= terminal_growth:
        return {"error": "Discount rate must exceed the terminal growth rate for a valid terminal value."}
    projected, pv_sum, fcf_t = [], 0.0, base_fcf
    for t in range(1, years + 1):
        fcf_t *= (1 + growth)
        pv = fcf_t / (1 + discount_rate) ** t
        pv_sum += pv
        projected.append({"Year": t, "Projected FCF": fcf_t, "PV of FCF": pv})
    terminal_value = fcf_t * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal_value / (1 + discount_rate) ** years
    enterprise_value = pv_sum + pv_terminal
    equity_value = enterprise_value - net_debt
    per_share = equity_value / shares if shares and shares > 0 else np.nan
    return {
        "projected": pd.DataFrame(projected), "pv_explicit": pv_sum,
        "terminal_value": terminal_value, "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value, "equity_value": equity_value, "per_share": per_share,
    }


def dcf_value_custom(fcfs, terminal_growth, discount_rate, net_debt, shares):
    """DCF using an explicit per-year FCF list instead of one constant growth rate.

    Each year can differ (e.g. fading growth, a known expansion year, etc.).
    Terminal value is based on the last entered year's FCF, same as dcf_value.
    Given the same effective yearly FCFs, this produces identical results to
    dcf_value — it's a generalization, not a different model.
    """
    if discount_rate <= terminal_growth:
        return {"error": "Discount rate must exceed the terminal growth rate for a valid terminal value."}
    if not fcfs:
        return {"error": "Enter at least one year of projected FCF."}
    projected, pv_sum = [], 0.0
    for t, fcf_t in enumerate(fcfs, start=1):
        pv = fcf_t / (1 + discount_rate) ** t
        pv_sum += pv
        projected.append({"Year": t, "Projected FCF": fcf_t, "PV of FCF": pv})
    years = len(fcfs)
    terminal_value = fcfs[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal_value / (1 + discount_rate) ** years
    enterprise_value = pv_sum + pv_terminal
    equity_value = enterprise_value - net_debt
    per_share = equity_value / shares if shares and shares > 0 else np.nan
    return {
        "projected": pd.DataFrame(projected), "pv_explicit": pv_sum,
        "terminal_value": terminal_value, "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value, "equity_value": equity_value, "per_share": per_share,
    }


def implied_growth_rate(target_price, base_fcf, terminal_growth, discount_rate, years, net_debt, shares,
                         low=-0.30, high=1.00, tol=1e-6, max_iter=200):
    """Solve for the constant FCF growth rate that makes dcf_value's per-share
    result equal a target price — e.g. 'what growth rate is the market pricing in?'

    Per-share value is monotonically increasing in growth rate (holding WACC and
    terminal growth fixed), so this is a straightforward bisection, the same
    technique the IRR solver above uses. Returns {"growth", "resulting_per_share"}
    or {"error": ...} if the target price is unreachable within [low, high].
    """
    def per_share_at(g):
        r = dcf_value(base_fcf, g, terminal_growth, discount_rate, years, net_debt, shares)
        return r.get("per_share", np.nan) if "error" not in r else np.nan

    if base_fcf is None or base_fcf <= 0:
        return {"error": "Base FCF must be positive to solve for an implied growth rate."}

    f_lo, f_hi = per_share_at(low) - target_price, per_share_at(high) - target_price
    if np.isnan(f_lo) or np.isnan(f_hi):
        return {"error": "Could not evaluate the DCF across the search range — check that WACC exceeds terminal growth."}
    if f_lo > 0:
        return {"error": f"Even at {low*100:.0f}% growth, the DCF value already exceeds the target price — "
                          f"the implied growth rate is below this search range (possibly negative growth, or the stock looks overpriced on these assumptions)."}
    if f_hi < 0:
        return {"error": f"Even at {high*100:.0f}% growth, the DCF value is still below the target price — "
                          f"the implied growth rate is above this search range, or WACC is too close to terminal growth for the model to bridge the gap."}

    lo, hi = low, high
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        f_mid = per_share_at(mid) - target_price
        if abs(f_mid) < tol or (hi - lo) < 1e-9:
            return {"growth": mid, "resulting_per_share": per_share_at(mid)}
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return {"growth": (lo + hi) / 2, "resulting_per_share": per_share_at((lo + hi) / 2)}


def npv(rate, cashflows):
    return float(sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows)))


def irr(cashflows, low=-0.99, high=5.0, steps=800, tol=1e-9):
    xs = np.linspace(low, high, steps + 1)
    prev_r, prev_v = xs[0], npv(xs[0], cashflows)
    for r in xs[1:]:
        v = npv(float(r), cashflows)
        if prev_v == 0:
            return float(prev_r)
        if prev_v * v < 0:
            lo, hi, flo = prev_r, r, prev_v
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                fmid = npv(mid, cashflows)
                if abs(fmid) < tol or (hi - lo) < tol:
                    return float(mid)
                if flo * fmid < 0:
                    hi = mid
                else:
                    lo, flo = mid, fmid
            return float(0.5 * (lo + hi))
        prev_r, prev_v = r, v
    return None


def payback_period(cashflows):
    if not cashflows:
        return None
    if cashflows[0] >= 0:
        return 0.0
    cum = 0.0
    for t, cf in enumerate(cashflows):
        prev = cum
        cum += cf
        if prev < 0 <= cum:
            return (t - 1) + (-prev) / cf
    return None


# ========================================================================== #
#  FORMATTING
# ========================================================================== #
def money(x, cur="$", dec=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    if abs(x) >= 1e9:
        return f"{cur}{x / 1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"{cur}{x / 1e6:,.2f}M"
    return f"{cur}{x:,.{dec}f}"


def pct(x, dec=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x * 100:.{dec}f}%"


# ========================================================================== #
#  APP UI
# ========================================================================== #
def main() -> None:
    st.set_page_config(page_title="Real-Data Capital Budgeting", page_icon="🏢", layout="wide")
    st.title("🏢 Real-Data Capital Budgeting")
    st.caption("Live company fundamentals → WACC, DCF valuation, and a project analyzer.")

    with st.sidebar:
        st.header("Setup")
        source = st.radio("Data source", ["yfinance (no key)", "FMP (needs key)"], index=0,
                          help="yfinance needs no key but Yahoo can rate-limit a busy class. FMP is reliable but needs a free key.")
        use_yf = source.startswith("yfinance")

        ticker = st.text_input("Ticker symbol", value="AAPL").strip().upper()

        api_key, legacy = "", False
        if not use_yf:
            try:
                api_key = st.secrets["FMP_API_KEY"]
            except Exception:
                api_key = ""
            if api_key:
                st.success("FMP key loaded from secrets.")
            else:
                api_key = st.text_input("FMP API key", type="password")
            legacy = st.checkbox("Use legacy v3 endpoints", value=False)

        go = st.button("📥 Fetch company data", width="stretch")

        st.divider()
        st.subheader("Market assumptions")
        rf = st.number_input("Risk-free rate (10y) %", 0.0, 15.0, 4.30, 0.1) / 100
        erp = st.number_input("Equity risk premium %", 1.0, 12.0, 5.00, 0.25) / 100

    if go and ticker:
        try:
            with st.spinner(f"Fetching {ticker}…"):
                if use_yf:
                    st.session_state["company"] = fetch_yf(ticker)
                elif api_key:
                    st.session_state["company"] = fetch_fmp(ticker, api_key, legacy)
                else:
                    raise RuntimeError("Enter your FMP API key, or switch the data source to yfinance.")
            st.session_state["company_error"] = None
            # A new fetch means a new company — clear cached results computed for the
            # PREVIOUS company (these are plain state, not widget-backed, so clearing them
            # mid-script is safe). Widgets with company-dependent defaults (cost of debt,
            # sensitivity base FCF/growth, reverse-DCF target price) are handled separately
            # via symbol-suffixed keys, since deleting a widget's own key mid-script is fragile.
            for k in [
                "wacc", "wacc_info", "dcf_info", "project_info", "beta_regression",
                "finra_result", "peers", "peer_errors", "reverse_dcf_result", "report_bytes",
            ]:
                st.session_state.pop(k, None)
        except Exception as e:  # noqa: BLE001
            st.session_state["company"] = None
            st.session_state["company_error"] = str(e)

    if st.session_state.get("company_error"):
        st.error(f"Couldn't fetch data: {st.session_state['company_error']}")

    company = st.session_state.get("company")
    if not company:
        st.info("Pick a data source and ticker in the sidebar, then click **Fetch company data**. "
                "yfinance needs no key; FMP needs a free one from financialmodelingprep.com.")
        st.stop()

    cur = "$" if company["currency"] in ("USD", "$", None) else company["currency"] + " "
    name = company["name"]

    tabs = st.tabs([
        "📄 Company Data", "⚖️ WACC", "💰 DCF Valuation",
        "🎛️ Sensitivity & Scenarios", "🏢 Peer Comparison", "🏗️ New Project", "📝 Report",
    ])

    # ---- Company Data ----
    with tabs[0]:
        st.subheader(f"{name} ({company['symbol']})")
        st.caption(f"{company['sector']} · {company['industry']} · via {company['source']} · pulled {company['fetched_at']}.")

        m = st.columns(4)
        m[0].metric("Share price", money(company["price"], cur, 2))
        m[1].metric("Market cap", money(company["market_cap"], cur))
        m[2].metric("Beta", f"{company['beta']:.2f}" if not np.isnan(company["beta"]) else "N/A")
        m[3].metric("Latest FCF", money(company["fcf"], cur))
        m2 = st.columns(4)
        m2[0].metric("Total debt", money(company["total_debt"], cur))
        m2[1].metric("Cash", money(company["cash"], cur))
        m2[2].metric("Revenue", money(company["revenue"], cur))
        m2[3].metric("Net income", money(company["net_income"], cur))

        ocf, capex, fcf_val = company.get("ocf"), company.get("capex"), company.get("fcf")
        if ocf is not None and not np.isnan(ocf) and capex is not None and not np.isnan(capex):
            sign = "+" if capex >= 0 else "−"
            st.caption(f"**FCF equation:** Operating Cash Flow + Capital Expenditure = {money(ocf, cur)} {sign} {money(abs(capex), cur)} = **{money(fcf_val, cur)}**")
        elif fcf_val is not None and not np.isnan(fcf_val):
            st.caption(f"FCF reported directly by {company['source']}: **{money(fcf_val, cur)}** (OCF/CapEx breakdown not separately available).")

        st.markdown("**Free cash flow history** (basis for the DCF growth read)")
        hist = company["fcf_history"]
        if hist is not None and not hist.empty:
            st.dataframe(hist.style.format({"Free Cash Flow": lambda v: money(v, cur)}), width="stretch", hide_index=True)
            if len(hist) >= 2:
                st.bar_chart(hist.set_index("Year")[["Free Cash Flow"]], height=240)
        else:
            st.write("No free-cash-flow history returned.")
        st.info("Sanity-check these raw figures against the company's latest 10-K — the WACC, DCF, and New Project tabs all build on the numbers above.")

    # ---- WACC ----
    with tabs[1]:
        st.subheader("Weighted Average Cost of Capital")
        st.caption("The discount rate, built from live data. Override any component you disagree with.")

        with st.expander("🔬 Compute beta from real price history (instead of trusting the vendor's number)"):
            st.caption("Runs an actual regression of the stock's weekly returns against the S&P 500's, over 3 years — the same calculation the vendor's beta is meant to summarize.")
            if st.button("Run beta regression", key="run_beta"):
                with st.spinner("Fetching price history and regressing…"):
                    st.session_state["beta_regression"] = fetch_beta_regression(company["symbol"])
            br = st.session_state.get("beta_regression")
            use_computed_beta = False
            if br:
                if "error" in br:
                    st.warning(br["error"])
                else:
                    bc = st.columns(4)
                    bc[0].metric("Computed beta", f"{br['beta']:.3f}")
                    bc[1].metric("R²", f"{br['r_squared']:.3f}")
                    bc[2].metric("Observations", br["n_obs"])
                    bc[3].metric("Window", f"{br['period']} weekly")
                    st.caption("A low R² means the market doesn't explain much of this stock's movement — the regression is real, but not necessarily a *better* beta than the vendor's in that case.")
                    use_computed_beta = st.checkbox(f"Use this computed beta ({br['beta']:.3f}) instead of the vendor's ({company['beta']:.2f})", key="use_computed_beta")

        beta_to_use = company["beta"]
        br = st.session_state.get("beta_regression")
        if br and "error" not in br and st.session_state.get("use_computed_beta"):
            beta_to_use = br["beta"]

        c1 = st.columns(1)[0]
        tax_rate = c1.number_input("Tax rate % (effective)", 0.0, 50.0, round(company["eff_tax"] * 100, 1), 0.5) / 100

        st.markdown("**Cost of debt**")
        cod_source = st.radio(
            "Source",
            ["Estimate (interest expense ÷ total debt)", "Enter manually (looked up at finra.org)", "Try FINRA API (experimental)"],
            key="cod_source",
        )
        if cod_source.startswith("Estimate"):
            default_cod = company["cost_of_debt"] if not np.isnan(company["cost_of_debt"]) else (rf + 0.01)
            cost_of_debt = st.number_input("Cost of debt %", 0.0, 25.0, round(default_cod * 100, 2), 0.1, key=f"cod_estimate_{company['symbol']}") / 100
        elif cod_source.startswith("Enter manually"):
            st.caption("Look up a recent trade yield for one of this company's bonds at "
                       "[finra.org/finra-data/fixed-income](https://www.finra.org/finra-data/fixed-income), then enter it here.")
            cost_of_debt = st.number_input("Bond yield % (from FINRA)", 0.0, 25.0, round((company["cost_of_debt"] if not np.isnan(company["cost_of_debt"]) else rf + 0.01) * 100, 2), 0.1, key=f"cod_manual_{company['symbol']}") / 100
        else:
            st.caption("⚠️ Experimental — FINRA's real API uses OAuth2 credentials, not a simple key, and this path hasn't been verified against a live account. If it fails, use manual entry instead.")
            fc1, fc2 = st.columns(2)
            finra_id = fc1.text_input("FINRA API client ID", type="password", key="finra_id")
            finra_secret = fc2.text_input("FINRA API client secret", type="password", key="finra_secret")
            if st.button("Try fetching bond yield", key="try_finra"):
                with st.spinner("Attempting FINRA lookup…"):
                    st.session_state["finra_result"] = fetch_finra_bond_yield(company["symbol"], finra_id, finra_secret)
            fr = st.session_state.get("finra_result")
            default_cod = company["cost_of_debt"] if not np.isnan(company["cost_of_debt"]) else (rf + 0.01)
            if fr:
                if "error" in fr:
                    st.warning(fr["error"])
                else:
                    st.success(f"Found {fr['n_trades']} recent trade(s), average yield {pct(fr['yield'])}.")
                    default_cod = fr["yield"]
            cost_of_debt = st.number_input("Cost of debt %", 0.0, 25.0, round(default_cod * 100, 2), 0.1, key=f"cod_finra_{company['symbol']}") / 100

        cost_of_equity = rf + beta_to_use * erp
        E = company["market_cap"] if not np.isnan(company["market_cap"]) else 0.0
        D = company["total_debt"] if not np.isnan(company["total_debt"]) else 0.0
        w = wacc(cost_of_equity, cost_of_debt, tax_rate, E, D)

        r1 = st.columns(3)
        r1[0].metric("Cost of equity (CAPM)", pct(cost_of_equity))
        r1[1].metric("After-tax cost of debt", pct(cost_of_debt * (1 - tax_rate)))
        r1[2].metric("WACC", pct(w) if w is not None else "N/A")

        V = (E or 0) + (D or 0)
        breakdown = pd.DataFrame(
            [
                ["Risk-free rate", pct(rf), "10-year Treasury (assumption)"],
                ["Beta", f"{beta_to_use:.2f}", "Computed from price history" if beta_to_use != company["beta"] else f"From {company['source']} (real)"],
                ["Equity risk premium", pct(erp), "Assumption"],
                ["Cost of equity", pct(cost_of_equity), "rf + β × ERP"],
                ["Cost of debt (pre-tax)", pct(cost_of_debt), cod_source.split(" (")[0]],
                ["Tax rate", pct(tax_rate), "Effective, from filings"],
                ["Equity weight (E/V)", pct(E / V) if V else "N/A", money(E, cur)],
                ["Debt weight (D/V)", pct(D / V) if V else "N/A", money(D, cur)],
                ["WACC", pct(w) if w is not None else "N/A", "Weighted blend"],
            ],
            columns=["Component", "Value", "Basis"],
        )
        st.dataframe(breakdown, width="stretch", hide_index=True)
        st.session_state["wacc"] = w
        st.session_state["wacc_info"] = {
            "rf": rf, "beta": beta_to_use, "erp": erp, "cost_of_equity": cost_of_equity,
            "cost_of_debt": cost_of_debt, "tax_rate": tax_rate, "wacc": w,
        }

    # ---- DCF ----
    with tabs[2]:
        st.subheader("Discounted Cash Flow valuation")
        w = st.session_state.get("wacc")
        if w is None:
            st.warning("Open the **WACC** tab first so a discount rate is available.")
        else:
            st.caption("The company as one big project: project free cash flow, discount at WACC, compare to price.")
            hist = company["fcf_history"]
            base_default = company["fcf"] if not np.isnan(company["fcf"]) else 0.0

            if company["source"] == "yfinance":
                fcf_source = st.radio(
                    "Base FCF source", ["Last annual (default)", "Trailing twelve months (TTM)"],
                    horizontal=True, key="fcf_source",
                    help="TTM sums the four most recent quarters — fresher than a fiscal year that may have ended months ago.",
                )
                if fcf_source.startswith("Trailing"):
                    with st.spinner("Fetching TTM cash flow…"):
                        ttm_fcf = fetch_yf_ttm_fcf(company["symbol"])
                    if not np.isnan(ttm_fcf):
                        base_default = ttm_fcf
                        st.caption(f"Using TTM FCF: {money(ttm_fcf, cur)}.")
                    else:
                        st.warning("TTM data isn't available for this ticker — using the last annual figure instead.")

            implied = 0.05
            if hist is not None and len(hist) >= 2 and hist["Free Cash Flow"].iloc[0] > 0 and hist["Free Cash Flow"].iloc[-1] > 0:
                n = len(hist) - 1
                implied = float(min(max((hist["Free Cash Flow"].iloc[-1] / hist["Free Cash Flow"].iloc[0]) ** (1 / n) - 1, -0.10), 0.25))

            method = st.radio(
                "Projection method",
                ["Constant growth rate", "Custom per-year FCF"],
                horizontal=True,
                help="Constant: one growth rate compounds every year. Custom: type each year's FCF yourself — "
                     "e.g. fading growth, a known expansion, or a temporary dip.",
            )

            c1, c2 = st.columns(2)
            years = c1.number_input("Projection years", 3, 15, 5, 1)
            term_growth = c2.number_input("Terminal growth %", 0.0, 6.0, 2.5, 0.25) / 100

            base_fcf, growth, custom_fcfs = None, None, None
            if method == "Constant growth rate":
                c3, c4 = st.columns(2)
                base_fcf = c3.number_input("Base FCF", value=float(round(base_default)), step=1e7, format="%.0f")
                growth = c4.number_input("FCF growth % (yrs 1–N)", -20.0, 40.0, round(implied * 100, 1), 0.5) / 100
                result = dcf_value(base_fcf, growth, term_growth, w, int(years), company["net_debt"], company["shares"])
            else:
                st.caption("Edit each year's FCF directly. Starting values are seeded from the company's historical growth rate — overwrite any year.")
                seed_rows, f = [], (base_default if base_default else 1.0)
                for t in range(1, int(years) + 1):
                    f *= (1 + implied)
                    seed_rows.append({"Year": t, "Projected FCF": round(f)})
                table_key = f"dcf_custom_table_{company['symbol']}"
                if table_key not in st.session_state or len(st.session_state[table_key]) != int(years):
                    st.session_state[table_key] = pd.DataFrame(seed_rows)
                edited = st.data_editor(
                    st.session_state[table_key], num_rows="fixed", width="stretch",
                    column_config={
                        "Year": st.column_config.NumberColumn("Year", disabled=True),
                        "Projected FCF": st.column_config.NumberColumn("Projected FCF", format="%.0f"),
                    },
                    key=f"dcf_custom_editor_{company['symbol']}",
                )
                st.session_state[table_key] = edited
                custom_fcfs = [float(x) for x in edited["Projected FCF"].tolist()]
                result = dcf_value_custom(custom_fcfs, term_growth, w, company["net_debt"], company["shares"])

            if "error" in result:
                st.error(result["error"])
            else:
                st.markdown("**Projected free cash flow**")
                st.dataframe(
                    result["projected"].style.format({"Projected FCF": lambda v: money(v, cur), "PV of FCF": lambda v: money(v, cur)}),
                    width="stretch", hide_index=True,
                )
                v = st.columns(4)
                v[0].metric("Enterprise value", money(result["enterprise_value"], cur))
                v[1].metric("Equity value", money(result["equity_value"], cur))
                v[2].metric("Value per share", money(result["per_share"], cur, 2))
                upside = (result["per_share"] / company["price"] - 1) if company["price"] else np.nan
                v[3].metric("Market price", money(company["price"], cur, 2), delta=pct(upside) if not np.isnan(upside) else None)

                verdict_text = None
                if not np.isnan(result["per_share"]) and company["price"]:
                    if result["per_share"] > company["price"]:
                        verdict_text = f"DCF value ({money(result['per_share'], cur, 2)}) is above market price ({money(company['price'], cur, 2)}) on these assumptions — the model implies possible underpricing. Analysis, not advice."
                        st.success(verdict_text)
                    else:
                        verdict_text = f"DCF value ({money(result['per_share'], cur, 2)}) is below market price ({money(company['price'], cur, 2)}) on these assumptions — the model implies possible overpricing. Analysis, not advice."
                        st.warning(verdict_text)
                    st.caption(f"Terminal value is {result['pv_terminal'] / result['enterprise_value'] * 100:.0f}% of enterprise value — the higher that share, the more the answer hinges on terminal growth.")

                st.session_state["dcf_info"] = {
                    "method": method, "years": int(years), "term_growth": term_growth,
                    "enterprise_value": result["enterprise_value"], "equity_value": result["equity_value"],
                    "per_share": result["per_share"], "verdict": verdict_text,
                }
                st.session_state["dcf_base_fcf"] = base_fcf if method == "Constant growth rate" else (custom_fcfs[0] if custom_fcfs else None)
                st.session_state["dcf_growth"] = growth
                st.session_state["dcf_term_growth"] = term_growth
                st.session_state["dcf_years"] = int(years)

                st.markdown("**Sensitivity — value per share** (rows: WACC, columns: terminal growth)")

                def _per_share_at(tg, wg):
                    if wg <= tg:
                        return np.nan
                    if method == "Constant growth rate":
                        rr = dcf_value(base_fcf, growth, tg, wg, int(years), company["net_debt"], company["shares"])
                    else:
                        rr = dcf_value_custom(custom_fcfs, tg, wg, company["net_debt"], company["shares"])
                    return rr.get("per_share", np.nan) if "error" not in rr else np.nan

                wacc_grid = [w - 0.01, w - 0.005, w, w + 0.005, w + 0.01]
                tg_grid = [term_growth - 0.01, term_growth - 0.005, term_growth, term_growth + 0.005, term_growth + 0.01]
                grid = {f"{tg*100:.2f}%": {f"{wg*100:.1f}%": _per_share_at(tg, wg) for wg in wacc_grid} for tg in tg_grid}
                st.dataframe(
                    pd.DataFrame(grid).style.format(lambda v: money(v, cur, 2)).background_gradient(cmap="RdYlGn", axis=None),
                    width="stretch",
                )

                if method == "Constant growth rate":
                    st.divider()
                    st.markdown("**Reverse DCF — what growth rate is the market pricing in?**")
                    st.caption("Solves for the constant FCF growth rate that makes this DCF's value exactly equal a target price — "
                               "by default, today's market price. A gap between this and your growth assumption above is itself the finding.")
                    target_price = st.number_input(
                        "Target price", min_value=0.0,
                        value=float(company["price"]) if company["price"] and not np.isnan(company["price"]) else 0.0,
                        step=1.0, format="%.2f", key=f"reverse_target_price_{company['symbol']}",
                    )
                    if st.button("🔄 Solve for implied growth rate", key="run_reverse_dcf"):
                        st.session_state["reverse_dcf_result"] = implied_growth_rate(
                            target_price, base_fcf, term_growth, w, int(years), company["net_debt"], company["shares"]
                        )
                    rev = st.session_state.get("reverse_dcf_result")
                    if rev:
                        if "error" in rev:
                            st.warning(rev["error"])
                        else:
                            rc = st.columns(3)
                            rc[0].metric("Implied FCF growth rate", pct(rev["growth"]))
                            rc[1].metric("Your assumption", pct(growth))
                            rc[2].metric("Gap", pct(rev["growth"] - growth))
                            if rev["growth"] > growth:
                                st.info(f"The market is pricing in **faster** growth ({pct(rev['growth'])}) than the historical-CAGR-based default "
                                        f"({pct(growth)}) — consistent with the market expecting more than trailing history shows.")
                            else:
                                st.info(f"The market is pricing in **slower** growth ({pct(rev['growth'])}) than your current assumption ({pct(growth)}).")

                            with st.expander("🤔 If this number doesn't look plausible, what next?"):
                                st.markdown(
                                    "A surprising implied growth rate isn't automatically \"the market is wrong\" — check these first:\n\n"
                                    "- **WACC might be too high.** Run the beta regression on the WACC tab; a lower beta means less growth is needed to justify the price.\n"
                                    "- **Terminal growth or horizon too short.** A flat terminal rate kicking in abruptly can undervalue a company with a longer real runway — try more projection years above.\n"
                                    "- **Buybacks aren't modeled here.** This DCF holds share count fixed. A company aggressively repurchasing shares grows per-share value faster than FCF alone suggests.\n"
                                    "- **Check peers.** If similar companies trade on similarly aggressive multiples (see the Peer Comparison tab), it's a sector-wide expectation, not a company-specific mispricing.\n\n"
                                    "If a *sensible* combination of the above still can't close the gap, that's a real finding — the market may be pricing in more optimism than the fundamentals support. "
                                    "But be honest about the limits here: DCF is famously bad at resolving \"is this growth stock overvalued,\" even for professionals, "
                                    "because terminal value usually makes up 60–80% of total value and rides on assumptions decades out."
                                )

    # ---- Sensitivity & Scenarios ----
    with tabs[3]:
        st.subheader("Sensitivity & Scenario Analysis")
        w = st.session_state.get("wacc")
        if w is None:
            st.warning("Open the **WACC** tab first so a discount rate is available.")
        else:
            st.caption(f"Stress-test the DCF assumptions for {name}. These inputs are independent of the DCF tab's — change them freely.")
            hist = company["fcf_history"]
            base_default = company["fcf"] if not np.isnan(company["fcf"]) else 0.0
            implied = 0.05
            if hist is not None and len(hist) >= 2 and hist["Free Cash Flow"].iloc[0] > 0 and hist["Free Cash Flow"].iloc[-1] > 0:
                n = len(hist) - 1
                implied = float(min(max((hist["Free Cash Flow"].iloc[-1] / hist["Free Cash Flow"].iloc[0]) ** (1 / n) - 1, -0.10), 0.25))

            sc = st.columns(4)
            s_base = sc[0].number_input("Base FCF", value=float(round(base_default)), step=1e7, format="%.0f", key=f"sens_base_fcf_{company['symbol']}")
            s_years = sc[1].number_input("Projection years", 3, 15, 5, 1, key="sens_years")
            s_growth = sc[2].number_input("FCF growth %", -20.0, 40.0, round(implied * 100, 1), 0.5, key=f"sens_growth_{company['symbol']}") / 100
            s_term = sc[3].number_input("Terminal growth %", 0.0, 6.0, 2.5, 0.25, key="sens_term") / 100

            def ps_at(base=s_base, growth=s_growth, term=s_term, disc=w, years=s_years):
                rr = dcf_value(base, growth, term, disc, int(years), company["net_debt"], company["shares"])
                return rr.get("per_share", np.nan) if "error" not in rr else np.nan

            base_ps = ps_at()
            st.metric("Base case — value per share", money(base_ps, cur, 2))
            st.divider()

            st.markdown("**1 · One-way sensitivity**")
            variable = st.selectbox("Variable to sweep", ["Discount rate (WACC)", "Terminal growth", "FCF growth rate", "Base FCF"], key="sens_var")
            swing = st.slider("Range around base (±%)", 10, 90, 40, 10, key="sens_swing")

            fig_df = None
            if variable == "Discount rate (WACC)":
                xs = np.linspace(max(0.001, w * (1 - swing / 100)), w * (1 + swing / 100), 41)
                ys = [ps_at(disc=x) for x in xs]
                fig_df = pd.DataFrame({"WACC (%)": xs * 100, "Value per share": ys})
                st.line_chart(fig_df, x="WACC (%)", y="Value per share", height=320)
            elif variable == "Terminal growth":
                xs = np.linspace(max(0.0, s_term * (1 - swing / 100)), min(w - 0.001, s_term * (1 + swing / 100)), 41)
                ys = [ps_at(term=x) for x in xs]
                fig_df = pd.DataFrame({"Terminal growth (%)": xs * 100, "Value per share": ys})
                st.line_chart(fig_df, x="Terminal growth (%)", y="Value per share", height=320)
            elif variable == "FCF growth rate":
                xs = np.linspace(s_growth - abs(s_growth) * swing / 100 - 0.02, s_growth + abs(s_growth) * swing / 100 + 0.02, 41)
                ys = [ps_at(growth=x) for x in xs]
                fig_df = pd.DataFrame({"FCF growth (%)": xs * 100, "Value per share": ys})
                st.line_chart(fig_df, x="FCF growth (%)", y="Value per share", height=320)
            else:
                xs = np.linspace(s_base * (1 - swing / 100), s_base * (1 + swing / 100), 41)
                ys = [ps_at(base=x) for x in xs]
                fig_df = pd.DataFrame({"Base FCF": xs, "Value per share": ys})
                st.line_chart(fig_df, x="Base FCF", y="Value per share", height=320)

            st.divider()
            st.markdown("**2 · Tornado — biggest value drivers**")
            t_swing = st.slider("Input swing (±%)", 5, 50, 20, 5, key="sens_tornado_swing")
            rate_pts = st.slider("Discount-rate swing (± percentage points)", 1, 10, 3, 1, key="sens_tornado_ratepts")
            drivers = {
                "Base FCF": (ps_at(base=s_base * (1 - t_swing / 100)), ps_at(base=s_base * (1 + t_swing / 100))),
                "FCF growth rate": (ps_at(growth=s_growth * (1 - t_swing / 100)), ps_at(growth=s_growth * (1 + t_swing / 100))),
                "Discount rate": (ps_at(disc=w + rate_pts / 100), ps_at(disc=max(0.001, w - rate_pts / 100))),
            }
            order = sorted(drivers, key=lambda k: abs(drivers[k][1] - drivers[k][0]), reverse=True)
            tor_rows = [{"Driver": k, "Downside": drivers[k][0], "Upside": drivers[k][1], "Swing": abs(drivers[k][1] - drivers[k][0])} for k in order]
            tor_df = pd.DataFrame(tor_rows)
            tc1, tc2 = st.columns([1.1, 1])
            with tc1:
                st.dataframe(tor_df.style.format({"Downside": lambda v: money(v, cur, 2), "Upside": lambda v: money(v, cur, 2), "Swing": lambda v: money(v, cur, 2)}), width="stretch", hide_index=True)
                st.caption(f"Base value per share: {money(base_ps, cur, 2)}. Widest swing = most important assumption.")
            with tc2:
                st.bar_chart(tor_df.set_index("Driver")[["Swing"]], height=260)

            st.divider()
            st.markdown("**3 · Scenario analysis**")
            w1, w2, w3 = st.columns(3)
            with w1:
                st.markdown("**Worst case**")
                worst_growth_mult = st.slider("FCF growth ×", 0.0, 1.0, 0.5, 0.05, key="worst_growth_mult")
                worst_rate_pts = st.slider("Rate (pts) +", 0.0, 5.0, 2.0, 0.5, key="worst_rate_pts")
            with w2:
                st.markdown("**Base case**")
                st.write(f"FCF growth **{pct(s_growth)}**")
                st.write(f"Discount rate **{pct(w)}**")
            with w3:
                st.markdown("**Best case**")
                best_growth_mult = st.slider("FCF growth ×", 1.0, 2.5, 1.5, 0.1, key="best_growth_mult")
                best_rate_pts = st.slider("Rate (pts) −", 0.0, 5.0, 1.0, 0.5, key="best_rate_pts")

            scenarios = {
                "Worst": ps_at(growth=s_growth * worst_growth_mult, disc=w + worst_rate_pts / 100),
                "Base": base_ps,
                "Best": ps_at(growth=s_growth * best_growth_mult, disc=max(0.001, w - best_rate_pts / 100)),
            }
            scen_df = pd.DataFrame({"Scenario": list(scenarios.keys()), "Value per share": list(scenarios.values())})
            sc1, sc2 = st.columns([1, 1])
            with sc1:
                st.dataframe(scen_df.style.format({"Value per share": lambda v: money(v, cur, 2)}), width="stretch", hide_index=True)
            with sc2:
                st.bar_chart(scen_df.set_index("Scenario")[["Value per share"]], height=240)

    # ---- Peer Comparison ----
    with tabs[4]:
        st.subheader("Peer Comparison")
        st.caption("Compare this company against others, and get an implied valuation from peer trading multiples (P/E, EV/EBITDA).")
        peer_input = st.text_input("Peer tickers (comma-separated)", value="", placeholder="e.g. MSFT, GOOGL", key="peer_tickers")
        if st.button("📥 Fetch peers", key="fetch_peers_btn"):
            syms = [s.strip() for s in peer_input.split(",") if s.strip()]
            if not syms:
                st.warning("Enter at least one peer ticker.")
            else:
                with st.spinner("Fetching peers…"):
                    peers, errs = fetch_peers(syms, use_yf, api_key, legacy)
                st.session_state["peers"] = peers
                st.session_state["peer_errors"] = errs

        peers = st.session_state.get("peers", [])
        errs = st.session_state.get("peer_errors", {})
        for sym, msg in errs.items():
            st.warning(f"Couldn't fetch {sym}: {msg}")

        if peers:
            rows = [{
                "Company": f"{c['symbol']}" + (" (target)" if c["symbol"] == company["symbol"] else ""),
                "Price": c["price"], "Market Cap": c["market_cap"],
                "P/E": pe_ratio_of(c), "EV/EBITDA": ev_ebitda_of(c),
                "Beta": c["beta"],
            } for c in ([company] + peers)]
            df = pd.DataFrame(rows)
            st.dataframe(
                df.style.format({
                    "Price": lambda v: money(v, cur, 2), "Market Cap": lambda v: money(v, cur),
                    "P/E": lambda v: "N/A" if np.isnan(v) else f"{v:.1f}x",
                    "EV/EBITDA": lambda v: "N/A" if np.isnan(v) else f"{v:.1f}x",
                    "Beta": lambda v: "N/A" if np.isnan(v) else f"{v:.2f}",
                }),
                width="stretch", hide_index=True,
            )

            st.markdown("**Implied valuation from peer multiples**")
            pm = peer_multiples_value(company, peers)
            if not pm:
                st.info("Not enough peer data (need positive net income / EBITDA on the target and at least one peer) to compute an implied value.")
            else:
                pcols = st.columns(4)
                if "pe_implied_price" in pm:
                    pcols[0].metric("Avg peer P/E", f"{pm['avg_peer_pe']:.1f}x")
                    pcols[1].metric("P/E-implied price", money(pm["pe_implied_price"], cur, 2))
                if "ev_ebitda_implied_price" in pm:
                    pcols[2].metric("Avg peer EV/EBITDA", f"{pm['avg_peer_ev_ebitda']:.1f}x")
                    pcols[3].metric("EV/EBITDA-implied price", money(pm["ev_ebitda_implied_price"], cur, 2))
                dcf_ps = st.session_state.get("dcf_info", {}).get("per_share")
                compare_rows = [("Market price", money(company["price"], cur, 2))]
                if "pe_implied_price" in pm:
                    compare_rows.append(("P/E-implied", money(pm["pe_implied_price"], cur, 2)))
                if "ev_ebitda_implied_price" in pm:
                    compare_rows.append(("EV/EBITDA-implied", money(pm["ev_ebitda_implied_price"], cur, 2)))
                if dcf_ps is not None and not np.isnan(dcf_ps):
                    compare_rows.append(("DCF value (from DCF tab)", money(dcf_ps, cur, 2)))
                st.dataframe(pd.DataFrame(compare_rows, columns=["Method", "Value per share"]), width="stretch", hide_index=True)
                st.caption("Real analysts triangulate across methods rather than trusting one — seeing these agree or disagree is itself informative.")
        else:
            st.info("Enter peer tickers above and click **Fetch peers** to compare.")

    # ---- New Project ----
    with tabs[5]:
        st.subheader("New project analyzer")
        w = st.session_state.get("wacc")
        default_rate = (w if w is not None else 0.10) * 100
        st.caption(f"A hypothetical project for {name}, pre-seeded with its real WACC. Enter the project's own cash flows.")
        c = st.columns(3)
        disc = c[0].number_input("Discount rate % (defaults to WACC)", 0.0, 50.0, round(default_rate, 2), 0.25) / 100
        initial = c[1].number_input("Initial investment", min_value=0.0, value=10_000_000.0, step=1e6, format="%.0f")
        n_years = c[2].number_input("Project years", 1, 30, 5, 1)

        mode = st.radio("Cash flows", ["Even annual", "Per year"], horizontal=True)
        if mode == "Even annual":
            annual = st.number_input("Annual net cash flow", value=3_000_000.0, step=1e6, format="%.0f")
            flows = [float(annual)] * int(n_years)
        else:
            df0 = pd.DataFrame({"Year": list(range(1, int(n_years) + 1)), "Cash Flow": [3_000_000.0] * int(n_years)})
            ed = st.data_editor(df0, num_rows="dynamic", width="stretch", key="proj_editor")
            flows = [float(x) for x in ed.dropna(subset=["Cash Flow"]).sort_values("Year")["Cash Flow"].tolist()]

        if flows:
            cfs = [-abs(initial)] + flows
            p_npv, p_irr, pb = npv(disc, cfs), irr(cfs), payback_period(cfs)
            r = st.columns(4)
            r[0].metric("NPV", money(p_npv, cur))
            r[1].metric("IRR", pct(p_irr) if p_irr is not None else "N/A")
            r[2].metric("Payback", f"{pb:.2f} yrs" if pb is not None else "Never")
            r[3].metric("Hurdle (disc. rate)", pct(disc))
            if p_npv > 0:
                st.success(f"**ACCEPT** — positive NPV ({money(p_npv, cur)}). Clears the company's cost of capital.")
            else:
                st.error(f"**REJECT** — negative NPV ({money(p_npv, cur)}). Doesn't clear the cost of capital.")
            st.session_state["project_info"] = {"disc": disc, "initial": initial, "npv": p_npv, "irr": p_irr, "payback": pb}

    # ---- Report ----
    with tabs[6]:
        st.subheader("Download homework summary")
        st.caption("A Word document with the company snapshot, WACC breakdown, DCF result, and New Project verdict (whichever you've run).")
        wacc_info = st.session_state.get("wacc_info")
        dcf_info = st.session_state.get("dcf_info")
        project_info = st.session_state.get("project_info")
        if not wacc_info:
            st.info("Visit the **WACC** tab first so there's something to include in the report.")
        else:
            included = ["Company snapshot", "WACC"]
            if dcf_info:
                included.append("DCF valuation")
            if project_info:
                included.append("New Project")
            st.write("Will include: " + ", ".join(included) + ".")
            if st.button("📄 Generate report", key="gen_report"):
                st.session_state["report_bytes"] = build_report_docx(company, cur, wacc_info, dcf_info, project_info)
            if st.session_state.get("report_bytes"):
                st.download_button(
                    "⬇️ Download Word report",
                    data=st.session_state["report_bytes"],
                    file_name=f"{company['symbol']}_capital_budgeting_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )

    st.divider()
    st.caption(f"Data via {company['source']}. For analysis and education only — not investment advice. "
               "A DCF is highly sensitive to its assumptions; review the raw figures on the Company Data tab.")


if get_script_run_ctx() is not None or __name__ == "__main__":
    main()
