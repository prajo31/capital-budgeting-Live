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
    interest_expense = abs(_row(income, "Interest Expense", "Interest Expense Non Operating", default=0.0))
    pretax = _row(income, "Pretax Income", "Income Before Tax")
    tax_expense = _row(income, "Tax Provision", "Income Tax Expense", default=0.0)
    net_income = _row(income, "Net Income", "Net Income Common Stockholders")

    total_debt = _row(balance, "Total Debt")
    if np.isnan(total_debt):
        std = _row(balance, "Current Debt", "Short Term Debt", default=0.0)
        ltd = _row(balance, "Long Term Debt", default=0.0)
        total_debt = (0.0 if np.isnan(std) else std) + (0.0 if np.isnan(ltd) else ltd)
    cash = _row(balance, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", default=0.0)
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
    cash = _num(pick(bal0, "cashAndCashEquivalents", "cashAndShortTermInvestments"), 0.0)
    net_debt = _num(pick(bal0, "netDebt"), default=total_debt - cash)
    equity_book = _num(pick(bal0, "totalStockholdersEquity", "totalEquity"))

    interest_expense = abs(_num(pick(inc0, "interestExpense"), 0.0))
    pretax = _num(pick(inc0, "incomeBeforeTax", "pretaxIncome"))
    tax_expense = _num(pick(inc0, "incomeTaxExpense"), 0.0)
    net_income = _num(pick(inc0, "netIncome"))
    operating_income = _num(pick(inc0, "operatingIncome"))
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
    """Finish a normalized record: add effective tax rate, cost of debt, timestamp."""
    pretax, tax_expense = kw.get("pretax"), kw.get("tax_expense")
    total_debt, interest_expense = kw.get("total_debt"), kw.get("interest_expense")

    eff_tax = 0.21
    if pretax is not None and not np.isnan(pretax) and pretax > 0 and tax_expense is not None and not np.isnan(tax_expense):
        eff_tax = min(max(tax_expense / pretax, 0.0), 0.50)

    cost_of_debt = np.nan
    if total_debt is not None and not np.isnan(total_debt) and total_debt > 0 and interest_expense is not None:
        cost_of_debt = min(max(interest_expense / total_debt, 0.0), 0.25)

    kw["eff_tax"] = eff_tax
    kw["cost_of_debt"] = cost_of_debt
    kw["fetched_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return kw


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

    tabs = st.tabs(["📄 Company Data", "⚖️ WACC", "💰 DCF Valuation", "🏗️ New Project"])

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
        c1, c2 = st.columns(2)
        tax_rate = c1.number_input("Tax rate % (effective)", 0.0, 50.0, round(company["eff_tax"] * 100, 1), 0.5) / 100
        default_cod = company["cost_of_debt"] if not np.isnan(company["cost_of_debt"]) else (rf + 0.01)
        cost_of_debt = c2.number_input("Cost of debt %", 0.0, 25.0, round(default_cod * 100, 2), 0.1) / 100

        cost_of_equity = rf + company["beta"] * erp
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
                ["Beta", f"{company['beta']:.2f}", f"From {company['source']} (real)"],
                ["Equity risk premium", pct(erp), "Assumption"],
                ["Cost of equity", pct(cost_of_equity), "rf + β × ERP"],
                ["Cost of debt (pre-tax)", pct(cost_of_debt), "Interest expense / total debt"],
                ["Tax rate", pct(tax_rate), "Effective, from filings"],
                ["Equity weight (E/V)", pct(E / V) if V else "N/A", money(E, cur)],
                ["Debt weight (D/V)", pct(D / V) if V else "N/A", money(D, cur)],
                ["WACC", pct(w) if w is not None else "N/A", "Weighted blend"],
            ],
            columns=["Component", "Value", "Basis"],
        )
        st.dataframe(breakdown, width="stretch", hide_index=True)
        st.session_state["wacc"] = w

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
            implied = 0.05
            if hist is not None and len(hist) >= 2 and hist["Free Cash Flow"].iloc[0] > 0 and hist["Free Cash Flow"].iloc[-1] > 0:
                n = len(hist) - 1
                implied = float(min(max((hist["Free Cash Flow"].iloc[-1] / hist["Free Cash Flow"].iloc[0]) ** (1 / n) - 1, -0.10), 0.25))

            cc = st.columns(4)
            base_fcf = cc[0].number_input("Base FCF", value=float(round(base_default)), step=1e7, format="%.0f")
            years = cc[1].number_input("Projection years", 3, 15, 5, 1)
            growth = cc[2].number_input("FCF growth % (yrs 1–N)", -20.0, 40.0, round(implied * 100, 1), 0.5) / 100
            term_growth = cc[3].number_input("Terminal growth %", 0.0, 6.0, 2.5, 0.25) / 100

            result = dcf_value(base_fcf, growth, term_growth, w, int(years), company["net_debt"], company["shares"])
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

                if not np.isnan(result["per_share"]) and company["price"]:
                    if result["per_share"] > company["price"]:
                        st.success(f"DCF value ({money(result['per_share'], cur, 2)}) is **above** market price ({money(company['price'], cur, 2)}) on these assumptions — the model implies possible underpricing. Analysis, not advice.")
                    else:
                        st.warning(f"DCF value ({money(result['per_share'], cur, 2)}) is **below** market price ({money(company['price'], cur, 2)}) on these assumptions — the model implies possible overpricing. Analysis, not advice.")
                    st.caption(f"Terminal value is {result['pv_terminal'] / result['enterprise_value'] * 100:.0f}% of enterprise value — the higher that share, the more the answer hinges on terminal growth.")

                st.markdown("**Sensitivity — value per share** (rows: WACC, columns: terminal growth)")
                wacc_grid = [w - 0.01, w - 0.005, w, w + 0.005, w + 0.01]
                tg_grid = [term_growth - 0.01, term_growth - 0.005, term_growth, term_growth + 0.005, term_growth + 0.01]
                grid = {}
                for tg in tg_grid:
                    colvals = {}
                    for wg in wacc_grid:
                        rr = dcf_value(base_fcf, growth, tg, wg, int(years), company["net_debt"], company["shares"]) if wg > tg else {"error": 1}
                        colvals[f"{wg*100:.1f}%"] = rr.get("per_share", np.nan) if "error" not in rr else np.nan
                    grid[f"{tg*100:.2f}%"] = colvals
                st.dataframe(
                    pd.DataFrame(grid).style.format(lambda v: money(v, cur, 2)).background_gradient(cmap="RdYlGn", axis=None),
                    width="stretch",
                )

    # ---- New Project ----
    with tabs[3]:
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

    st.divider()
    st.caption(f"Data via {company['source']}. For analysis and education only — not investment advice. "
               "A DCF is highly sensitive to its assumptions; review the raw figures on the Company Data tab.")


if get_script_run_ctx() is not None or __name__ == "__main__":
    main()
