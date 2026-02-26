"""
fetch_data.py - Stock Data Fetching and Local Caching Module
Pre-fetches yfinance data for offline use. No runtime API calls needed after initial cache.
"""

import yfinance as yf
import pandas as pd
import os
import json
from datetime import datetime


CACHE_DIR = "./stock_cache"
METADATA_FILE = os.path.join(CACHE_DIR, "cache_metadata.json")

# Default tickers aligned with PrivacyAI investor profile: AI infrastructure stocks
DEFAULT_TICKERS = [
    "NVDA",   # NVIDIA - GPU/AI chips
    "ASML",   # ASML - Lithography machines
    "TSM",    # TSMC - Chip fabrication
    "AMD",    # AMD - AI processors
    "GOOGL",  # Alphabet - AI/Cloud
    "MSFT",   # Microsoft - AI/Cloud
    "EQIX",   # Equinix - Data centers
    "DLR",    # Digital Realty - Data centers
    "AAPL",   # Apple - Consumer AI
    "META",   # Meta - AI infrastructure
]


def prefetch_stocks(tickers=None, period="1y"):
    """
    Fetch and cache stock data locally as CSV files.
    Run this once (or periodically) to populate the cache.
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    os.makedirs(CACHE_DIR, exist_ok=True)
    metadata = {}
    results = {}

    for ticker in tickers:
        try:
            print(f"Fetching {ticker}...")
            data = yf.download(ticker, period=period, progress=False)
            if not data.empty:
                csv_path = os.path.join(CACHE_DIR, f"{ticker}.csv")
                data.to_csv(csv_path)
                metadata[ticker] = {
                    "last_fetched": datetime.now().isoformat(),
                    "rows": len(data),
                    "period": period,
                    "start_date": str(data.index[0].date()),
                    "end_date": str(data.index[-1].date()),
                }
                results[ticker] = data
                print(f"  Cached {len(data)} rows for {ticker}")
            else:
                print(f"  WARNING: No data returned for {ticker}")
        except Exception as e:
            print(f"  ERROR fetching {ticker}: {e}")

    # Save metadata
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nCached {len(results)} tickers to {CACHE_DIR}/")
    return results


def load_cached_stock(ticker):
    """
    Load a single stock's cached data from CSV.
    Returns a pandas DataFrame.
    Handles newer yfinance (v1.2+) multi-row header format.
    """
    path = os.path.join(CACHE_DIR, f"{ticker}.csv")
    if os.path.exists(path):
        with open(path, "r") as f:
            first_line = f.readline().strip()
        if first_line.startswith("Price,"):
            # New yfinance format: Row 1=Price, Row 2=Ticker, Row 3=Date, Data starts Row 4
            df = pd.read_csv(path, skiprows=3, header=None,
                           names=["Date","Close","High","Low","Open","Volume"])
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        else:
            # Old format
            df = pd.read_csv(path, index_col="Date", parse_dates=True)
        return df
    else:
        raise FileNotFoundError(
            f"No cached data for {ticker}. Run prefetch_stocks() first."
        )


def load_all_cached():
    """Load all cached stock data. Returns dict of {ticker: DataFrame}."""
    stocks = {}
    if not os.path.exists(CACHE_DIR):
        return stocks

    for file in os.listdir(CACHE_DIR):
        if file.endswith(".csv"):
            ticker = file.replace(".csv", "")
            try:
                stocks[ticker] = load_cached_stock(ticker)
            except Exception:
                pass
    return stocks


def get_cache_metadata():
    """Get metadata about cached stocks (last fetched, date ranges, etc.)."""
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, "r") as f:
            return json.load(f)
    return {}


def compute_stock_metrics(ticker):
    """
    Compute key metrics for a cached stock.
    Returns dict with growth, volatility, and price info.
    """
    try:
        df = load_cached_stock(ticker)
    except FileNotFoundError:
        return {"error": f"No cached data for {ticker}"}

    close = df["Close"]
    if hasattr(close, "columns"):
        close = close.iloc[:, 0]

    current_price = float(close.iloc[-1])
    start_price = float(close.iloc[0])
    high_52w = float(close.max())
    low_52w = float(close.min())
    returns = close.pct_change().dropna()
    avg_daily_return = float(returns.mean())
    volatility = float(returns.std())
    ytd_return = (current_price - start_price) / start_price * 100

    return {
        "ticker": ticker,
        "current_price": round(current_price, 2),
        "52w_high": round(high_52w, 2),
        "52w_low": round(low_52w, 2),
        "ytd_return_pct": round(ytd_return, 2),
        "avg_daily_return_pct": round(avg_daily_return * 100, 4),
        "daily_volatility_pct": round(volatility * 100, 4),
        "annualized_volatility_pct": round(volatility * (252 ** 0.5) * 100, 2),
        "data_points": len(df),
    }


def generate_pros_cons(ticker):
    """
    Generate basic pros/cons based on computed metrics.
    Used as context for the AI agents.
    """
    metrics = compute_stock_metrics(ticker)
    if "error" in metrics:
        return metrics

    pros = []
    cons = []

    if metrics["ytd_return_pct"] > 20:
        pros.append(f"Strong growth: {metrics['ytd_return_pct']}% YTD return")
    elif metrics["ytd_return_pct"] > 0:
        pros.append(f"Positive growth: {metrics['ytd_return_pct']}% YTD return")
    else:
        cons.append(f"Negative YTD return: {metrics['ytd_return_pct']}%")

    if metrics["annualized_volatility_pct"] > 40:
        cons.append(f"High volatility: {metrics['annualized_volatility_pct']}% annualized")
    elif metrics["annualized_volatility_pct"] < 20:
        pros.append(f"Low volatility: {metrics['annualized_volatility_pct']}% annualized")

    price_position = (metrics["current_price"] - metrics["52w_low"]) / (metrics["52w_high"] - metrics["52w_low"]) * 100
    if price_position > 90:
        cons.append(f"Trading near 52-week high (top {100-price_position:.0f}% of range)")
    elif price_position < 20:
        pros.append(f"Trading near 52-week low (potential entry point)")

    metrics["pros"] = pros
    metrics["cons"] = cons
    return metrics


if __name__ == "__main__":
    print("Prefetching stock data for AI infrastructure tickers...")
    prefetch_stocks()
    print("\nComputing metrics for NVDA:")
    metrics = generate_pros_cons("NVDA")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
