"""
app.py - PrivacyAI Local Financial Advisor Dashboard
Run with: streamlit run app.py

All data stays on your device. No external API calls during runtime.
LLM inference runs 100% locally via Ollama.
"""

import streamlit as st
import json
import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from preprocess import encrypt_json, decrypt_json, encrypt_data, decrypt_data, load_key
from fetch_data import (
    prefetch_stocks, load_cached_stock, compute_stock_metrics,
    generate_pros_cons, get_cache_metadata, load_all_cached, DEFAULT_TICKERS
)
from agents import run_advisory_workflow, build_client_context, build_market_context


# --- Page Config ---
st.set_page_config(
    page_title="PrivacyAI Financial Advisor",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .privacy-badge {
        background: #065F46;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .stAlert > div {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# --- Session State Init ---
if "client_data" not in st.session_state:
    st.session_state.client_data = None
if "encrypted_data" not in st.session_state:
    st.session_state.encrypted_data = None
if "advisory_result" not in st.session_state:
    st.session_state.advisory_result = None
if "stocks_cached" not in st.session_state:
    st.session_state.stocks_cached = False


# --- Sidebar ---
with st.sidebar:
    st.markdown('<span class="privacy-badge">🔒 100% LOCAL</span>', unsafe_allow_html=True)
    st.markdown("## PrivacyAI Advisor")
    st.markdown("All data encrypted locally. No cloud. No tracking.")
    st.markdown("---")

    # Cache Status
    st.markdown("### 📊 Data Cache")
    metadata = get_cache_metadata()
    if metadata:
        st.success(f"{len(metadata)} stocks cached")
        for ticker, info in metadata.items():
            st.caption(f"{ticker}: {info.get('last_fetched', 'Unknown')[:10]}")
        st.session_state.stocks_cached = True
    else:
        st.warning("No stock data cached yet")

    if st.button("🔄 Refresh Stock Data", use_container_width=True):
        with st.spinner("Fetching stock data (one-time download)..."):
            try:
                prefetch_stocks()
                st.session_state.stocks_cached = True
                st.success("Stock data cached locally!")
                st.rerun()
            except Exception as e:
                st.error(f"Error fetching data: {e}")

    st.markdown("---")

    # Encryption Status
    st.markdown("### 🔐 Encryption")
    if st.session_state.encrypted_data:
        st.success("Client data encrypted")
    else:
        st.info("No client data loaded")

    st.markdown("---")
    st.caption("Built with Ollama + CrewAI")
    st.caption("Model: Llama 3 8B AQLM 2-bit")
    st.caption("Zero cloud dependency")


# --- Main Content ---
st.markdown('<div class="main-header">🔒 PrivacyAI Financial Advisor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Privacy-first, locally-run AI investment advisory system. Your data never leaves your device.</div>', unsafe_allow_html=True)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["📁 Client Profile", "📈 Market Data", "🤖 AI Advisory", "📋 Results"])


# --- Tab 1: Client Profile Upload ---
with tab1:
    st.header("Client Profile")
    st.markdown("Upload a simulated client JSON profile. The file will be encrypted locally upon upload.")

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Upload client profile (.json)",
            type="json",
            help="Upload a simulated client JSON file. It will be encrypted with AES-128."
        )

        if uploaded_file:
            try:
                raw_data = json.loads(uploaded_file.getvalue().decode())
                st.session_state.client_data = raw_data
                st.session_state.encrypted_data = encrypt_data(raw_data)
                st.success("✅ Client data loaded and encrypted locally.")
            except json.JSONDecodeError:
                st.error("Invalid JSON file. Please check the format.")

        # Or load existing client_profile.json
        if st.button("Load Sample Profile (client_profile.json)"):
            if os.path.exists("client_profile.json"):
                with open("client_profile.json", "r") as f:
                    raw_data = json.load(f)
                st.session_state.client_data = raw_data
                st.session_state.encrypted_data = encrypt_data(raw_data)
                st.success("✅ Sample profile loaded and encrypted.")
                st.rerun()
            else:
                st.error("client_profile.json not found in project directory.")

    with col2:
        if st.session_state.client_data:
            profile = st.session_state.client_data.get("client_profile", st.session_state.client_data)
            personal = profile.get("personal_information", {})
            financial = profile.get("financial_information", {})
            risk = profile.get("risk_profile", {})
            preferences = profile.get("investment_preferences", {})

            st.markdown("### Client Summary")
            st.markdown(f"**Name:** {personal.get('display_name', personal.get('name', 'N/A'))}")
            st.markdown(f"**Age:** {personal.get('age', 'N/A')}")
            st.markdown(f"**Location:** {personal.get('location', 'N/A')}")
            st.markdown(f"**Risk Tolerance:** {risk.get('risk_tolerance', 'N/A').upper()}")

            st.markdown("### Financial Overview")
            met1, met2, met3 = st.columns(3)
            with met1:
                nw = financial.get("net_worth", 0)
                st.metric("Net Worth", f"${nw:,.0f}")
            with met2:
                liquid = financial.get("liquid_assets", 0)
                st.metric("Liquid Assets", f"${liquid:,.0f}")
            with met3:
                avail = financial.get("available_for_investment", 0)
                st.metric("Available to Invest", f"${avail:,.0f}")

            st.markdown("### Investment Focus")
            for sector in preferences.get("specific_sectors", []):
                st.markdown(f"- {sector}")


# --- Tab 2: Market Data ---
with tab2:
    st.header("Market Data Dashboard")

    if not st.session_state.stocks_cached and not get_cache_metadata():
        st.warning("No stock data cached. Click 'Refresh Stock Data' in the sidebar to download.")
    else:
        # Metrics overview
        st.markdown("### AI Infrastructure Stock Metrics")
        metrics_data = []
        for ticker in DEFAULT_TICKERS:
            try:
                m = compute_stock_metrics(ticker)
                if "error" not in m:
                    metrics_data.append(m)
            except Exception:
                pass

        if metrics_data:
            df_metrics = pd.DataFrame(metrics_data)
            cols_display = ["ticker", "current_price", "ytd_return_pct", "annualized_volatility_pct", "52w_high", "52w_low"]
            cols_available = [c for c in cols_display if c in df_metrics.columns]
            st.dataframe(
                df_metrics[cols_available].rename(columns={
                    "ticker": "Ticker",
                    "current_price": "Price ($)",
                    "ytd_return_pct": "YTD Return (%)",
                    "annualized_volatility_pct": "Volatility (%)",
                    "52w_high": "52W High ($)",
                    "52w_low": "52W Low ($)",
                }),
                use_container_width=True,
                hide_index=True,
            )

            # YTD Return comparison chart
            st.markdown("### YTD Returns Comparison")
            fig = px.bar(
                df_metrics.sort_values("ytd_return_pct", ascending=True),
                x="ytd_return_pct",
                y="ticker",
                orientation="h",
                color="ytd_return_pct",
                color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
                labels={"ytd_return_pct": "YTD Return (%)", "ticker": ""},
            )
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Individual stock charts
        st.markdown("### Stock Price Charts")
        selected_ticker = st.selectbox("Select stock", DEFAULT_TICKERS)
        try:
            stock_df = load_cached_stock(selected_ticker)
            close_col = stock_df["Close"]
            if hasattr(close_col, "columns"):
                close_col = close_col.iloc[:, 0]

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=stock_df.index,
                y=close_col,
                mode="lines",
                name=selected_ticker,
                line=dict(color="#1E3A5F", width=2),
            ))
            fig.update_layout(
                title=f"{selected_ticker} - Closing Price",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Pros/Cons for selected stock
            pc = generate_pros_cons(selected_ticker)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### ✅ Pros")
                for p in pc.get("pros", []):
                    st.markdown(f"- {p}")
                if not pc.get("pros"):
                    st.caption("No strong pros identified from metrics alone.")
            with col2:
                st.markdown("#### ⚠️ Cons")
                for c in pc.get("cons", []):
                    st.markdown(f"- {c}")
                if not pc.get("cons"):
                    st.caption("No strong cons identified from metrics alone.")

        except FileNotFoundError:
            st.info(f"No cached data for {selected_ticker}. Refresh stock data in sidebar.")


# --- Tab 3: AI Advisory ---
with tab3:
    st.header("AI Advisory Workflow")
    st.markdown("""
    The advisory system uses three specialized AI agents running **100% locally** via Ollama:
    1. **Research Agent** — Analyzes market data and identifies trends
    2. **Risk Analyst** — Evaluates pros/cons against your risk profile  
    3. **Personal Advisor** — Creates tailored investment recommendations
    """)

    # Prerequisites check
    ready = True
    if not st.session_state.client_data:
        st.warning("⚠️ Upload a client profile in the Client Profile tab first.")
        ready = False
    if not get_cache_metadata():
        st.warning("⚠️ Cache stock data using the sidebar button first.")
        ready = False

    if ready:
        st.success("✅ Client data loaded and market data cached. Ready to run.")

        # Select tickers for analysis
        selected_tickers = st.multiselect(
            "Select stocks to analyze",
            DEFAULT_TICKERS,
            default=["NVDA", "ASML", "TSM", "AMD", "GOOGL"],
        )

        if st.button("🚀 Run AI Advisory Workflow", type="primary", use_container_width=True):
            with st.spinner("Running local AI agents... This may take a few minutes on CPU."):
                try:
                    result = run_advisory_workflow(
                        st.session_state.client_data,
                        tickers=selected_tickers,
                    )
                    st.session_state.advisory_result = str(result)
                    st.success("✅ Advisory workflow complete!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error running workflow: {e}")
                    st.info("Make sure Ollama is running (`ollama serve`) and a model is pulled.")


# --- Tab 4: Results ---
with tab4:
    st.header("Advisory Results")

    if st.session_state.advisory_result:
        st.markdown("### 📋 Personalized Investment Recommendation")
        st.markdown(st.session_state.advisory_result)

        # Export options
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "📥 Download as Text",
                data=st.session_state.advisory_result,
                file_name=f"advisory_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
            )
        with col2:
            report_json = json.dumps({
                "generated_at": datetime.now().isoformat(),
                "model": "Llama-3-8B-AQLM-2bit",
                "inference": "local",
                "cloud_calls": 0,
                "recommendation": st.session_state.advisory_result,
            }, indent=2)
            st.download_button(
                "📥 Download as JSON",
                data=report_json,
                file_name=f"advisory_report_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
            )
    else:
        st.info("No results yet. Run the AI Advisory workflow in the previous tab.")

        # Show what will happen
        st.markdown("### Workflow Overview")
        st.markdown("""
        When you run the workflow, the three AI agents will:
        
        **Step 1 — Research Agent** analyzes cached market data for your selected stocks,
        identifying top performers, risks, and sector trends.
        
        **Step 2 — Risk Analyst** evaluates each stock against the client's risk profile,
        creating a detailed pros/cons assessment with allocation suggestions.
        
        **Step 3 — Personal Advisor** synthesizes everything into a personalized
        investment plan with specific allocations, action items, and risk management.
        
        All processing happens locally. No data is transmitted externally.
        """)


# --- Footer ---
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #9CA3AF; font-size: 0.8rem;">'
    '🔒 PrivacyAI Financial Advisor | All processing runs locally via Ollama | '
    'No cloud dependencies | Data encrypted with Fernet (AES-128 CBC + HMAC-SHA256) | '
    f'Session: {datetime.now().strftime("%Y-%m-%d %H:%M")}'
    '</p>',
    unsafe_allow_html=True,
)
