"""
agents.py - Multi-Agent Financial Advisor Workflow
Uses CrewAI for orchestration + Ollama for 100% local LLM inference.
Model: AQLM-quantized Llama 3 8B (2-bit, runs on 8GB RAM)

Pull the model first:
  ollama pull hf.co/ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16
  
Or use standard llama3 if AQLM isn't available:
  ollama pull llama3
"""

import json
from crewai import Agent, Task, Crew, Process
from langchain_ollama import OllamaLLM
from fetch_data import generate_pros_cons, load_cached_stock, compute_stock_metrics, DEFAULT_TICKERS
from preprocess import decrypt_json, decrypt_data


# --- Model Configuration ---
# Try AQLM quantized model first, fall back to standard llama3
AQLM_MODEL = "hf.co/ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16"
FALLBACK_MODEL = "llama3"


def get_llm(model=None):
    """Initialize the local LLM via Ollama."""
    if model is None:
        model = AQLM_MODEL
    try:
        llm = OllamaLLM(model=model, temperature=0.3)
        # Test with a simple call
        llm.invoke("Hello")
        return llm
    except Exception:
        print(f"Model {model} not available. Trying fallback: {FALLBACK_MODEL}")
        return OllamaLLM(model=FALLBACK_MODEL, temperature=0.3)


def build_market_context(tickers=None):
    """
    Build market data context string from cached stock data.
    Used as input for the agents.
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    context_parts = []
    for ticker in tickers:
        try:
            data = generate_pros_cons(ticker)
            if "error" not in data:
                section = f"""
--- {ticker} ---
Current Price: ${data['current_price']}
YTD Return: {data['ytd_return_pct']}%
52-Week High: ${data['52w_high']} | Low: ${data['52w_low']}
Annualized Volatility: {data['annualized_volatility_pct']}%
Pros: {', '.join(data['pros']) if data['pros'] else 'None identified'}
Cons: {', '.join(data['cons']) if data['cons'] else 'None identified'}
"""
                context_parts.append(section)
        except Exception as e:
            context_parts.append(f"\n--- {ticker} ---\nData unavailable: {e}\n")

    return "\n".join(context_parts)


def build_client_context(client_data):
    """Extract key client info into a readable context string."""
    profile = client_data.get("client_profile", client_data)

    # Extract relevant fields
    personal = profile.get("personal_information", {})
    financial = profile.get("financial_information", {})
    preferences = profile.get("investment_preferences", {})
    risk = profile.get("risk_profile", {})

    context = f"""
CLIENT PROFILE:
Name: {personal.get('display_name', personal.get('name', 'Unknown'))}
Age: {personal.get('age', 'Unknown')}
Location: {personal.get('location', 'Unknown')}
Occupation: {personal.get('occupation', 'Unknown')}

FINANCIAL OVERVIEW:
Net Worth: ${financial.get('net_worth', 'Unknown'):,}
Liquid Assets: ${financial.get('liquid_assets', 'Unknown'):,}
Available for Investment: ${financial.get('available_for_investment', 'Unknown'):,}
Annual Income: {financial.get('annual_income', 'Unknown')}

Goals: {', '.join(financial.get('financial_goals', ['Not specified']))}

INVESTMENT PREFERENCES:
Primary Focus: {preferences.get('primary_focus', 'Not specified')}
Sectors: {', '.join(preferences.get('specific_sectors', ['Not specified']))}
Style: {preferences.get('investment_style', 'Not specified')}
Time Horizon: {preferences.get('time_horizon', 'Not specified')}
Exclusions: {preferences.get('exclusions', 'None')}

RISK PROFILE:
Risk Tolerance: {risk.get('risk_tolerance', 'Unknown')} (Score: {risk.get('risk_assessment', 'N/A')})
"""
    return context


def create_crew(llm):
    """Create the multi-agent financial advisor crew."""

    research_agent = Agent(
        role="Market Research Analyst",
        goal="Analyze current market data for AI infrastructure stocks and identify key trends, opportunities, and risks",
        backstory="""You are a senior market research analyst specializing in AI infrastructure 
        investments. You have deep expertise in semiconductors (ASML, TSMC, NVIDIA), data centers 
        (Equinix, Digital Realty), and AI platform companies. You focus on quantitative metrics 
        and data-driven analysis. All your data comes from locally cached sources for privacy.""",
        llm=llm,
        verbose=True,
    )

    analyst_agent = Agent(
        role="Risk and Portfolio Analyst",
        goal="Evaluate pros/cons of investment opportunities and assess portfolio risk based on client risk tolerance",
        backstory="""You are a quantitative portfolio analyst with expertise in risk management. 
        You evaluate investments using metrics like volatility, Sharpe ratios, and correlation 
        analysis. You specialize in matching portfolio construction to client risk profiles. 
        You always consider both upside potential and downside risks, including geopolitical 
        factors affecting AI supply chains (e.g., US-China tensions on TSMC).""",
        llm=llm,
        verbose=True,
    )

    advisor_agent = Agent(
        role="Personal Financial Advisor",
        goal="Create personalized investment recommendations tailored to the client profile, goals, and risk tolerance",
        backstory="""You are a fiduciary financial advisor who always puts client interests first. 
        You create actionable investment plans with specific allocation percentages, entry points, 
        and risk management strategies. You communicate clearly without jargon and always explain 
        your reasoning. You consider tax implications and time horizons in your recommendations.
        Important: High risk tolerance does not mean reckless advice.""",
        llm=llm,
        verbose=True,
    )

    return research_agent, analyst_agent, advisor_agent


def run_advisory_workflow(client_data, tickers=None):
    """
    Execute the full advisory workflow:
    1. Research Agent analyzes market data
    2. Analyst Agent evaluates pros/cons and risk
    3. Advisor Agent creates personalized recommendations
    
    Returns the final advisory output.
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    llm = get_llm()
    research_agent, analyst_agent, advisor_agent = create_crew(llm)

    # Build context
    market_context = build_market_context(tickers)
    client_context = build_client_context(client_data)

    research_task = Task(
        description=f"""Analyze the following market data for AI infrastructure stocks. 
Identify the top opportunities and key risks based on the metrics provided.
Focus on growth trends, volatility patterns, and sector-specific factors.

MARKET DATA:
{market_context}

Provide a structured analysis with:
1. Top 3 strongest performers and why
2. Top 3 riskiest positions and why
3. Key sector trends you observe
4. Any red flags or concerns""",
        expected_output="A structured market analysis report with top performers, risks, trends, and concerns.",
        agent=research_agent,
    )

    analyst_task = Task(
        description=f"""Using the research analysis provided, evaluate the investment opportunities 
against this client's risk profile:

{client_context}

Create a detailed pros/cons assessment for each recommended stock. Consider:
1. How each stock aligns with the client's risk tolerance and goals
2. Portfolio diversification across AI sub-sectors
3. Geopolitical risks (especially for TSMC/ASML re: US-China)
4. Suggested allocation percentages that match the client's risk profile
5. Specific entry/exit considerations""",
        expected_output="A detailed pros/cons portfolio assessment with allocation recommendations matching the client profile.",
        agent=analyst_agent,
    )

    advisor_task = Task(
        description=f"""Based on the research and risk analysis, create a personalized investment 
recommendation for this client:

{client_context}

Deliver:
1. A clear portfolio allocation plan with specific percentages per stock
2. A summary of why this plan fits their specific goals and risk tolerance
3. Key actions the client should take (buy/hold/watch list)
4. Risk management recommendations (stop-losses, rebalancing schedule)
5. A brief disclaimer about market risks

Keep the language clear and professional. This is a fiduciary recommendation.""",
        expected_output="A complete personalized investment recommendation with allocations, rationale, actions, and risk management.",
        agent=advisor_agent,
    )

    crew = Crew(
        agents=[research_agent, analyst_agent, advisor_agent],
        tasks=[research_task, analyst_task, advisor_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    return result


if __name__ == "__main__":
    import json

    with open("client_profile.json", "r") as f:
        client_data = json.load(f)

    print("Starting advisory workflow...")
    result = run_advisory_workflow(client_data)
    print("\n" + "=" * 60)
    print("FINAL ADVISORY OUTPUT:")
    print("=" * 60)
    print(result)
