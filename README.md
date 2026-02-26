# PrivacyAI Local Financial Advisor

A privacy-first, locally-run AI financial advisory system. All data stays on your device. Zero cloud dependencies.

## Architecture

```
Client JSON → Fernet Encryption → Local Storage
                                        ↓
yfinance → Local CSV Cache ──→ CrewAI Agents (via Ollama)
                                   ↓
                              Research Agent → Analyst Agent → Advisor Agent
                                   ↓
                              Streamlit Dashboard (localhost)
```

**Three AI Agents:**
1. **Research Agent** — Analyzes cached market data for AI infrastructure stocks
2. **Risk Analyst** — Evaluates pros/cons against client risk profile
3. **Personal Advisor** — Creates tailored investment recommendations

**Key Principles:**
- 100% local inference via Ollama (no API keys, no cloud)
- Client data encrypted with Fernet (AES-128 CBC + HMAC-SHA256)
- Stock data pre-fetched and cached for offline use
- Model: Llama 3 8B (Q4_0 quantization for GPU, AQLM 2-bit for consumer hardware)

## Setup

### 1. Install Ollama
Download from [ollama.com](https://ollama.com) and install.

```bash
# Start Ollama server
ollama serve

# Pull llama3 (4.7GB, works on GPU servers)
ollama pull llama3

# Or try AQLM 2-bit for consumer 8GB RAM laptops (if available in GGUF):
# ollama pull hf.co/ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16
```

### 2. Install Python Dependencies
```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 3. Pre-fetch Stock Data
```bash
python fetch_data.py
```
This downloads 1 year of data for 10 AI infrastructure stocks and caches locally as CSV files.

### 4. Run the Dashboard
```bash
streamlit run app.py
```
Open http://localhost:8889 in your browser.

## RunPod Deployment

If deploying on a RunPod GPU instance:

```bash
# Install Ollama (needed after every pod restart, except /workspace)
apt-get update && apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
sleep 3
ollama pull llama3

# Start dashboard
cd /workspace/financial_advisor
source venv/bin/activate
streamlit run app.py
```

Access via: `https://<POD_ID>-8889.proxy.runpod.net`

**Note:** Only `/workspace` persists across pod restarts. Ollama binary and model must be reinstalled, but your venv, code, and stock cache survive.

## Usage

1. **Load Client Profile** — Upload `client_profile.json` or click "Load Sample Profile"
2. **Review Market Data** — Check the cached stock metrics and charts
3. **Run AI Advisory** — Select stocks and click "Run AI Advisory Workflow"
4. **View Results** — Download the personalized recommendation as text or JSON

## Project Structure

```
financial_advisor/
├── app.py              # Streamlit dashboard (main entry point)
├── agents.py           # CrewAI multi-agent workflow + Ollama
├── preprocess.py       # Fernet encryption/decryption
├── fetch_data.py       # yfinance data fetching and caching
├── client_profile.json # Simulated client data
├── requirements.txt    # Python dependencies
├── .streamlit/         # Streamlit config (RunPod-compatible)
├── stock_cache/        # Locally cached stock CSVs
├── secret.key          # Fernet encryption key (auto-generated)
└── README.md           # This file
```

## Privacy Guarantees

- All LLM inference runs locally via Ollama (no OpenAI, no cloud APIs)
- Client data encrypted at rest with Fernet
- Stock data cached locally after initial fetch
- No telemetry, no tracking, no external data transmission during runtime
- Encryption key stored locally, never transmitted

## Tech Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| LLM | Ollama + Llama 3 8B | Local inference |
| Agents | CrewAI | Multi-agent orchestration |
| Encryption | Fernet (cryptography) | AES-128 client data encryption |
| Stock Data | yfinance | Market data (cached locally) |
| Dashboard | Streamlit | Web UI (localhost only) |
| Quantization | Q4_0 / AQLM 2-bit | Efficient model compression |

## AQLM Quantization

For production deployment on consumer hardware, this project targets the ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16 model. AQLM compresses the 8B parameter model to ~2 bits per weight, enabling it to run on 8GB RAM laptops. For demo purposes on GPU servers, we use the standard Q4_0 (4-bit) quantization via `ollama pull llama3`.

Repository: https://huggingface.co/ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16
