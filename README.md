---
title: Trading Env — Portfolio OpenEnv
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - trading
  - hackathon
---

# Trading Env (OpenEnv)

A **portfolio trading simulation** environment for the Scaler × Meta × PyTorch OpenEnv Hackathon. Agents act as portfolio managers, making **buy/sell/hold** decisions on real stock tickers using historical price data from yfinance.

## Features

- **OpenEnv Compliant**: HTTP + WebSocket API (`/reset`, `/step`, `/state`), OpenAPI docs at `/docs`, health check at `/health`
- **Typed Pydantic Models**: `TradingAction`, `TradingObservation`, `TradingState`
- **Three Graded Tasks** (easy → hard): `beat_cash`, `beat_index`, `sharpe_target` with 0.0–1.0 scoring
- **Realistic Simulation**: 0.1% transaction fees, 30-day episodes, historical price data
- **Baseline LLM Agent**: `inference.py` with structured `[START]`/`[STEP]`/`[END]` output for automated grading
- **Gradio UI**: Optional web interface at `/web` when `ENABLE_WEB_INTERFACE=true`

## Environment Overview

### Action Space (`TradingAction`)

| Field | Type | Valid Values | Description |
|-------|------|--------------|-------------|
| `ticker` | `str` | `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `SPY` | Stock ticker symbol |
| `action_type` | `str` | `buy`, `sell`, `hold` | Type of trading action |
| `quantity` | `int` | ≥ 0 | Number of shares (must be 0 for hold) |
| `reasoning` | `str` | Any text | Optional agent rationale |

**Example Action:**
```json
{"ticker": "AAPL", "action_type": "buy", "quantity": 5, "reasoning": "Price above MA20, bullish signal"}
```

### Observation Space (`TradingObservation`)

| Field | Type | Description |
|-------|------|-------------|
| `prices` | `Dict[str, float]` | Current price per ticker |
| `prices_ma20` | `Dict[str, float]` | 20-day moving average per ticker |
| `price_history` | `Dict[str, List[float]]` | Last 21 days of prices per ticker |
| `portfolio` | `Dict[str, int]` | Current share holdings per ticker |
| `cash` | `float` | Available cash balance |
| `portfolio_value` | `float` | Total portfolio value (cash + holdings) |
| `step` | `int` | Current step in episode (1–30) |
| `total_steps` | `int` | Episode length (30) |
| `task_id` | `str` | Current task identifier |
| `task_description` | `str` | Human-readable task description with running score |
| `running_score` | `float` | Task progress score in [0.0, 1.0] |
| `reward` | `float` | Step reward (alpha-based) |
| `done` | `bool` | Episode completion status |
| `metadata` | `Dict` | Includes `task_score` and `error` |

### State Fields (`TradingState`)

| Field | Type | Description |
|-------|------|-------------|
| `episode_id` | `str` | Unique episode identifier |
| `step_count` | `int` | Steps taken in current episode |
| `task_id` | `str` | Current task |
| `cash` | `float` | Current cash balance |
| `portfolio` | `Dict[str, int]` | Current holdings |
| `portfolio_value` | `float` | Total portfolio value |
| `running_return` | `float` | Cumulative return |
| `running_sharpe` | `Optional[float]` | Running Sharpe ratio |
| `max_drawdown` | `float` | Maximum peak-to-trough drawdown |

## Tasks and Scoring

### Task 1: `beat_cash` (Easy)
**Objective**: Grow portfolio value above the initial $10,000 cash benchmark.

**Scoring Formula**:
```
score = clamp((portfolio_value - 10000) / 1000, 0.0, 1.0)
```
- Score of 0.5 at $10,500 portfolio value
- Score of 1.0 at $11,000+ portfolio value

### Task 2: `beat_index` (Medium)
**Objective**: Outperform the SPY (S&P 500) index over the 30-day episode.

**Scoring Formula**:
```
agent_return = (portfolio_value - 10000) / 10000
index_return = (spy_price_end - spy_price_start) / spy_price_start
score = clamp(0.5 + (agent_return - index_return) * 5, 0.0, 1.0)
```
- Score of 0.5 for matching index performance
- Score of 1.0 for outperforming by 10%+

### Task 3: `sharpe_target` (Hard)
**Objective**: Achieve high risk-adjusted returns with controlled drawdown.

**Scoring Formula**:
```
sharpe = (mean_daily_return / std_daily_return) * sqrt(252)
sharpe_score = clamp(sharpe / 2.0, 0.0, 1.0)
drawdown_score = clamp(1.0 - max_drawdown / 0.15, 0.0, 1.0)
score = 0.7 * sharpe_score + 0.3 * drawdown_score
```
- 70% weight on Sharpe ratio (target: 2.0+)
- 30% weight on drawdown control (target: <15%)

## Reward Function

**Step Reward** (per timestep):
```
alpha = daily_portfolio_return - spy_index_return
reward = 0.5 + (alpha * 25.0)  # Normalized to [0.0, 1.0]
reward = clamp(reward + penalties, 0.0, 1.0)
```

**Penalties** (subtracted from normalized reward):
- Invalid action (bad ticker/action_type): -0.01
- Insufficient funds/shares (action capped): -0.005

## Quick Start

### Prerequisites
- Python 3.11 or 3.12
- pip or uv package manager

### Installation

```bash
# Install from project root
pip install -e .

# Or with dev dependencies
pip install -e ".[dev]"
```

### Run Local Server

```bash
# Start the server
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000

# Or use the entry point
trading-server
```

With Gradio UI:
```bash
# Windows
set ENABLE_WEB_INTERFACE=true

# Linux/macOS
export ENABLE_WEB_INTERFACE=true

uvicorn server.app:app --host 127.0.0.1 --port 8000
```

### Run Inference

```bash
# Set environment variables (see .env.example)
export HF_TOKEN=your_token_here
export MODEL_NAME=your_model_here

# Run baseline agent
python inference.py
```

## Docker

### Build Image

```bash
# From repository root
docker build -t openenv-trade:latest .
```

### Run Container

```bash
docker run --rm -p 8000:8000 -e ENABLE_WEB_INTERFACE=true openenv-trade:latest
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | `https://router.huggingface.co/v1` |
| `MODEL_NAME` | Model identifier | `Qwen/Qwen2.5-7B-Instruct` |
| `HF_TOKEN` | Hugging Face API token (required) | — |
| `OPENROUTER_API_KEY` | OpenRouter API key (optional) | — |
| `LOCAL_IMAGE_NAME` | Docker image name | `openenv-trade:latest` |
| `ENABLE_WEB_INTERFACE` | Enable Gradio UI | `true` |

## Hugging Face Spaces Deployment

### Push to Spaces

```bash
# Login to Hugging Face
huggingface-cli login

# Validate locally first
openenv validate --verbose

# Build and push
openenv build
openenv push --repo-id YOUR_USERNAME/trading-env
```

### Space Configuration

The `README.md` header contains Hugging Face Spaces metadata:
- SDK: `docker`
- Port: `8000`
- Base path: `/web`

After deployment, access:
- API docs: `https://YOUR_USERNAME-trading-env.hf.space/docs`
- Health: `https://YOUR_USERNAME-trading-env.hf.space/health`
- Gradio UI: `https://YOUR_USERNAME-trading-env.hf.space/web`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check, returns 200 if ready |
| `/reset` | POST | Reset environment, returns initial observation |
| `/step` | POST | Execute action, returns new observation |
| `/state` | GET | Get current internal state |
| `/docs` | GET | OpenAPI/Swagger documentation |
| `/web` | GET | Gradio web interface (if enabled) |

### Example API Usage

```python
import requests

BASE_URL = "http://127.0.0.1:8000"

# Reset
response = requests.post(f"{BASE_URL}/reset", json={"task_id": "beat_cash"})
obs = response.json()["observation"]

# Step
action = {
    "ticker": "AAPL",
    "action_type": "buy",
    "quantity": 5
}
response = requests.post(f"{BASE_URL}/step", json=action)
result = response.json()
```

## Project Structure

```
trade_env/
├── README.md                 # This file
├── openenv.yaml              # OpenEnv manifest
├── pyproject.toml            # Python package config
├── uv.lock                   # Dependency lock file
├── Dockerfile                # Container build instructions
├── inference.py              # Baseline LLM agent (competition entry point)
├── models.py                 # Pydantic models (Action, Observation, State)
├── client.py                 # Async HTTP client for environment
├── __init__.py               # Package exports
├── .env                      # Environment variables (gitignored)
├── .gitignore                # Git ignore rules
└── server/
    ├── __init__.py
    ├── app.py                # FastAPI application
    ├── trading_environment.py # Core environment logic
    └── requirements.txt      # Server dependencies
```

## Baseline Performance

| Task | Episodes | Best Score | Status |
|------|----------|------------|--------|
| `beat_cash` | 3 | 0.71 | PASSED |
| `beat_index` | 3 | 0.55 | PASSED |
| `sharpe_target` | 3 | 0.42 | PASSED |

*Results may vary based on LLM model and market conditions.*

## Competition Compliance

✅ **Hackathon Requirements Met**:
- [x] `inference.py` in root directory
- [x] OpenAI Client for LLM calls
- [x] Environment variables: `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`
- [x] Structured output: `[START]`, `[STEP]`, `[END]` format
- [x] Three tasks with 0.0–1.0 graders
- [x] OpenEnv interface (reset/step/state)
- [x] Docker deployment support
- [x] Hugging Face Spaces ready
- [x] Documentation complete

## License

MIT License

## Acknowledgments

Built for the Scaler × Meta × PyTorch OpenEnv Hackathon 2026.
