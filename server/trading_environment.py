import datetime
import math
import random
import uuid
from typing import Optional

try:
    from ..models import TradingAction, TradingObservation, TradingState
except ImportError:
    from models import TradingAction, TradingObservation, TradingState

from openenv.core.env_server import Environment

# --- CONFIGURATION ---
PRIMARY_START = "2023-01-01"
PRIMARY_END = datetime.date.today().isoformat()
MIN_TRADING_DAYS = 90  # Padding for 20d MA + 30d Episode

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "SPY"]
VALID_TICKERS = set(TICKERS)
EPISODE_LENGTH = 30
INITIAL_CASH = 10_000.0
TRANSACTION_FEE = 0.001  # 0.1%

# Lower penalties so the LLM isn't "scared" to trade
INVALID_ACTION_PENALTY = -0.01 
INSUFFICIENT_FUNDS_PENALTY = -0.005

TASKS = ["beat_cash", "beat_index", "sharpe_target"]
TASK_DESCRIPTIONS = {
    "beat_cash": "Beat a simple cash benchmark — grow your portfolio above $10,000.",
    "beat_index": "Beat the SPY (S&P 500) index — generate positive Alpha.",
    "sharpe_target": "Achieve a high Sharpe ratio with controlled drawdown.",
}

# --- DATA LOADING ---
def _load_price_data():
    import yfinance as yf
    import pandas as pd
    import numpy as np

    try:
        df = yf.download(TICKERS, start=PRIMARY_START, end=PRIMARY_END, auto_adjust=True, progress=False)["Close"]
        df = df.dropna()
        if len(df) >= MIN_TRADING_DAYS:
            print(f"[ENVIRONMENT] Successfully loaded {len(df)} rows of price data.", flush=True)
            return df
    except Exception as e:
        print(f"[ENVIRONMENT] Primary yfinance download failed: {e}", flush=True)

    # Secondary fallback with a wider date range or slightly different settings
    try:
        print("[ENVIRONMENT] Attempting fallback yfinance download...", flush=True)
        df = yf.download(TICKERS, start="2022-01-01", auto_adjust=True, progress=False)["Close"]
        df = df.dropna()
        if len(df) >= MIN_TRADING_DAYS:
            return df
    except Exception as e:
        print(f"[ENVIRONMENT] Fallback download failed: {e}", flush=True)

    # FINAL SAFETY FALLBACK: Synthetic data so the server NEVER crashes during startup
    print("[ENVIRONMENT] WARNING: All data downloads failed. Using synthetic fallback data.", flush=True)
    dates = pd.date_range(start="2023-01-01", periods=100)
    data = {t: 100 + np.cumsum(np.random.normal(0, 1, 100)) for t in TICKERS}
    df = pd.DataFrame(data, index=dates)
    return df

PRICE_DATA = _load_price_data()

# --- ENVIRONMENT CLASS ---
class TradingEnvironment(Environment):
    def __init__(self):
        super().__init__()
        self._state: Optional[TradingState] = None
        self._episode_start_idx: int = 0
        self._spy_start_price: float = 0.0
        self._portfolio_value_history: list = []
        self._daily_returns: list = []
        self._peak_value: float = INITIAL_CASH

    def reset(self, seed=None, task_id=None) -> TradingObservation:
        if seed is not None:
            random.seed(seed)
        
        n = len(PRICE_DATA)
        # Ensure we have enough lookback for MA20
        min_start = 21 
        max_start = n - EPISODE_LENGTH - 1
        
        self._episode_start_idx = random.randint(min_start, max_start)
        self._spy_start_price = PRICE_DATA["SPY"].iloc[self._episode_start_idx]

        self._state = TradingState(
            episode_id=str(uuid.uuid4()),
            task_id=task_id or random.choice(TASKS),
        )
        self._portfolio_value_history = [INITIAL_CASH]
        self._daily_returns = []
        self._peak_value = INITIAL_CASH

        return self._build_observation(reward=0.0, portfolio_value=INITIAL_CASH)

    def step(self, action: TradingAction) -> TradingObservation:
        self._state.step_count += 1
        penalty = 0.0
        error_msg = None

        # 1. Validation & Logic
        if action.action_type not in ("buy", "sell", "hold"):
            penalty = INVALID_ACTION_PENALTY
            error_msg = f"Invalid action: {action.action_type}"
        elif action.ticker not in VALID_TICKERS:
            penalty = INVALID_ACTION_PENALTY
            error_msg = f"Invalid ticker: {action.ticker}"
        else:
            price = PRICE_DATA[action.ticker].iloc[self._episode_start_idx + self._state.step_count]

            if action.action_type == "buy" and action.quantity > 0:
                cost_per_share = price * (1 + TRANSACTION_FEE)
                affordable = math.floor(self._state.cash / cost_per_share)
                qty_to_buy = min(action.quantity, affordable)
                
                if qty_to_buy < action.quantity:
                    penalty = INSUFFICIENT_FUNDS_PENALTY
                    error_msg = f"Capped buy at {qty_to_buy} due to funds/fees"
                
                if qty_to_buy > 0:
                    self._state.cash -= qty_to_buy * cost_per_share
                    self._state.portfolio[action.ticker] = self._state.portfolio.get(action.ticker, 0) + qty_to_buy

            elif action.action_type == "sell" and action.quantity > 0:
                proceeds_per_share = price * (1 - TRANSACTION_FEE)
                held = self._state.portfolio.get(action.ticker, 0)
                qty_to_sell = min(action.quantity, held)
                
                if qty_to_sell < action.quantity:
                    penalty = INSUFFICIENT_FUNDS_PENALTY
                    error_msg = f"Capped sell at {qty_to_sell} shares held"
                
                if qty_to_sell > 0:
                    self._state.cash += qty_to_sell * proceeds_per_share
                    self._state.portfolio[action.ticker] -= qty_to_sell
                    if self._state.portfolio[action.ticker] <= 0:
                        del self._state.portfolio[action.ticker]

        # 2. Market Data & Alpha Reward
        idx = self._episode_start_idx + self._state.step_count
        current_prices = {t: PRICE_DATA[t].iloc[idx] for t in TICKERS}
        
        # Calculate Market Benchmark Return
        spy_prev = PRICE_DATA["SPY"].iloc[idx - 1]
        spy_return = (current_prices["SPY"] - spy_prev) / spy_prev

        # Calculate Agent Return
        holdings_val = sum(qty * current_prices[t] for t, qty in self._state.portfolio.items())
        new_portfolio_value = self._state.cash + holdings_val
        daily_return = (new_portfolio_value - self._state.portfolio_value) / self._state.portfolio_value if self._state.portfolio_value > 0 else 0
        
        # The Reward is now "Alpha" (Daily outperformance vs SPY) mapped to [0, 1]
        alpha_return = (daily_return - spy_return)
        # Scale: 1% outperformance = +0.25 (0.75), 2% = +0.5 (1.0)
        reward = 0.5 + (alpha_return * 25.0)
        reward = max(0.0, min(1.0, reward + penalty))

        # 3. State Updates
        self._state.portfolio_value = new_portfolio_value
        self._daily_returns.append(daily_return)
        self._portfolio_value_history.append(new_portfolio_value)
        if new_portfolio_value > self._peak_value: self._peak_value = new_portfolio_value
        self._state.max_drawdown = (self._peak_value - new_portfolio_value) / self._peak_value if self._peak_value > 0 else 0

        done = self._state.step_count >= EPISODE_LENGTH
        return self._build_observation(reward, new_portfolio_value, error_msg, done)

    def _build_observation(self, reward, portfolio_value, error_msg=None, done=False) -> TradingObservation:
        idx = self._episode_start_idx + self._state.step_count
        current_prices = {t: PRICE_DATA[t].iloc[idx] for t in TICKERS}
        history, ma20 = self._get_history_and_ma()
        running_score = self._compute_running_score()

        task_desc = TASK_DESCRIPTIONS.get(self._state.task_id, self._state.task_id)
        metadata = {"task_score": running_score, "error": error_msg}

        return TradingObservation(
            prices=current_prices,
            prices_ma20=ma20,
            price_history=history,
            portfolio=dict(self._state.portfolio),
            cash=self._state.cash,
            portfolio_value=portfolio_value,
            step=self._state.step_count,
            total_steps=EPISODE_LENGTH,
            task_id=self._state.task_id,
            task_description=task_desc,
            running_score=running_score,
            reward=float(reward),
            done=done,
            metadata=metadata,
        )

    def _get_history_and_ma(self) -> tuple[dict, dict]:
        history, ma20 = {}, {}
        end_idx = self._episode_start_idx + self._state.step_count
        for ticker in TICKERS:
            # Lookback for 20-day MA requires 21 points
            start_idx = max(0, end_idx - 21)
            prices = [float(PRICE_DATA[ticker].iloc[i]) for i in range(start_idx, end_idx + 1)]
            history[ticker] = prices[-21:]
            if len(prices) >= 21:
                ma20[ticker] = sum(prices[-21:-1]) / 20 # Mean of previous 20 days
            else:
                ma20[ticker] = prices[0]
        return history, ma20

    def _compute_running_score(self) -> float:
        if self._state.task_id == "beat_cash":
            return max(0.0, min(1.0, (self._state.portfolio_value - INITIAL_CASH) / 1000))
        elif self._state.task_id == "beat_index":
            idx = self._episode_start_idx + self._state.step_count
            spy_ret = (PRICE_DATA["SPY"].iloc[idx] - self._spy_start_price) / self._spy_start_price
            agent_ret = (self._state.portfolio_value - INITIAL_CASH) / INITIAL_CASH
            return max(0.0, min(1.0, 0.5 + (agent_ret - spy_ret) * 5))
        elif self._state.task_id == "sharpe_target":
            if len(self._daily_returns) < 5: return 0.0
            mean = sum(self._daily_returns) / len(self._daily_returns)
            std = math.sqrt(sum((r - mean)**2 for r in self._daily_returns)/len(self._daily_returns)) + 1e-9
            sharpe = (mean / std) * math.sqrt(252)
            s_score = max(0.0, min(1.0, sharpe / 2.0))
            d_score = max(0.0, 1.0 - self._state.max_drawdown / 0.15)
            return 0.7 * s_score + 0.3 * d_score
        return 0.0

    @property
    def state(self) -> TradingState:
        return self._state