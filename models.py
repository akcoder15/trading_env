from typing import Dict, List, Optional
from pydantic import Field
from openenv.core.env_server.types import Action, Observation, State

class TradingAction(Action):
    ticker: str = "AAPL"        # must be in ["AAPL","MSFT","GOOGL","AMZN","SPY"]
    action_type: str = "hold"   # "buy" | "sell" | "hold"
    quantity: int = 0            # shares; must be 0 for hold
    reasoning: str = ""         # free-text rationale from the agent

    def to_cmd(self):
        if self.action_type == "hold":
            return "hold()"
        return f"{self.action_type}('{self.ticker}', {self.quantity})"

class TradingObservation(Observation):
    prices: Dict[str, float] = Field(default_factory=dict)
    prices_ma20: Dict[str, float] = Field(default_factory=dict)
    price_history: Dict[str, List[float]] = Field(default_factory=dict)
    portfolio: Dict[str, int] = Field(default_factory=dict)
    cash: float = 10000.0
    portfolio_value: float = 10000.0
    step: int = 0
    total_steps: int = 30
    task_id: str = ""
    task_description: str = ""
    running_score: float = 0.0

class TradingState(State):
    episode_id: Optional[str] = None
    step_count: int = 0
    task_id: str = ""
    cash: float = 10000.0
    portfolio: Dict[str, int] = Field(default_factory=dict)
    portfolio_value: float = 10000.0
    running_return: float = 0.0
    running_sharpe: Optional[float] = None
    max_drawdown: float = 0.0