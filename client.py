from typing import Any, Dict, Optional

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

try:
    from .models import TradingAction, TradingObservation, TradingState
except ImportError:
    from models import TradingAction, TradingObservation, TradingState


class TradingEnv(EnvClient[TradingAction, TradingObservation, TradingState]):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._last_info: Dict[str, Any] = {}
        # Increase message timeout to 5 minutes for model inference
        object.__setattr__(self, "_message_timeout", 300.0)

    def _step_payload(self, action: TradingAction) -> dict:
        return {
            "ticker": action.ticker,
            "action_type": action.action_type,
            "quantity": action.quantity,
        }

    def _parse_result(self, data: dict) -> StepResult[TradingObservation]:
        obs = TradingObservation(**data["observation"])
        # OpenEnv HTTP/WS payloads use top-level reward/done; extras live in obs.metadata
        self._last_info = {**obs.metadata, **data.get("info", {})}
        return StepResult(
            observation=obs,
            reward=data["reward"],
            done=data["done"],
        )

    def _parse_state(self, data: dict) -> TradingState:
        return TradingState(**data)

    @property
    def last_info(self) -> Dict[str, Any]:
        return self._last_info
