import asyncio
import json
import os
import sys
import textwrap
import time
from typing import List, Optional

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from openai import OpenAI
from models import TradingAction
from client import TradingEnv

load_dotenv()

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME", "openenv-trade:latest")
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable is required")

API_KEY = HF_TOKEN
API_BASE_URL = os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen/qwen-2.5-72b-instruct")

BENCHMARK = "trading_env"
MAX_STEPS = 30
TEMPERATURE = 0.7
MAX_TOKENS = 1024
SUCCESS_SCORE_THRESHOLD = 0.4

SYSTEM_PROMPT = textwrap.dedent(
    """\
    You are a Senior Strategic Portfolio Manager. Your mission is to maximize Alpha through disciplined technical execution. 

    CORE DIRECTIVES:
    1. Trend Following: Your primary signal is Price vs. the 20-day Moving Average (MA20).
    2. Fee Awareness: You are aware of the 0.1% transaction fee hurdle.

    RESPONSE FORMAT:
    Return a single JSON object with the following fields:
    {"ticker": "SPY", "action_type": "buy", "quantity": 5}
    """
)


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int, action: str, reward: float, done: bool, error: Optional[str]
) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def build_user_prompt(
    obs, step: int, history: list, rolling_context: Optional[str]
) -> str:
    prices_lines = []
    for ticker, price in sorted(obs.prices.items()):
        ma20 = obs.prices_ma20.get(ticker, price)
        diff = ((price - ma20) / ma20) * 100
        
        # MECHANICAL SIMPLIFICATION:
        # 1. Clear Signal Labeling
        signal = "BUY SIGNAL (Price > MA20)" if price > ma20 else "SELL/AVOID SIGNAL (Price < MA20)"
        
        # 2. Arithmetic Offload (Affordability calculation including 0.1% fee)
        max_affordable = int(obs.cash // (price * 1.001))
        
        # 3. Compact Context (5-Day Trend)
        hist = obs.price_history.get(ticker, [price])[-5:]
        hist_str = ",".join([f"{p:.1f}" for p in hist])
        
        prices_lines.append(f"  {ticker}: ${price:.2f} | {signal} | {diff:+.2f}% dev.")
        prices_lines.append(f"    - Max Affordable: {max_affordable} shares")
        prices_lines.append(f"    - Trend [5d]: [{hist_str}]")

    holdings_parts = []
    for t, qty in sorted(obs.portfolio.items()):
        if qty > 0:
            holdings_parts.append(f"{t} x{qty}")

    holdings_str = ", ".join(holdings_parts) if holdings_parts else "none"

    recent_lines = []
    for entry in history[-4:]:
        recent_lines.append(
            f"  Step {entry['step']}: {entry['action']} → port value ${entry['value']:.2f}"
        )
    recent_str = "\n".join(recent_lines) if recent_lines else "  (no history yet)"

    return textwrap.dedent(
        f"""\
        Step: {step}/{obs.total_steps}
        Task: {obs.task_id}
        Environment: {BENCHMARK}
        
        FINANCIAL STATUS:
        - Portfolio Value: ${obs.portfolio_value:.2f}
        - Cash Balance: ${obs.cash:.2f}
        - Current Holdings: {holdings_str}
        
        MARKET DATA & SIGNALS:
        {chr(10).join(prices_lines)}

        RECENT HISTORY:
        {recent_str}

        DECISION:
        Analyze the signals vs. your current holdings. Maximize Alpha.
        """
    )


def _get_model_action_sync(
    client: OpenAI, obs, step: int, history: list, rolling_context: Optional[str]
) -> TradingAction:
    max_retries = 3
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_user_prompt(obs, step, history, rolling_context),
                    },
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
            )
            text = completion.choices[0].message.content or ""
            # Robust Regex-based JSON Extraction
            import re
            # Find the first '{' and the last '}' to extract the main JSON block
            match = re.search(r"\{.*\}", text, re.DOTALL)
            
            if match:
                json_str = match.group(0)
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    # Basic cleanup: remove common markdown-related trash
                    json_str = json_str.strip()
                    data = json.loads(json_str)
            else:
                raise ValueError("No JSON block found in response")
                
            return TradingAction(**data)
        except Exception as exc:
            if "429" in str(exc) and attempt < max_retries - 1:
                wait_time = 2 ** (attempt + 2)  # 4s, 8s backoff
                time.sleep(wait_time)
                continue
            
            return TradingAction(
                ticker="AAPL", action_type="hold", quantity=0, reasoning=f"API/Parse Error: {exc}"
            )


async def get_model_action(
    client: OpenAI, obs, step: int, history: list, rolling_context: Optional[str]
) -> TradingAction:
    """Run the OpenAI call in a thread so the asyncio loop can handle WebSocket pings."""
    return await asyncio.to_thread(
        _get_model_action_sync, client, obs, step, history, rolling_context
    )


CURRICULUM = [
    {
        "task_id": "beat_cash",
        "threshold": 0.5,
        "min_consecutive": 1,
        "max_episodes": 3,
    },
    {
        "task_id": "beat_index",
        "threshold": 0.5,
        "min_consecutive": 1,
        "max_episodes": 3,
    },
    {
        "task_id": "sharpe_target",
        "threshold": 0.5,
        "min_consecutive": 1,
        "max_episodes": 3,
    },
]


async def main():
    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

    rolling_context: Optional[str] = None
    stage_results = []

    for stage in CURRICULUM:
        task_id = stage["task_id"]
        threshold = stage["threshold"]
        min_consecutive = stage["min_consecutive"]
        max_episodes = stage["max_episodes"]

        consecutive_pass = 0
        best_score = 0.0
        episodes_run = 0

        for ep in range(max_episodes):
            episodes_run += 1

            async with await TradingEnv.from_docker_image(
                IMAGE_NAME
            ) as env:
                log_start(task_id, BENCHMARK, MODEL_NAME)

                result = await env.reset(task_id=task_id)
                rewards: List[float] = []
                history: list = []
                steps_taken = 0
                score = 0.0
                success = False

                try:
                    for step_num in range(1, MAX_STEPS + 1):
                        action = await get_model_action(
                            client,
                            result.observation,
                            step_num,
                            history,
                            rolling_context,
                        )
                        result = await env.step(action)
                        await asyncio.sleep(0.5)  # Rate limit safety delay

                        # Extract metrics from StepResult
                        obs = result.observation
                        reward = result.reward or 0.0
                        done = result.done
                        # Pull error from metadata (captured in client.py last_info)
                        error = env.last_info.get("error")

                        # Mandatory log_step format (action must be string)
                        log_step(
                            step=step_num,
                            action=action.to_cmd(),
                            reward=reward,
                            done=done,
                            error=error,
                        )

                        # Update score for tracking and early exit
                        score = obs.running_score
                        rewards.append(reward)
                        history.append(
                            {
                                "step": step_num,
                                "action": action.to_cmd(),
                                "action_obj": action,
                                "value": obs.portfolio_value,
                            }
                        )
                        steps_taken = step_num

                        if done:
                            break

                    # Score logic: we use the environment's running_score from the last observation
                    score = min(max(float(obs.running_score), 0.0), 1.0)
                    success = score >= SUCCESS_SCORE_THRESHOLD

                finally:
                    try:
                        await env.close()
                    except Exception:
                        pass

                    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

                if score > best_score:
                    best_score = score

                last_action_reasoning = (
                    history[-1]["action_obj"].reasoning
                    if history
                    else "N/A"
                )

                rolling_context = textwrap.dedent(
                    f"""\
                    PREVIOUS EPISODE SUMMARY:
                    Task: {task_id} | Score: {score:.2f} | Final Value: ${result.observation.portfolio_value:.0f}
                    Key lesson: {last_action_reasoning}
                    """
                )

                if success:
                    consecutive_pass += 1
                    if consecutive_pass >= min_consecutive:
                        break
                else:
                    consecutive_pass = 0

                if ep == max_episodes - 1 and not (success and consecutive_pass >= min_consecutive):
                    pass

        stage_results.append(
            {
                "task_id": task_id,
                "episodes": episodes_run,
                "best_score": best_score,
                "passed": success and consecutive_pass >= min_consecutive,
            }
        )


if __name__ == "__main__":
    asyncio.run(main())