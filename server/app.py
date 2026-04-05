from openenv.core.env_server import create_app

try:
    from server.trading_environment import TradingEnvironment
    from models import TradingAction, TradingObservation
except ImportError:
    from .trading_environment import TradingEnvironment
    from ..models import TradingAction, TradingObservation

# create_app respects ENABLE_WEB_INTERFACE (Dockerfile sets true → Gradio UI at /web).
# Without that env var, behavior matches create_fastapi_app (API + /docs only).
app = create_app(TradingEnvironment, TradingAction, TradingObservation, env_name="trading_env")


def main():
    import uvicorn
    uvicorn.run(
        "trading_env.app:app",
        host="0.0.0.0",
        port=8000,
        timeout_websocket_ping=300,
        timeout_keep_alive=300,
        reload=False,
    )


if __name__ == "__main__":
    main()
