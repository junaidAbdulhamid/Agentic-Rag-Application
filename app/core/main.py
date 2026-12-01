import logging

from fastapi import FastAPI

from app.core.api.routes.health import router as health_router
from app.api.schemas.routes.documents import router as documents_router
from app.api.schemas.routes.query import router as query_router
from app.api.security import auth_enabled
from app.core.config import get_settings


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Our own loggers, configured at LOG_LEVEL; third-party libraries stay at
# WARNING so they do not flood the output.
APP_LOGGER_NAMES = ("app", "scripts")


def configure_logging(level: str) -> None:
    """Send application logs to stderr with timestamps and levels.

    Uvicorn only configures its own loggers, so without this every
    logger.info() in the app is dropped.
    """
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)
    root.setLevel(logging.WARNING)

    for name in APP_LOGGER_NAMES:
        logging.getLogger(name).setLevel(level)


settings = get_settings()
configure_logging(settings.LOG_LEVEL)

if not auth_enabled():
    logging.getLogger("app.core.main").warning(
        "API_KEY is not set: /query and /documents/upload are open to any "
        "client. Set API_KEY before exposing this service beyond localhost."
    )

app = FastAPI(title=settings.APP_NAME, version="0.1.0")
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(query_router)


@app.get("/")
def root():
    return {"message": "Agentic RAG API is running"}
