import json
import logging
import sys
from datetime import datetime, timezone
from contextvars import ContextVar
from typing import Any


request_id_context: ContextVar[str] = ContextVar(
    "request_id",
    default="system",
)


class JSONFormatter(logging.Formatter):
    """Format application logs as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        log_data: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_context.get(),
        }

        if record.exc_info:
            log_data["exception"] = self.formatException(
                record.exc_info
            )

        if hasattr(record, "event"):
            log_data["event"] = record.event

        if hasattr(record, "details"):
            log_data["details"] = record.details

        return json.dumps(log_data, default=str)


def configure_logging() -> None:
    """Configure application-wide JSON logging."""

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    logging.getLogger("uvicorn.access").disabled = True

    logging.getLogger(__name__).info(
        "Structured logging initialized",
        extra={"event": "LOGGING_INITIALIZED"},
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named application logger."""
    return logging.getLogger(name)
