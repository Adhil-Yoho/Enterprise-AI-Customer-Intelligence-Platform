import logging
from typing import Any, Callable
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)


logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)


def _log_retry(retry_state):
    """Log the reason and delay before the next attempt"""
    exception = retry_state.outcome.exception()

    logger.warning(
        "Temporary LLM API error: %s. "
        "Retrying attempt %s after %.2f seconds.",
        type(exception).__name__,
        retry_state.attempt_number + 1,
        retry_state.next_action.sleep,
    )


def run_with_retry(
    operation: Callable[..., Any],
    *args,
    max_attempts: int = 5,
    initial_wait: float = 1,
    max_wait: float = 30,
    retryable_exceptions: tuple = RETRYABLE_EXCEPTIONS,
    **kwargs,
) -> Any:
    """
    Run an operation with exponential backoff.

    Non-retryable errors are raised immediately.
    The final retryable error is raised after max_attempts.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    if initial_wait < 0 or max_wait < 0:
        raise ValueError("Wait durations cannot be negative")

    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(
            initial=initial_wait,
            max=max_wait,
        ),
        retry=retry_if_exception_type(retryable_exceptions),
        before_sleep=_log_retry,
        reraise=True,
    )

    return retrying(
        operation,
        *args,
        **kwargs,
    )