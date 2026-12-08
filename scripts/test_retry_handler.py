from src.rag.retry_handler import run_with_retry


class TemporaryTestError(Exception):
    """Simulates a temporary API failure"""


class PermanentTestError(Exception):
    """Simulates a permanent API failure"""


def main():
    print("LLM API RETRY HANDLER TEST")
    print("=" * 55)

    print("\n1. SUCCESS WITHOUT RETRY")

    call_count = {"value": 0}

    def successful_operation():
        call_count["value"] += 1
        return "API request successful"

    result = run_with_retry(
        successful_operation,
        max_attempts=5,
        initial_wait=0.01,
        max_wait=0.02,
        retryable_exceptions=(TemporaryTestError,),
    )

    print("Result:", result)
    print("Attempts:", call_count["value"])

    assert result == "API request successful"
    assert call_count["value"] == 1

    print("\n2. SUCCESS AFTER TEMPORARY FAILURES")

    retry_count = {"value": 0}

    def temporarily_failing_operation():
        retry_count["value"] += 1

        if retry_count["value"] <= 2:
            raise TemporaryTestError("Simulated temporary failure")

        return "Recovered successfully"

    result = run_with_retry(
        temporarily_failing_operation,
        max_attempts=5,
        initial_wait=0.01,
        max_wait=0.02,
        retryable_exceptions=(TemporaryTestError,),
    )

    print("Result:", result)
    print("Attempts:", retry_count["value"])

    assert result == "Recovered successfully"
    assert retry_count["value"] == 3

    print("\n3. STOP AFTER MAXIMUM ATTEMPTS")

    failed_count = {"value": 0}

    def always_failing_operation():
        failed_count["value"] += 1
        raise TemporaryTestError("Still unavailable")

    try:
        run_with_retry(
            always_failing_operation,
            max_attempts=3,
            initial_wait=0.01,
            max_wait=0.02,
            retryable_exceptions=(TemporaryTestError,),
        )
    except TemporaryTestError as exc:
        print("Final error:", str(exc))
        print("Attempts:", failed_count["value"])

    assert failed_count["value"] == 3

    print("\n4. PERMANENT ERROR IS NOT RETRIED")

    permanent_count = {"value": 0}

    def permanently_failing_operation():
        permanent_count["value"] += 1
        raise PermanentTestError("Invalid request")

    try:
        run_with_retry(
            permanently_failing_operation,
            max_attempts=5,
            initial_wait=0.01,
            max_wait=0.02,
            retryable_exceptions=(TemporaryTestError,),
        )
    except PermanentTestError as exc:
        print("Final error:", str(exc))
        print("Attempts:", permanent_count["value"])

    assert permanent_count["value"] == 1

    print("\nRETRY HANDLER TEST: PASSED")
    print("LLM API RETRY HANDLER TEST COMPLETED")


if __name__ == "__main__":
    main()