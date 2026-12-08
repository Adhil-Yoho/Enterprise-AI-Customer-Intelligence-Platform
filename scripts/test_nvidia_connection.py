from openai import APIConnectionError, APIStatusError, AuthenticationError
from src.document_analysis.nvidia_client import (
    generate_response,
    get_nvidia_model,
)


def main():
    print("\nNVIDIA BUILD CONNECTION TEST")
    print("=" * 55)

    try:
        model = get_nvidia_model()
        print(f"Configured model: {model}")

        response = generate_response(
            system_prompt=(
                "You are a helpful AI assistant. "
                "Answer clearly and concisely."
            ),
            user_prompt=(
                "Explain what a Large Language Model is "
                "in three simple sentences."
            ),
            max_tokens=200,
        )

        print("\nMODEL RESPONSE")
        print("=" * 55)
        print(response)

        print("\nNVIDIA CONNECTION TEST COMPLETED")

    except AuthenticationError:
        print("Authentication failed. Check your NVIDIA API key")

    except APIConnectionError as error:
        print(f"Could not connect to NVIDIA: {error}")

    except APIStatusError as error:
        print(f"NVIDIA API returned HTTP {error.status_code}")
        print("Check the model ID, API access, and request parameters")

    except ValueError as error:
        print(f"Configuration error: {error}")


if __name__ == "__main__":
    main()