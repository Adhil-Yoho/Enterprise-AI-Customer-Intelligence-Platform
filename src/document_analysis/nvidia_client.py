import os
from dotenv import load_dotenv
from openai import OpenAI
from src.rag.retry_handler import run_with_retry
load_dotenv()


def create_nvidia_client() -> OpenAI:
    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv(
        "NVIDIA_BASE_URL",
        "https://integrate.api.nvidia.com/v1",
    )

    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY is missing "
            "Add it to your project root .env file"
        )

    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=60.0,
        max_retries=0,
    )


def get_nvidia_model() -> str:
    model = os.getenv("NVIDIA_MODEL")

    if not model:
        raise ValueError(
            "NVIDIA_MODEL is missing "
            "Add the exact model ID to your .env file"
        )

    return model


def generate_response(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1500,
) -> str:
    client = create_nvidia_client()
    model = get_nvidia_model()

    response = run_with_retry(
        client.chat.completions.create,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_tokens,
        stream=False,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        },
    )

    if not response.choices:
        raise ValueError("NVIDIA returned no response choices")

    choice = response.choices[0]
    message = choice.message

    content = message.content

    if not content or not content.strip():

        usage = response.usage

        completion_tokens = (
            usage.completion_tokens
            if usage else None
        )

        reasoning_present = bool(getattr(message, "reasoning", None))

        raise ValueError(
            "NVIDIA returned empty content. "
            f"Finish reason: {choice.finish_reason}. "
            f"Completion tokens: {completion_tokens}. "
            f"Reasoning present: {reasoning_present}."
        )

    return content.strip()
