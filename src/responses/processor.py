"""
Response processing utilities for Mistral chat completion responses.

Extracts content, usage statistics, and metadata from the
ChatCompletionResponse returned by the API.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def extract_content(response: object, choice_index: int = 0) -> str:
    """Extract the generated text content from a chat completion response.

    Args:
        response: ChatCompletionResponse from the Mistral API.
        choice_index: Index of the choice to extract (default: 0).

    Returns:
        The generated text content.

    Raises:
        IndexError: If choice_index is out of range.
        AttributeError: If the response structure is unexpected.
    """
    choice = response.choices[choice_index]
    content = choice.message.content
    logger.debug(
        "Extracted content from choice %d (finish_reason: %s)",
        choice_index,
        choice.finish_reason,
    )
    return content


def extract_usage(response: object) -> dict:
    """Extract token usage statistics from a chat completion response.

    Args:
        response: ChatCompletionResponse from the Mistral API.

    Returns:
        Dictionary with prompt_tokens, completion_tokens, and total_tokens.
    """
    usage = response.usage
    stats = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
    logger.info(
        "Token usage - prompt: %d, completion: %d, total: %d",
        stats["prompt_tokens"],
        stats["completion_tokens"],
        stats["total_tokens"],
    )
    return stats


def format_response(response: object, choice_index: int = 0) -> str:
    """Format a chat completion response into a human-readable string.

    Args:
        response: ChatCompletionResponse from the Mistral API.
        choice_index: Index of the choice to format.

    Returns:
        Formatted string with content and usage info.
    """
    content = extract_content(response, choice_index)
    usage = extract_usage(response)

    return (
        f"{content}\n\n"
        f"---\n"
        f"Model: {response.model}\n"
        f"Tokens: {usage['prompt_tokens']} prompt + "
        f"{usage['completion_tokens']} completion = "
        f"{usage['total_tokens']} total"
    )
