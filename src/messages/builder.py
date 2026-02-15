"""
Message payload builder for Mistral chat completions.

Provides a fluent interface for constructing conversation message lists
with system, user, and assistant roles.
"""

import logging
from typing import Optional

from mistralai.models import (
    UserMessage,
    SystemMessage,
    AssistantMessage,
)

logger = logging.getLogger(__name__)


class MessageBuilder:
    """Builds a list of messages for the Mistral chat completion API.

    Provides a fluent API for constructing conversation payloads
    with proper role ordering.

    Example:
        >>> builder = MessageBuilder()
        >>> messages = (
        ...     builder
        ...     .system("You are a helpful assistant.")
        ...     .user("What is the capital of France?")
        ...     .build()
        ... )
    """

    def __init__(self) -> None:
        self._messages: list = []

    def system(self, content: str) -> "MessageBuilder":
        """Add a system message to set the model's behavior.

        Args:
            content: System instruction text.

        Returns:
            Self for method chaining.
        """
        self._messages.append(SystemMessage(content=content))
        logger.debug("Added system message (%d chars)", len(content))
        return self

    def user(self, content: str) -> "MessageBuilder":
        """Add a user message containing the prompt.

        Args:
            content: User prompt text.

        Returns:
            Self for method chaining.
        """
        self._messages.append(UserMessage(content=content))
        logger.debug("Added user message (%d chars)", len(content))
        return self

    def assistant(self, content: str) -> "MessageBuilder":
        """Add an assistant message for conversation history.

        Args:
            content: Previous assistant response text.

        Returns:
            Self for method chaining.
        """
        self._messages.append(AssistantMessage(content=content))
        logger.debug("Added assistant message (%d chars)", len(content))
        return self

    def build(self) -> list:
        """Build and return the message list.

        Returns:
            List of message objects ready for the API call.

        Raises:
            ValueError: If no messages have been added.
        """
        if not self._messages:
            raise ValueError("At least one message is required.")
        logger.info("Built message payload with %d messages", len(self._messages))
        return list(self._messages)

    def reset(self) -> "MessageBuilder":
        """Clear all messages and start fresh.

        Returns:
            Self for method chaining.
        """
        self._messages.clear()
        return self


def build_simple_messages(
    prompt: str, system_prompt: Optional[str] = None
) -> list:
    """Convenience function to build a simple single-turn message list.

    Args:
        prompt: The user's prompt text.
        system_prompt: Optional system instruction.

    Returns:
        List of message objects.
    """
    builder = MessageBuilder()
    if system_prompt:
        builder.system(system_prompt)
    builder.user(prompt)
    return builder.build()
