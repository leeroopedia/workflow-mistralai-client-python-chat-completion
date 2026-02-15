#!/usr/bin/env python3
"""
Multi-turn conversation example with Mistral AI.

Demonstrates how to maintain conversation context across multiple
exchanges using the MessageBuilder, building up a full chat history.

Usage:
    python examples/multi_turn_conversation.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.mistral_client import create_client
from src.messages.builder import MessageBuilder
from src.responses.processor import extract_content, extract_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL = "mistral-large-latest"


def main() -> None:
    client = create_client()
    builder = MessageBuilder()

    # Set up the conversation context
    builder.system("You are a knowledgeable food critic who gives concise answers.")

    # Turn 1
    builder.user("What is the best French cheese?")
    logger.info("Turn 1: Asking about French cheese...")
    response = client.chat.complete(model=MODEL, messages=builder.build())
    answer1 = extract_content(response)
    print(f"User:      What is the best French cheese?")
    print(f"Assistant: {answer1}\n")

    # Add assistant response to history for context
    builder.assistant(answer1)

    # Turn 2 — follows up on previous answer
    builder.user("What wine pairs well with it?")
    logger.info("Turn 2: Asking about wine pairing...")
    response = client.chat.complete(model=MODEL, messages=builder.build())
    answer2 = extract_content(response)
    print(f"User:      What wine pairs well with it?")
    print(f"Assistant: {answer2}\n")

    builder.assistant(answer2)

    # Turn 3 — further follow-up
    builder.user("Can you suggest a recipe using both?")
    logger.info("Turn 3: Asking for a recipe...")
    response = client.chat.complete(model=MODEL, messages=builder.build())
    answer3 = extract_content(response)
    print(f"User:      Can you suggest a recipe using both?")
    print(f"Assistant: {answer3}\n")

    # Show final usage
    usage = extract_usage(response)
    print("---")
    print(
        f"Final turn tokens: {usage['prompt_tokens']} prompt + "
        f"{usage['completion_tokens']} completion = "
        f"{usage['total_tokens']} total"
    )


if __name__ == "__main__":
    main()
