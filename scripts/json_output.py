#!/usr/bin/env python3
"""
Chat completion with JSON-formatted output.

Requests the model to return its response as a valid JSON object,
useful for structured data extraction and API integrations.

Usage:
    python scripts/json_output.py "List the top 3 French cheeses with descriptions"
    python scripts/json_output.py "Extract key-value pairs from: Name is Alice, age 30"
"""

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", help="The user prompt (response will be JSON)")
    parser.add_argument(
        "--model",
        default="mistral-large-latest",
        help="Mistral model ID (default: mistral-large-latest)",
    )
    parser.add_argument(
        "--pretty", action="store_true", help="Pretty-print the JSON output"
    )
    args = parser.parse_args()

    client = create_client()

    # Build messages with JSON instruction
    messages = (
        MessageBuilder()
        .user(f"{args.prompt} Respond in JSON format.")
        .build()
    )

    logger.info("Sending chat completion request with JSON format...")
    response = client.chat.complete(
        model=args.model,
        messages=messages,
        response_format={"type": "json_object"},
    )

    content = extract_content(response)
    usage = extract_usage(response)

    # Parse and optionally pretty-print
    if args.pretty:
        try:
            parsed = json.loads(content)
            print(json.dumps(parsed, indent=2))
        except json.JSONDecodeError:
            print(content)
    else:
        print(content)

    logger.info(
        "Tokens used: %d prompt + %d completion = %d total",
        usage["prompt_tokens"],
        usage["completion_tokens"],
        usage["total_tokens"],
    )


if __name__ == "__main__":
    main()
