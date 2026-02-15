#!/usr/bin/env python3
"""
Asynchronous chat completion with Mistral AI.

Uses the async API for non-blocking chat completion requests,
suitable for integration into async applications.

Usage:
    python scripts/async_chat_completion.py "What is the best French cheese?"
    python scripts/async_chat_completion.py "Explain quantum computing" --model mistral-large-latest
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.mistral_client import create_client
from src.messages.builder import build_simple_messages
from src.responses.processor import format_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", help="The user prompt to send to the model")
    parser.add_argument(
        "--model",
        default=None,
        help="Mistral model ID (default: from config or mistral-large-latest)",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="System prompt to set model behavior",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0 to 1.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load config
    config = {}
    config_path = Path("config/default.yaml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

    # Resolve parameters
    model = args.model or config.get("model", "mistral-large-latest")
    system_prompt = args.system or config.get("system_prompt")
    temperature = args.temperature if args.temperature is not None else config.get("temperature")
    max_tokens = args.max_tokens if args.max_tokens is not None else config.get("max_tokens")

    # Initialize client
    logger.info("Initializing Mistral client...")
    client = create_client()

    # Build messages
    messages = build_simple_messages(args.prompt, system_prompt=system_prompt)

    # Send async request
    logger.info("Sending async chat completion request (model: %s)...", model)
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = await client.chat.complete_async(**kwargs)

    # Process and display response
    print("\n" + format_response(response))


if __name__ == "__main__":
    asyncio.run(main())
