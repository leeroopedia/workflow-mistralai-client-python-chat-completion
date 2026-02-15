#!/usr/bin/env python3
"""
Synchronous chat completion with Mistral AI.

Send a single-turn or multi-turn chat completion request and print
the model's response.

Usage:
    python scripts/chat_completion.py "What is the best French cheese?"
    python scripts/chat_completion.py "Explain quantum computing" --model mistral-large-latest
    python scripts/chat_completion.py "Hello" --system "You are a pirate."
    python scripts/chat_completion.py --config config/default.yaml "Tell me a joke"
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.mistral_client import create_client, create_client_from_config
from src.messages.builder import build_simple_messages
from src.responses.processor import format_response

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
        "--config",
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load config
    config = {}
    config_path = args.config or "config/default.yaml"
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file) as f:
            config = yaml.safe_load(f) or {}
        logger.info("Loaded config from %s", config_path)

    # Resolve parameters (CLI args override config)
    model = args.model or config.get("model", "mistral-large-latest")
    system_prompt = args.system or config.get("system_prompt")
    temperature = args.temperature if args.temperature is not None else config.get("temperature")
    max_tokens = args.max_tokens if args.max_tokens is not None else config.get("max_tokens")

    # Initialize client
    logger.info("Initializing Mistral client...")
    if args.config:
        client = create_client_from_config(args.config)
    else:
        client = create_client()

    # Build messages
    messages = build_simple_messages(args.prompt, system_prompt=system_prompt)

    # Send request
    logger.info("Sending chat completion request (model: %s)...", model)
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.chat.complete(**kwargs)

    # Process and display response
    print("\n" + format_response(response))


if __name__ == "__main__":
    main()
