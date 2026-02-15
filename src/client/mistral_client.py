"""
Mistral client initialization and configuration.

Handles creating and configuring the Mistral SDK client with
authentication, retry policies, and timeout settings.
"""

import os
import logging
from typing import Optional

import yaml
from mistralai import Mistral

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    server_url: Optional[str] = None,
    timeout_ms: Optional[int] = None,
) -> Mistral:
    """Create a configured Mistral client instance.

    Args:
        api_key: Mistral API key. Falls back to MISTRAL_API_KEY env var.
        server_url: Optional custom API endpoint URL.
        timeout_ms: Request timeout in milliseconds.

    Returns:
        Configured Mistral client instance.

    Raises:
        ValueError: If no API key is provided or found in environment.
    """
    resolved_key = api_key or os.environ.get("MISTRAL_API_KEY")
    if not resolved_key:
        raise ValueError(
            "API key required. Pass api_key or set MISTRAL_API_KEY environment variable."
        )

    kwargs: dict = {"api_key": resolved_key}
    if server_url:
        kwargs["server_url"] = server_url
    if timeout_ms:
        kwargs["timeout_ms"] = timeout_ms

    client = Mistral(**kwargs)
    logger.info("Mistral client initialized (server: %s)", server_url or "default")
    return client


def create_client_from_config(config_path: str) -> Mistral:
    """Create a Mistral client from a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configured Mistral client instance.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    timeout_ms = config.get("timeout_ms")
    return create_client(timeout_ms=timeout_ms)
