#!/usr/bin/env python3
"""
Chat completion with structured output using Pydantic models.

Uses Mistral's structured output feature to parse responses
into typed Pydantic models for reliable data extraction.

Usage:
    python scripts/structured_output.py "How can I solve 8x + 7 = -23"
    python scripts/structured_output.py "Solve x^2 - 5x + 6 = 0"
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.mistral_client import create_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# Define the structured output schema
class Explanation(BaseModel):
    """A single step in a math solution."""

    explanation: str
    output: str


class MathSolution(BaseModel):
    """Complete math solution with steps and final answer."""

    steps: List[Explanation]
    final_answer: str


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "problem", help="The math problem to solve with structured output"
    )
    parser.add_argument(
        "--model",
        default="mistral-large-latest",
        help="Mistral model ID (default: mistral-large-latest)",
    )
    args = parser.parse_args()

    client = create_client()

    logger.info("Sending structured output request...")
    response = client.chat.parse(
        model=args.model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful math tutor. You will be provided with a "
                    "math problem, and your goal will be to output a step by step "
                    "solution, along with a final answer. For each step, provide "
                    "the output as an equation and use the explanation field to "
                    "detail the reasoning."
                ),
            },
            {"role": "user", "content": args.problem},
        ],
        response_format=MathSolution,
    )

    result = response.choices[0].message.parsed
    if result is None:
        logger.error("Failed to parse structured response")
        print("Error: Could not parse response into structured format.")
        sys.exit(1)

    print(f"\nProblem: {args.problem}\n")
    print("Solution Steps:")
    for i, step in enumerate(result.steps, 1):
        print(f"  {i}. {step.explanation}")
        print(f"     => {step.output}")
    print(f"\nFinal Answer: {result.final_answer}")

    usage = response.usage
    logger.info(
        "Tokens used: %d prompt + %d completion = %d total",
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    )


if __name__ == "__main__":
    main()
