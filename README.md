# Mistral AI Chat Completion

> Send chat completion requests to Mistral AI models and process responses using the official Python SDK.

## Overview

### What is this?

A ready-to-use workflow for interacting with Mistral AI's chat completion API. It handles client setup, message construction, request sending (sync and async), and response processing — so you can focus on your prompts and application logic rather than boilerplate.

### Why use this?

Integrating an LLM API correctly involves several steps: managing authentication, building message payloads with proper roles, handling response formats, and extracting useful data from responses. This workflow encapsulates those steps into a clean, modular structure that you can use directly or adapt into your own projects.

### When to use this?

Use this workflow when you need to:

- Generate text responses from Mistral AI models via the standard API
- Build chatbots or conversational interfaces
- Extract structured data from natural language using JSON or Pydantic output formats
- Integrate Mistral completions into Python applications (sync or async)

**Example use cases:**
- Single-turn question answering
- Multi-turn conversational agents
- Content generation with configurable parameters
- Structured data extraction with JSON or Pydantic schemas

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Mistral AI API key](https://console.mistral.ai/api-keys)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mistralai-client-python-chat-completion.git
cd workflow-mistralai-client-python-chat-completion
pip install -r requirements.txt
```

### Set up your API key

```bash
cp .env.example .env
# Edit .env and add your API key, then:
export MISTRAL_API_KEY="your_api_key_here"
```

### Basic Usage

```bash
# Simple chat completion
python scripts/chat_completion.py "What is the best French cheese?"

# With a system prompt
python scripts/chat_completion.py "Tell me a joke" --system "You are a comedian."

# JSON-formatted output
python scripts/json_output.py "List the top 3 programming languages" --pretty

# Structured output with Pydantic
python scripts/structured_output.py "How can I solve 8x + 7 = -23"

# Async chat completion
python scripts/async_chat_completion.py "Explain quantum computing briefly"
```

---

## Project Structure

```
workflow-mistralai-client-python-chat-completion/
├── README.md
├── requirements.txt
├── .env.example               # Template for environment variables
├── .gitignore
├── config/
│   └── default.yaml           # Default model and generation parameters
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── mistral_client.py  # Client initialization and configuration
│   ├── messages/
│   │   ├── __init__.py
│   │   └── builder.py         # Message payload construction (fluent API)
│   └── responses/
│       ├── __init__.py
│       └── processor.py       # Response content and usage extraction
├── scripts/
│   ├── chat_completion.py     # Sync chat completion (main entry point)
│   ├── async_chat_completion.py  # Async chat completion
│   ├── json_output.py         # JSON-formatted responses
│   └── structured_output.py   # Pydantic structured output
└── examples/
    └── multi_turn_conversation.py  # Multi-turn conversation demo
```

**Why this structure?** The workflow follows an API client pattern, separating concerns into three layers: **client** (connection management), **messages** (request construction), and **responses** (output processing). Scripts serve as entry points for different use cases. This makes it straightforward to import individual components into your own applications.

---

## Configuration

Settings are stored in `config/default.yaml` and can be overridden via CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Mistral model identifier | `mistral-large-latest` |
| `temperature` | Sampling temperature (0.0 = deterministic, 1.0 = creative) | `0.7` |
| `top_p` | Nucleus sampling threshold | `1.0` |
| `max_tokens` | Maximum tokens to generate | `null` (model default) |
| `system_prompt` | Default system instruction | `"You are a helpful assistant."` |
| `timeout_ms` | Request timeout in milliseconds | `30000` |
| `response_format` | Output format: `text`, `json_object`, or `json_schema` | `text` |

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `MISTRAL_API_KEY` | Your Mistral AI API key | Yes |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 5 steps:

1. **Install SDK & Configure Auth** — Install `mistralai` and set `MISTRAL_API_KEY`
2. **Initialize Client** — Create a `Mistral` client instance with your API key
3. **Construct Messages** — Build a message list with system/user/assistant roles
4. **Send Request** — Call `client.chat.complete()` (sync) or `client.chat.complete_async()` (async)
5. **Process Response** — Extract content from `response.choices[0].message.content`

### Using as a Library

You can import the components directly into your own code:

```python
from src.client.mistral_client import create_client
from src.messages.builder import MessageBuilder
from src.responses.processor import extract_content, extract_usage

client = create_client()

messages = (
    MessageBuilder()
    .system("You are a helpful assistant.")
    .user("What is the capital of France?")
    .build()
)

response = client.chat.complete(
    model="mistral-large-latest",
    messages=messages,
)

print(extract_content(response))
print(extract_usage(response))
```

### Advanced Options

All scripts support `--help` for full option listing:

```bash
python scripts/chat_completion.py --help
```

**Custom model:**
```bash
python scripts/chat_completion.py "Hello" --model mistral-small-latest
```

**Temperature control:**
```bash
python scripts/chat_completion.py "Write a poem" --temperature 0.9
```

**Token limit:**
```bash
python scripts/chat_completion.py "Summarize relativity" --max-tokens 100
```

**Custom config file:**
```bash
python scripts/chat_completion.py "Hello" --config config/default.yaml
```

---

## Available Models

| Model ID | Description |
|----------|-------------|
| `mistral-large-latest` | Most capable model, best for complex tasks |
| `mistral-small-latest` | Balanced performance and cost |
| `mistral-tiny` | Fastest, most cost-effective |
| `codestral-latest` | Optimized for code generation |

See [Mistral AI docs](https://docs.mistral.ai/getting-started/models/models_overview/) for the full model list.

---

## References

- [Mistral AI Python Client](https://github.com/mistralai/client-python) — Source SDK
- [Mistral AI Documentation](https://docs.mistral.ai) — API reference and guides
- [Mistral AI Console](https://console.mistral.ai) — API key management

---

## License

MIT
