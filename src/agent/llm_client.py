"""
Abstracted LLM client.

Designed so the backend can be swapped (Anthropic, OpenAI, local model, etc.)
without changing any other code. Override the `query` method or subclass.

Default: Anthropic API via ANTHROPIC_API_KEY environment variable.
"""

import os
import time
from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    """Abstract base — swap implementations without touching pipeline code."""

    @abstractmethod
    def query(self, system_prompt: str, user_message: str) -> str:
        """Send a single-turn message and return the response text."""
        ...


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude via official Python SDK."""

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 1024,
                 temperature: float = 0.2):
        try:
            import anthropic
            self._client = anthropic.Anthropic()
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def query(self, system_prompt: str, user_message: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text

    def query_with_retry(self, system_prompt: str, user_message: str,
                         max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                return self.query(system_prompt, user_message)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"LLM query failed ({e}), retrying in {wait}s...")
                time.sleep(wait)


class StubLLMClient(BaseLLMClient):
    """
    No-op client for testing or when agent is disabled.
    Returns a fixed placeholder response.
    """

    def query(self, system_prompt: str, user_message: str) -> str:
        return "[Agent disabled — no LLM analysis performed]"


def build_client(agent_config: dict) -> BaseLLMClient:
    """
    Factory: build the right LLM client from config.

    To use a different backend later, add it here and set
    agent.backend in your config YAML.
    """
    if not agent_config.get("enabled", True):
        return StubLLMClient()

    backend = agent_config.get("backend", "anthropic").lower()

    if backend == "anthropic":
        return AnthropicClient(
            model=agent_config.get("model", "claude-sonnet-4-6"),
            max_tokens=agent_config.get("max_tokens", 1024),
            temperature=agent_config.get("temperature", 0.2),
        )
    else:
        raise ValueError(
            f"Unknown LLM backend '{backend}'. "
            "Supported: 'anthropic'. To add another, subclass BaseLLMClient "
            "and register it in src/agent/llm_client.py:build_client()."
        )
