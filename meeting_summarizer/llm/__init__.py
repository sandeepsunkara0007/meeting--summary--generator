from ..config import Settings
from .base import LLMClient
from .mock_client import MockLLM


def get_llm(settings: Settings, provider: str = "auto") -> LLMClient:
    """provider: 'auto' (DeepSeek if key present, else Anthropic if key present, else mock)
    | 'deepseek' | 'anthropic' | 'mock'."""
    if provider == "mock":
        return MockLLM()
    if provider in ("auto", "deepseek") and settings.deepseek_api_key:
        from .deepseek_client import DeepSeekClient
        return DeepSeekClient(settings.deepseek_api_key, settings.deepseek_model,
                              base_url=settings.deepseek_base_url)
    if provider in ("auto", "anthropic") and settings.anthropic_api_key:
        from .anthropic_client import AnthropicClient
        return AnthropicClient(settings.anthropic_api_key, settings.model)
    if provider == "deepseek":
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    if provider == "anthropic":
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    return MockLLM()


__all__ = ["LLMClient", "MockLLM", "get_llm"]
