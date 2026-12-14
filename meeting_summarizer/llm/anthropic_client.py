from typing import Type

from pydantic import ValidationError

from .base import LLMClient, T


class AnthropicClient(LLMClient):
    """Claude with *forced tool use*: the model can only answer by filling our JSON schema,
    which removes free-text drift and makes output machine-checkable."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.0, max_tokens: int = 2000):
        import anthropic  # lazy: mock mode needs no SDK/key
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.name = model

    def generate_structured(self, *, system: str, user: str, schema: Type[T], schema_name: str) -> T:
        tool = {"name": schema_name, "description": "Record the extracted items.",
                "input_schema": schema.model_json_schema()}
        last_err = None
        for _ in range(2):  # one retry on schema-invalid output
            resp = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
                system=system, messages=[{"role": "user", "content": user}],
                tools=[tool], tool_choice={"type": "tool", "name": schema_name})
            block = next((b for b in resp.content if b.type == "tool_use"), None)
            if block is None:
                last_err = "no tool_use block returned"
                continue
            try:
                return schema.model_validate(block.input)
            except ValidationError as e:
                last_err = e
        raise RuntimeError(f"LLM did not return valid structured output: {last_err}")
