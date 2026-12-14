"""DeepSeek client (OpenAI-compatible API) with forced function calling.

The model can only answer by filling our JSON schema, so there is no free-text
drift and the output is machine-checkable.
"""
import json
from typing import Any, Dict, Type

from pydantic import ValidationError

from .base import LLMClient, T


def _inline_defs(schema: Dict[str, Any]) -> Dict[str, Any]:
    """DeepSeek/OpenAI-compatible providers can reject `$defs`/`$ref` in tool
    parameters; inline them so the schema is fully self-contained."""
    defs = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node and str(node["$ref"]).startswith("#/$defs/"):
                name = node["$ref"].split("/")[-1]
                return resolve(defs.get(name, {}))
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve({k: v for k, v in schema.items() if k != "$defs"})


class DeepSeekClient(LLMClient):
    def __init__(self, api_key: str, model: str = "deepseek-chat",
                 base_url: str = "https://api.deepseek.com", temperature: float = 0.0,
                 max_tokens: int = 2000):
        import openai  # lazy: mock mode needs no SDK/key
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.name = model

    def generate_structured(self, *, system: str, user: str, schema: Type[T], schema_name: str) -> T:
        tool = {"type": "function",
                "function": {"name": schema_name, "description": "Record the extracted items.",
                             "parameters": _inline_defs(schema.model_json_schema())}}
        last_err = None
        for _ in range(2):  # one retry on schema-invalid output
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                tools=[tool], tool_choice={"type": "function", "function": {"name": schema_name}},
                temperature=self.temperature, max_tokens=self.max_tokens)
            call = next((tc for tc in (resp.choices[0].message.tool_calls or [])
                         if tc.function.name == schema_name), None)
            if call is None:
                last_err = "no tool call returned"
                continue
            try:
                return schema.model_validate(json.loads(call.function.arguments))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
        raise RuntimeError(f"LLM did not return valid structured output: {last_err}")
