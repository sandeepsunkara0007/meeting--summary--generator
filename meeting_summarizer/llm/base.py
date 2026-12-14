from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(ABC):
    name: str = "llm"

    @abstractmethod
    def generate_structured(self, *, system: str, user: str, schema: Type[T], schema_name: str) -> T:
        """Return an instance of `schema`. Implementations must enforce structure (tool use / JSON mode)."""
