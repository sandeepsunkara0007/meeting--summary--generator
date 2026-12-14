import json

from meeting_summarizer.config import Settings
from meeting_summarizer.llm import get_llm
from meeting_summarizer.llm.deepseek_client import DeepSeekClient
from meeting_summarizer.llm.mock_client import MockLLM
from meeting_summarizer.domain.schemas import AgendaOut


def test_deepseek_client_forced_tool_use_and_inlined_schema(monkeypatch):
    calls = {}

    class FakeFunction:
        def __init__(self, name, arguments):
            self.name, self.arguments = name, arguments

    class FakeToolCall:
        def __init__(self, name, arguments):
            self.function = FakeFunction(name, arguments)

    class FakeMessage:
        def __init__(self, tool_calls):
            self.tool_calls = tool_calls

    class FakeChoice:
        def __init__(self, message):
            self.message = message

    class FakeResponse:
        def __init__(self, choices):
            self.choices = choices

    class FakeCompletions:
        def create(self, **kwargs):
            calls["kwargs"] = kwargs
            fc = FakeToolCall(kwargs["tool_choice"]["function"]["name"],
                              '{"items": [{"title": "Status", "summary": "Discussed status", '
                              '"evidence": "Let\'s start with the status"}]}')
            return FakeResponse([FakeChoice(FakeMessage([fc]))])

    class FakeChat:
        completions = FakeCompletions()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = FakeChat()

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    client = DeepSeekClient("sk-test", "deepseek-chat")
    out = client.generate_structured(system="s", user="u", schema=AgendaOut, schema_name="record_agenda")

    assert out.items[0].title == "Status"
    kw = calls["kwargs"]
    assert kw["model"] == "deepseek-chat"
    assert kw["tool_choice"]["function"]["name"] == "record_agenda"
    assert kw["temperature"] == 0.0
    params = json.dumps(kw["tools"][0]["function"]["parameters"])
    assert "$defs" not in params and "$ref" not in params
    assert '"title"' in params and '"evidence"' in params


def test_provider_selection():
    assert isinstance(get_llm(Settings(deepseek_api_key="sk"), "auto"), DeepSeekClient)
    assert isinstance(get_llm(Settings(deepseek_api_key="sk"), "deepseek"), DeepSeekClient)
    no_keys = Settings(deepseek_api_key=None, anthropic_api_key=None)
    assert isinstance(get_llm(no_keys, "auto"), MockLLM)
    assert isinstance(get_llm(no_keys, "mock"), MockLLM)
