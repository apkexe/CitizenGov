import pytest

from app import config
from app.config import resolve_provider
from app.watchdog import agent


@pytest.mark.parametrize("provider, ready, expected", [
    ("azure", (True, False, False), "azure"),
    ("azure", (False, True, True), "openrouter"),
    ("openai", (True, True, False), "openai"),
    ("openrouter", (True, True, True), "openrouter"),
    ("azure", (False, False, False), None),
])
def test_resolve_provider(provider, ready, expected):
    assert resolve_provider(provider, *ready) == expected


class FakeResponse:
    text = "{}"
    ok = True
    status_code = 200

    def json(self):
        return {"choices": [{"message": {"content": "answer"}}]}


@pytest.fixture
def azure(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_PROVIDER", "azure")
    monkeypatch.setattr(config, "DEMO_MODE", False)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/")
    monkeypatch.setattr(config, "AZURE_OPENAI_DEPLOYMENT", "gpt-5-1")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "secret")
    calls = []
    monkeypatch.setattr(agent.requests, "post", lambda url, **kw: calls.append((url, kw)) or FakeResponse())
    return calls


def test_azure_request(azure):
    assert agent.call_llm("system", "user") == "answer"
    [(url, kwargs)] = azure
    assert url == "https://res.openai.azure.com/openai/deployments/gpt-5-1/chat/completions?api-version=2025-04-01-preview"
    assert kwargs["headers"]["api-key"] == "secret"
    assert "Authorization" not in kwargs["headers"]
    assert kwargs["json"] == {"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]}


def failing_then(outcomes):
    """A requests.post that raises or returns the outcomes in turn."""
    def post(url, **kw):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return post


def test_a_dropped_connection_is_retried(azure, monkeypatch):
    waits = []
    monkeypatch.setattr(agent.time, "sleep", waits.append)
    monkeypatch.setattr(agent.requests, "post", failing_then([
        agent.requests.ConnectionError("Connection reset by peer"), agent.requests.Timeout("read timed out"),
        FakeResponse()]))
    assert agent.call_llm("system", "user") == "answer"
    assert waits == [5, 15]


def test_a_connection_that_keeps_dropping_raises(azure, monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setattr(agent.requests, "post", failing_then([agent.requests.ConnectionError("reset")] * 4))
    with pytest.raises(agent.requests.ConnectionError):
        agent.call_llm("system", "user")


def test_demo_mode_makes_no_request(monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(agent.requests, "post", lambda *a, **kw: pytest.fail("no request expected"))
    assert "Simulated" in agent.call_llm("system", "user")


def test_empty_env_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    assert config._env("LLM_MODEL", "default") == "default"
