import pytest

from app.modules.experiments.config import load_model_endpoint
from app.modules.experiments.entities import ExperimentUnavailable

LOCAL = "http://127.0.0.1:8000/v1"
OPENROUTER = "https://openrouter.ai/api/v1"
OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"


@pytest.mark.parametrize(
    ("model", "endpoint", "gemini_key", "allowed"),
    [
        ("qwen3:8b", LOCAL, None, True),
        ("openai/gpt-4o-mini", OPENROUTER, None, True),
        ("google/gemini-2.5-flash", OPENROUTER, None, True),
        ("gpt-4o-mini", LOCAL, None, False),
        ("O1-preview", LOCAL, None, False),
        ("o3-mini", OPENROUTER, None, False),
        ("o4-mini", LOCAL, None, False),
        ("ChatGPT-latest", LOCAL, None, False),
        ("gemini", OPENROUTER, None, False),
        ("gpt-4o-mini", OPENAI, None, True),
        ("gemini-2.5-flash", GEMINI, None, False),
        ("gemini-2.5-flash", GEMINI, "different-key", False),
        ("gemini-2.5-flash", GEMINI, "fixture-model-key", True),
    ],
)
def test_model_config_matches_skim_dispatch(
    monkeypatch, model, endpoint, gemini_key, allowed
):
    monkeypatch.setenv("LLM_MODEL", model)
    monkeypatch.setenv("LLM_BASE_URL", endpoint + "/")
    monkeypatch.setenv("LLM_API_KEY", "fixture-model-key")
    if gemini_key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", gemini_key)

    if allowed:
        assert load_model_endpoint() == (model, endpoint, "fixture-model-key")
    else:
        with pytest.raises(ExperimentUnavailable):
            load_model_endpoint()
