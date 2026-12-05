import pytest

from rag.config import Config
from rag.llm import AnthropicLLM, LLMError, OpenAICompatibleLLM, build_llm


def clear_env(monkeypatch):
    for name in ["LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "OPENAI_API_KEY",
                 "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "TOP_K", "MIN_SCORE", "EMBEDDING_MODEL",
                 "CHUNK_MIN_WORDS", "CHUNK_TARGET_WORDS", "CHUNK_MAX_WORDS"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("rag.config._load_dotenv", lambda: None)


def test_defaults_without_any_key(monkeypatch):
    clear_env(monkeypatch)
    cfg = Config.from_env()
    assert cfg.llm_provider == "none" and build_llm(cfg) is None
    assert cfg.embedding_model == "BAAI/bge-small-en-v1.5" and cfg.top_k == 5


def test_provider_autodetect(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    cfg = Config.from_env()
    assert cfg.llm_provider == "anthropic" and cfg.llm_api_key == "k" and cfg.llm_model
    clear_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "k2")
    cfg = Config.from_env()
    assert cfg.llm_provider == "openai" and cfg.llm_model == "gpt-4o-mini"


def test_openai_compatible_base_url_and_model(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "gk")
    monkeypatch.setenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.0-flash")
    cfg = Config.from_env()
    assert cfg.llm_base_url.endswith("/openai/") and cfg.llm_model == "gemini-2.0-flash"


def test_invalid_settings_rejected(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "bogus")
    with pytest.raises(ValueError):
        Config.from_env()
    clear_env(monkeypatch)
    monkeypatch.setenv("CHUNK_MAX_WORDS", "900")
    with pytest.raises(ValueError, match="500"):
        Config.from_env()
    clear_env(monkeypatch)
    monkeypatch.setenv("TOP_K", "abc")
    with pytest.raises(ValueError, match="integer"):
        Config.from_env()


def test_missing_api_key_gives_clear_error():
    with pytest.raises(LLMError, match="API key"):
        OpenAICompatibleLLM("m", "", "")
    with pytest.raises(LLMError, match="API key"):
        AnthropicLLM("m", "")


def test_openai_client_call_shape(monkeypatch):
    import openai

    captured = {}

    class FakeCompletions:
        def create(self, **kw):
            captured.update(kw)
            msg = type("M", (), {"content": " hello "})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    class FakeClient:
        def __init__(self, **kw):
            captured["client"] = kw
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    llm = OpenAICompatibleLLM("gpt-x", "key", "http://localhost:11434/v1", 123)
    assert llm.generate("SYS", "USR") == "hello"
    assert captured["messages"][0] == {"role": "system", "content": "SYS"}
    assert captured["messages"][1] == {"role": "user", "content": "USR"}
    assert captured["temperature"] == 0 and captured["max_tokens"] == 123
    assert captured["client"]["base_url"] == "http://localhost:11434/v1"


def test_anthropic_client_call_shape(monkeypatch):
    import anthropic

    captured = {}

    class FakeMessages:
        def create(self, **kw):
            captured.update(kw)
            return type("R", (), {"content": [type("B", (), {"type": "text", "text": "Hi "})(),
                                              type("B", (), {"type": "tool_use"})()]})()

    class FakeClient:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    llm = AnthropicLLM("claude-x", "key", 99)
    assert llm.generate("SYS", "USR") == "Hi"
    assert captured["system"] == "SYS" and captured["max_tokens"] == 99
    assert captured["messages"] == [{"role": "user", "content": "USR"}]


def test_cli_chunks_and_ingest(tmp_path, monkeypatch, capsys):
    import shutil

    from rag import cli

    data = tmp_path / "data"
    (data / "snapshot").mkdir(parents=True)
    shutil.copy(Config().snapshot_text_path, data / "snapshot")
    monkeypatch.setattr(Config, "from_env", classmethod(lambda cls: Config(data_dir=data).validate()))
    monkeypatch.setattr("rag.ingest.download_html", lambda *a, **k: (_ for _ in ()).throw(
        __import__("rag.ingest", fromlist=["x"]).IngestError("offline")))
    assert cli.main(["ingest"]) == 0
    assert "snapshot-fallback" in capsys.readouterr().out
    assert cli.main(["chunks"]) == 0
    out = capsys.readouterr().out
    assert "22 chunks" in out and "WARNING" not in out
    assert cli.main(["ask", "what", "is", "this"]) == 1  # no index yet -> clean error, no traceback
