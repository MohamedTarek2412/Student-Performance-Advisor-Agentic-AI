"""LLM provider selection (Anthropic / Gemini): configuration, validation, secrets, agent integration.

Nothing here talks to a provider. Chat clients are only CONSTRUCTED (which sends no request), and
every test runs with network access blocked at the socket level, so an accidental live call would
fail loudly instead of costing money or leaking a key. Keys below are fake and merely key-shaped.
"""
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src import config
from src.agent import AdvisorAgent, AgentConfigError, llm as llm_cfg
from src.agent import state as st
from src.agent.cli import main
from src.agent.llm import build_default_llm, redact_secrets
from src.agent.tools import ASK_TOOL, GRAPH_TOOL, ML_TOOL, RAG_TOOL, build_tools
from src.ui import logic as ui
from tests.agent_helpers import FakeTools, ScriptedLLM, call, say

ROOT = Path(__file__).resolve().parent.parent
FAKE_GOOGLE = "AIza" + "x" * 35                 # shaped like a Gemini key, not a real one
FAKE_ANTHROPIC = "sk-ant-" + "y" * 30           # shaped like an Anthropic key, not a real one


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*a, **k):
        raise RuntimeError("tests must not make network calls")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def use(monkeypatch, provider="anthropic", anthropic="", google="", model=None):
    """Configure the (already imported) settings the way a .env file would."""
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", anthropic)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", google)
    monkeypatch.setattr(config, "LLM_MODEL", model if model is not None else config.DEFAULT_LLM_MODELS.get(provider.strip().lower(), ""))


# ============================================================ provider selection
def test_anthropic_provider_is_unchanged(monkeypatch):
    from langchain_anthropic import ChatAnthropic
    use(monkeypatch, "anthropic", anthropic=FAKE_ANTHROPIC)
    llm = build_default_llm()
    assert isinstance(llm, ChatAnthropic) and llm.model == "claude-sonnet-5-5"


def test_gemini_provider_builds_a_gemini_client(monkeypatch):
    from langchain_google_genai import ChatGoogleGenerativeAI
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    llm = build_default_llm()
    assert isinstance(llm, ChatGoogleGenerativeAI) and llm.model == "gemini-flash-latest"
    assert llm.google_api_key.get_secret_value() == FAKE_GOOGLE


def test_provider_argument_overrides_the_environment_and_uses_that_providers_default_model(monkeypatch):
    from langchain_google_genai import ChatGoogleGenerativeAI
    use(monkeypatch, "anthropic", anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE)        # LLM_MODEL = claude default
    llm = build_default_llm(provider="gemini")
    assert isinstance(llm, ChatGoogleGenerativeAI) and llm.model == "gemini-flash-latest"   # not the claude model


@pytest.mark.parametrize("raw", ["gemini", "Gemini", "  GEMINI  "])
def test_provider_names_are_normalised(monkeypatch, raw):
    from langchain_google_genai import ChatGoogleGenerativeAI
    use(monkeypatch, raw, google=FAKE_GOOGLE, model="gemini-2.5-pro")
    assert llm_cfg.active_provider() == "gemini"
    assert isinstance(build_default_llm(), ChatGoogleGenerativeAI)
    assert isinstance(build_default_llm(provider=raw), ChatGoogleGenerativeAI)


@pytest.mark.parametrize("bad", ["openai", "claude", "google", "gemini-pro", "x"])
def test_invalid_provider_in_the_environment_is_an_actionable_error(monkeypatch, bad):
    use(monkeypatch, bad, anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE, model="m")
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "LLM_PROVIDER" in msg and "anthropic" in msg and "gemini" in msg and ".env" in msg
    assert FAKE_GOOGLE not in msg and FAKE_ANTHROPIC not in msg


@pytest.mark.parametrize("bad", ["", "openai", None, 5])
def test_invalid_provider_argument(monkeypatch, bad):
    use(monkeypatch, "anthropic", anthropic=FAKE_ANTHROPIC)
    with pytest.raises(AgentConfigError):
        build_default_llm(provider=bad) if bad is not None else build_default_llm(provider=5)


def test_empty_provider_setting_means_the_default_which_is_local_ollama(tmp_path):
    out = _env_probe({"LLM_PROVIDER": "", "LLM_MODEL": "", "OLLAMA_MODEL": "qwen2.5:3b"})
    assert out == {"provider": "ollama", "model": "qwen2.5:3b"}


# ============================================================ keys: each provider reads only its own
def test_missing_anthropic_key_message(monkeypatch):
    use(monkeypatch, "anthropic", google=FAKE_GOOGLE)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "ANTHROPIC_API_KEY" in msg and "Pro" in msg and ".env" in msg and "GOOGLE_API_KEY" not in msg


def test_missing_gemini_key_message(monkeypatch):
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "GOOGLE_API_KEY" in msg and "AI Studio" in msg and ".env" in msg and "ANTHROPIC_API_KEY" not in msg


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_blank_keys_are_rejected(monkeypatch, provider, blank):
    use(monkeypatch, provider, anthropic=blank, google=blank)
    with pytest.raises(AgentConfigError):
        build_default_llm()


def test_the_other_providers_key_is_never_used_as_a_fallback(monkeypatch):
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC)
    with pytest.raises(AgentConfigError, match="GOOGLE_API_KEY"):
        build_default_llm()
    use(monkeypatch, "anthropic", google=FAKE_GOOGLE)
    with pytest.raises(AgentConfigError, match="ANTHROPIC_API_KEY"):
        build_default_llm()


def test_explicit_api_key_argument_is_used(monkeypatch):
    use(monkeypatch, "gemini", google="")
    assert build_default_llm(api_key=FAKE_GOOGLE).google_api_key.get_secret_value() == FAKE_GOOGLE


# ============================================================ models
@pytest.mark.parametrize("provider,model,other", [("gemini", "claude-sonnet-5-5", "anthropic"),
                                                 ("gemini", "Claude-3", "anthropic"),
                                                 ("anthropic", "gemini-2.5-pro", "gemini"),
                                                 ("anthropic", "GEMINI-flash", "gemini")])
def test_model_from_the_wrong_provider_is_caught(monkeypatch, provider, model, other):
    use(monkeypatch, provider, anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE, model=model)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    assert f"looks like a {other} model" in str(e.value) and "LLM_MODEL" in str(e.value)


@pytest.mark.parametrize("provider,model", [("gemini", "my-tuned-model"), ("gemini", "gemini-2.5-pro"),
                                           ("anthropic", "my-proxy-model"), ("anthropic", "claude-opus-5-5")])
def test_explicit_and_custom_model_names_are_accepted(monkeypatch, provider, model):
    use(monkeypatch, provider, anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE, model=model)
    assert build_default_llm().model == model


def test_empty_model_is_an_error(monkeypatch):
    use(monkeypatch, "gemini", google=FAKE_GOOGLE, model="")
    with pytest.raises(AgentConfigError, match="LLM_MODEL"):
        build_default_llm()


def test_llm_model_belongs_to_the_configured_provider(monkeypatch):
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE, model="gemini-2.5-pro")
    assert build_default_llm().model == "gemini-2.5-pro"
    assert build_default_llm(provider="anthropic").model == "claude-sonnet-5-5"     # no gemini-vs-claude mismatch error


def test_defaults_per_provider():
    assert config.DEFAULT_LLM_MODELS == {"ollama": "qwen2.5:3b", "anthropic": "claude-sonnet-5-5",
                                         "gemini": "gemini-flash-latest"}


# ============================================================ how the provider classes are called (mocked)
class Recorder:
    calls: list = []

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)


def recorder(monkeypatch, target):
    cls = type("Rec", (Recorder,), {"calls": []})
    monkeypatch.setattr(target, cls)
    return cls


def test_anthropic_client_arguments_are_preserved(monkeypatch):
    rec = recorder(monkeypatch, "langchain_anthropic.ChatAnthropic")
    use(monkeypatch, "anthropic", anthropic=" " + FAKE_ANTHROPIC + " ")
    build_default_llm()
    assert rec.calls == [{"model": "claude-sonnet-5-5", "api_key": FAKE_ANTHROPIC, "max_tokens": config.LLM_MAX_TOKENS,
                          "timeout": 60, "max_retries": 2}]


def test_gemini_client_arguments(monkeypatch):
    rec = recorder(monkeypatch, "langchain_google_genai.ChatGoogleGenerativeAI")
    use(monkeypatch, "gemini", google=" " + FAKE_GOOGLE + " ", model=" gemini-2.5-flash ")
    build_default_llm()
    assert rec.calls == [{"model": "gemini-2.5-flash", "google_api_key": FAKE_GOOGLE, "max_output_tokens": config.LLM_MAX_TOKENS,
                          "timeout": 60, "max_retries": 2}]


def test_only_the_selected_provider_client_is_created(monkeypatch):
    a = recorder(monkeypatch, "langchain_anthropic.ChatAnthropic")
    g = recorder(monkeypatch, "langchain_google_genai.ChatGoogleGenerativeAI")
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE)
    build_default_llm()
    assert len(g.calls) == 1 and a.calls == []


def test_missing_gemini_package_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_google_genai", None)     # makes the import fail
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    assert "langchain-google-genai" in str(e.value) and "requirements.txt" in str(e.value)


@pytest.mark.parametrize("provider,target", [("anthropic", "langchain_anthropic.ChatAnthropic"),
                                            ("gemini", "langchain_google_genai.ChatGoogleGenerativeAI")])
def test_constructor_failures_never_echo_the_key(monkeypatch, provider, target):
    class Boom:
        def __init__(self, **kw):
            raise ValueError(f"rejected credential {FAKE_GOOGLE} {FAKE_ANTHROPIC}")
    monkeypatch.setattr(target, Boom)
    use(monkeypatch, provider, anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert FAKE_GOOGLE not in msg and FAKE_ANTHROPIC not in msg and "rejected credential" not in msg
    assert provider in msg and llm_cfg.KEY_ENV[provider] in msg and e.value.__cause__ is None


# ============================================================ secrets
@pytest.mark.parametrize("provider,key", [("anthropic", FAKE_ANTHROPIC), ("gemini", FAKE_GOOGLE)])
def test_keys_never_appear_in_client_repr_logs_or_output(monkeypatch, caplog, capsys, provider, key):
    use(monkeypatch, provider, anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE)
    with caplog.at_level("DEBUG"):
        llm = build_default_llm()
    seen = repr(llm) + str(llm) + f"{llm!s}" + caplog.text + capsys.readouterr().out + capsys.readouterr().err
    assert key not in seen


def test_redact_secrets_removes_configured_keys_and_key_shaped_strings(monkeypatch):
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC, google=FAKE_GOOGLE)
    monkeypatch.setattr(config, "NEO4J_PASSWORD", "s3cret-db-pass")
    other_google = "AIza" + "Q" * 35
    text = (f"401 for {FAKE_GOOGLE}; also {FAKE_ANTHROPIC}; db s3cret-db-pass; unknown {other_google}; "
            f"url https://x/v1/models/m:generate?key={other_google}&alt=json; headers x-goog-api-key: {other_google}")
    out = redact_secrets(text)
    for secret in (FAKE_GOOGLE, FAKE_ANTHROPIC, "s3cret-db-pass", other_google):
        assert secret not in out
    assert out.count("[redacted]") >= 5 and "401 for" in out and "alt=json" in out


def test_redact_secrets_leaves_ordinary_text_and_short_values_alone(monkeypatch):
    use(monkeypatch, "anthropic", anthropic="abc", google="")
    monkeypatch.setattr(config, "NEO4J_PASSWORD", "")
    assert redact_secrets("module BBB 2014J abc score 70") == "module BBB 2014J abc score 70"


def test_a_failed_model_call_is_logged_without_the_key(monkeypatch, tmp_path):
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    boom = RuntimeError(f"400 API key not valid: {FAKE_GOOGLE} at https://h/m:generateContent?key={FAKE_GOOGLE}")
    log = tmp_path / "log.jsonl"
    agent = AdvisorAgent(llm=ScriptedLLM([boom]), tools=FakeTools().specs(), log_path=log)
    r = agent.ask("hello")
    blob = json.dumps(r.log) + r.response + json.dumps(r.state["errors"]) + log.read_text(encoding="utf-8")
    assert r.status == st.ERROR and FAKE_GOOGLE not in blob and "[redacted]" in blob


TEXT_SUFFIXES = {".py", ".md", ".txt", ".example", ".yml", ".ini", ".cypher", ".toml", ".json"}


def test_no_real_looking_api_keys_anywhere_in_the_project():
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|sk-ant-[A-Za-z0-9_\-]{20,}")
    skip = {".venv", "__pycache__", ".pytest_cache", "chroma_db", "raw", "processed"}
    hits = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in TEXT_SUFFIXES | {""} and not any(part in skip for part in p.parts) and p.name != ".env":
            if p.stat().st_size < 2_000_000 and pattern.search(p.read_text(encoding="utf-8", errors="ignore")):
                hits.append(str(p.relative_to(ROOT)))
    assert hits == []


def test_env_example_documents_both_providers_without_secrets():
    lines = [l for l in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines() if "=" in l and not l.startswith("#")]
    env = dict(l.split("=", 1) for l in lines)
    assert env["LLM_PROVIDER"] == "ollama" and env["GOOGLE_API_KEY"] == "" and env["ANTHROPIC_API_KEY"] == ""
    assert env["OLLAMA_BASE_URL"] == "http://localhost:11434" and env["OLLAMA_MODEL"] == "qwen2.5:3b"
    assert "LLM_MODEL" in env and env["NEO4J_PASSWORD"] == "change-me-please"


# ============================================================ configuration is read from the environment
def _env_probe(env: dict) -> dict:
    import os
    code = ("import sys, json; sys.path.insert(0, '.'); from src import config;"
            "print(json.dumps({'provider': config.LLM_PROVIDER, 'model': config.LLM_MODEL}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                         env={**os.environ, **env})
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("env,expected", [
    ({"LLM_PROVIDER": "gemini", "LLM_MODEL": ""}, {"provider": "gemini", "model": "gemini-flash-latest"}),
    ({"LLM_PROVIDER": " Gemini ", "LLM_MODEL": "gemini-2.5-pro"}, {"provider": "gemini", "model": "gemini-2.5-pro"}),
    ({"LLM_PROVIDER": "anthropic", "LLM_MODEL": ""}, {"provider": "anthropic", "model": "claude-sonnet-5-5"}),
    ({"LLM_PROVIDER": "anthropic", "LLM_MODEL": "claude-opus-5-5"}, {"provider": "anthropic", "model": "claude-opus-5-5"}),
])
def test_provider_and_model_are_read_from_environment_variables(env, expected):
    assert _env_probe(env) == expected


# ============================================================ the agent with a selected provider
def test_agent_builds_the_selected_provider_and_binds_the_real_tools(monkeypatch):
    from langchain_anthropic import ChatAnthropic
    from langchain_google_genai import ChatGoogleGenerativeAI
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    agent = AdvisorAgent(log_path=None)
    assert isinstance(agent.llm, ChatGoogleGenerativeAI) and agent.runtime.decider is not None
    use(monkeypatch, "anthropic", anthropic=FAKE_ANTHROPIC)
    assert isinstance(AdvisorAgent(log_path=None).llm, ChatAnthropic)


def test_an_injected_llm_ignores_provider_settings(monkeypatch):
    use(monkeypatch, "nonsense")                                         # would be invalid, but nothing is built
    agent = AdvisorAgent(llm=ScriptedLLM([say("fine")]), tools=FakeTools().specs(), log_path=None)
    assert agent.ask("hi").status == st.COMPLETED


def test_gemini_style_responses_drive_the_agent(monkeypatch, tmp_path):
    """Gemini can return content as a list of text parts, with text next to function calls."""
    fake = FakeTools()
    mixed = AIMessage(content=[{"type": "text", "text": "Let me look that up."}],
                      tool_calls=[{"name": RAG_TOOL, "args": {"query": "plan"}, "id": "gem-1"}])
    parts = AIMessage(content=[{"type": "text", "text": "Plan "}, {"type": "text", "text": "weekly."}])
    agent = AdvisorAgent(llm=ScriptedLLM([mixed, parts]), tools=fake.specs(), log_path=tmp_path / "l.jsonl")
    r = agent.ask("how do I plan?")
    assert fake.count(RAG_TOOL) == 1 and r.status == st.COMPLETED
    assert r.response.startswith("Plan weekly.") and "Let me look that up" not in r.response


# ============================================================ Gemini request building (offline)
gemini = pytest.importorskip("langchain_google_genai")


def declarations():
    from langchain_google_genai import _function_utils as fu
    tools = [t.as_langchain_tool() for t in build_tools().values()]
    out = fu.convert_to_genai_function_declarations(tools)
    fns = []
    for item in (out if isinstance(out, list) else [out]):
        d = item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item
        fns += d.get("function_declarations", [])
    return {f["name"]: f["parameters"] for f in fns}


def test_the_four_agent_tools_convert_to_gemini_function_declarations():
    d = declarations()
    assert set(d) == {ML_TOOL, RAG_TOOL, GRAPH_TOOL, ASK_TOOL}
    assert d[ASK_TOOL]["required"] == ["question"] and d[RAG_TOOL]["required"] == ["query"]
    assert d[GRAPH_TOOL]["required"] == ["query_type"]


def test_optional_fields_become_nullable_and_enums_survive_for_gemini():
    d = declarations()
    pred = d[ML_TOOL]["properties"]
    assert pred["code_module"]["nullable"] is True and pred["score_mean"]["type"] == "NUMBER"
    assert pred["scenario"]["enum"] == ["early", "midterm"]
    assert set(d[GRAPH_TOOL]["properties"]["query_type"]["enum"]) == {
        "prerequisites", "dependents", "related", "resources", "topics_covered", "search", "schema"}
    assert d[GRAPH_TOOL]["properties"]["node_types"]["items"] == {"type": "STRING"}


def test_the_agents_own_validation_still_rejects_what_gemini_cannot_express(monkeypatch):
    """Gemini drops additionalProperties and numeric bounds from the declaration; the agent enforces them."""
    from src.agent.tools import run_tool
    tools = build_tools()
    assert run_tool(tools, GRAPH_TOOL, {"query_type": "prerequisites", "name": "x", "max_depth": 99})["error"].startswith("invalid_arguments")
    assert run_tool(tools, RAG_TOOL, {"query": "q", "surprise": 1})["error"].startswith("invalid_arguments")


def test_agent_message_history_converts_for_gemini_with_matching_function_responses():
    from langchain_google_genai import chat_models as cm
    parse = getattr(cm, "_parse_chat_history", None)
    if parse is None:
        pytest.skip("converter not available in this langchain-google-genai version")
    history = [SystemMessage("rules"), HumanMessage("predict me"),
               AIMessage(content="", tool_calls=[{"name": ASK_TOOL, "args": {"question": "module?"}, "id": "c1"}]),
               ToolMessage(content="Question shown to the student.", tool_call_id="c1", name=ASK_TOOL),
               HumanMessage("BBB 2014J"),
               AIMessage(content="", tool_calls=[{"name": RAG_TOOL, "args": {"query": "q"}, "id": "c2"},
                                                  {"name": GRAPH_TOOL, "args": {"query_type": "schema"}, "id": "c3"}]),
               ToolMessage(content=json.dumps({"status": "ok"}), tool_call_id="c2", name=RAG_TOOL),
               ToolMessage(content=json.dumps({"status": "error", "error": "neo4j_unavailable: x"}), tool_call_id="c3",
                           name=GRAPH_TOOL, status="error")]
    res = parse(history, convert_system_message_to_human=False)
    contents = res[1] if isinstance(res, tuple) else res
    assert [c.role for c in contents] == ["user", "model", "user", "user", "model", "user"]
    last = contents[-1].parts                                             # both results answer the two calls, in one turn
    assert [p.function_response.name for p in last] == [RAG_TOOL, GRAPH_TOOL]
    assert [p.function_call.name for p in contents[4].parts] == [RAG_TOOL, GRAPH_TOOL]


# ============================================================ UI and CLI messages follow the provider
def test_service_check_reports_the_selected_providers_key(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ui.rag_tool, "get_collection_stats", lambda *a, **k: {"status": "error", "data": None, "error": "collection_not_found: x"})
    monkeypatch.setattr(ui.graph_tool, "check_connection", lambda *a, **k: {"status": "error", "data": None, "error": "neo4j_unavailable: x"})
    use(monkeypatch, "gemini", anthropic=FAKE_ANTHROPIC, google="")
    s = ui.service_status()["Language model"]
    assert s["ok"] is False and "GOOGLE_API_KEY" in s["fix"] and "ANTHROPIC_API_KEY" not in s["fix"]
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    s = ui.service_status()["Language model"]
    assert s["ok"] is True and s["detail"] == "gemini model gemini-flash-latest" and FAKE_GOOGLE not in json.dumps(s)
    use(monkeypatch, "anthropic", anthropic="", google=FAKE_GOOGLE)
    assert "ANTHROPIC_API_KEY" in ui.service_status()["Language model"]["fix"]
    use(monkeypatch, "bogus", model="m")
    s = ui.service_status()["Language model"]
    assert s["ok"] is False and "LLM_PROVIDER" in s["fix"]


@pytest.mark.parametrize("provider,var", [("gemini", "GOOGLE_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_startup_message_names_the_right_key(monkeypatch, provider, var):
    use(monkeypatch, provider)
    agent, msg = ui.build_agent()
    assert agent is None and var in msg and "Restart" in msg
    other = "ANTHROPIC_API_KEY" if var == "GOOGLE_API_KEY" else "GOOGLE_API_KEY"
    assert other not in msg


@pytest.mark.parametrize("error,fragment", [
    ("ClientError: 400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key.", "GOOGLE_API_KEY"),
    ("ClientError: 403 PERMISSION_DENIED", "GOOGLE_API_KEY"),
    ("ClientError: 429 RESOURCE_EXHAUSTED quota exceeded", "rate-limiting"),
    ("GoogleAPIError: 503 UNAVAILABLE. This model is currently experiencing high demand.", "temporarily overloaded"),
    ("ServerError: 503 UNAVAILABLE the model is overloaded", "temporarily overloaded"),
    ("OverloadedError: 529 overloaded", "temporarily overloaded"),
    ("APIConnectionError: Connection error.", "could not be reached"),
    ("ServerError: 504 DEADLINE_EXCEEDED", "could not be reached"),
    ("ClientError: 404 NOT_FOUND models/x is not found for API version", "LLM_MODEL"),
    ("ChatGoogleGenerativeAIError: something unexpected", "terminal log"),
])
def test_gemini_errors_get_actionable_hints_without_exposing_the_message(monkeypatch, error, fragment):
    use(monkeypatch, "gemini", google=FAKE_GOOGLE)
    hint = ui.llm_error_hint([{"action": "decide", "status": "error", "error": error + f" {FAKE_GOOGLE}"}])
    assert fragment in hint and FAKE_GOOGLE not in hint and "INVALID_ARGUMENT" not in hint


def test_anthropic_hints_are_unchanged(monkeypatch):
    use(monkeypatch, "anthropic", anthropic=FAKE_ANTHROPIC)
    assert "ANTHROPIC_API_KEY" in ui.llm_error_hint([{"action": "decide", "status": "error", "error": "AuthenticationError: x"}])


@pytest.mark.parametrize("provider,var", [("gemini", "GOOGLE_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_cli_reports_a_missing_key_for_the_selected_provider(monkeypatch, capsys, provider, var):
    use(monkeypatch, provider)
    assert main(["hello"]) == 2
    err = capsys.readouterr().err
    assert var in err and "Configuration error" in err


def test_cli_reports_an_invalid_provider(monkeypatch, capsys):
    use(monkeypatch, "openai", model="m")
    assert main(["hello"]) == 2
    assert "LLM_PROVIDER" in capsys.readouterr().err
