"""Ollama (local model) provider: configuration, validation, health check, Docker, and the agent on top.

No test talks to a model or to port 11434 (conftest refuses it). The real `ChatOllama` class is built and
driven through the agent, with only the HTTP call to the server replaced by canned Ollama responses.
"""
import json
import sys
import urllib.error
from pathlib import Path

import ollama
import pytest
import yaml
from langchain_core.messages import HumanMessage

from src import config
from src.agent import AdvisorAgent, AgentConfigError, llm as llm_cfg
from src.agent import state as st
from src.agent.llm import OLLAMA_CONTAINER, build_default_llm, check_ollama
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.ui import logic as ui
from tests.agent_helpers import FakeTools

ROOT = Path(__file__).resolve().parent.parent


def ollama_cfg(monkeypatch, url="http://localhost:11434", model="qwen2.5:3b", ctx="8192", temp="0", timeout="300",
               provider="ollama", max_tokens=None):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", url)
    monkeypatch.setattr(config, "OLLAMA_MODEL", model)
    monkeypatch.setattr(config, "OLLAMA_NUM_CTX", ctx)
    monkeypatch.setattr(config, "OLLAMA_TEMPERATURE", temp)
    monkeypatch.setattr(config, "OLLAMA_TIMEOUT", timeout)
    monkeypatch.setattr(config, "LLM_MODEL", model if provider == "ollama" else config.DEFAULT_LLM_MODELS.get(provider, ""))
    if max_tokens is not None:
        monkeypatch.setattr(config, "LLM_MAX_TOKENS", max_tokens)


# ============================================================ provider selection and construction
def test_ollama_builds_a_chat_ollama_client_without_any_api_key(monkeypatch):
    from langchain_ollama import ChatOllama
    ollama_cfg(monkeypatch)                                         # conftest leaves every API key empty
    llm = build_default_llm()
    assert isinstance(llm, ChatOllama) and llm.model == "qwen2.5:3b" and llm.base_url == "http://localhost:11434"
    assert (llm.num_ctx, llm.temperature, llm.num_predict) == (8192, 0.0, config.LLM_MAX_TOKENS)


def test_client_arguments_are_exactly_these_and_contain_nothing_gpu_specific(monkeypatch):
    calls = []

    class Rec:
        def __init__(self, **kw):
            calls.append(kw)
    monkeypatch.setattr("langchain_ollama.ChatOllama", Rec)
    ollama_cfg(monkeypatch, url="http://localhost:11434/", ctx="4096", temp="0.2", timeout="120", max_tokens=700)
    build_default_llm()
    assert calls == [{"model": "qwen2.5:3b", "base_url": "http://localhost:11434", "temperature": 0.2, "num_ctx": 4096,
                      "num_predict": 700, "keep_alive": "30m", "client_kwargs": {"timeout": 120.0}}]
    assert not {"num_gpu", "main_gpu", "num_thread"} & set(calls[0])           # keep_alive is a memory setting, not a GPU one


def test_provider_argument_selects_ollama_over_the_environment(monkeypatch):
    from langchain_ollama import ChatOllama
    ollama_cfg(monkeypatch, provider="anthropic")                   # environment says anthropic
    assert isinstance(build_default_llm(provider="ollama"), ChatOllama)


def test_ollama_ignores_other_providers_keys(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-" + "y" * 30)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "AIza" + "x" * 35)
    ollama_cfg(monkeypatch)
    seen = repr(build_default_llm())
    assert "sk-ant" not in seen and "AIza" not in seen


def test_the_model_argument_overrides_ollama_model(monkeypatch):
    ollama_cfg(monkeypatch)
    assert build_default_llm(model="llama3.2:3b").model == "llama3.2:3b"


@pytest.mark.parametrize("bad", ["claude-sonnet-5-5", "gemini-flash-latest", "Claude-3"])
def test_an_ollama_model_name_from_a_cloud_provider_is_rejected(monkeypatch, bad):
    ollama_cfg(monkeypatch, model=bad)
    with pytest.raises(AgentConfigError, match="OLLAMA_MODEL"):
        build_default_llm()


@pytest.mark.parametrize("model", ["qwen2.5:3b", "llama3.2:3b", "mistral", "hf.co/user/model:Q4_K_M"])
def test_ordinary_ollama_model_names_are_accepted(monkeypatch, model):
    ollama_cfg(monkeypatch, model=model)
    assert build_default_llm().model == model


# ============================================================ missing or invalid configuration
@pytest.mark.parametrize("blank", ["", "   "])
def test_missing_base_url_is_an_actionable_error(monkeypatch, blank):
    ollama_cfg(monkeypatch, url=blank)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "OLLAMA_BASE_URL" in msg and "http://localhost:11434" in msg and "http://ollama:11434" in msg


@pytest.mark.parametrize("blank", ["", "  "])
def test_missing_model_is_an_actionable_error(monkeypatch, blank):
    ollama_cfg(monkeypatch, model=blank)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    assert "OLLAMA_MODEL" in str(e.value) and f"docker exec -it {OLLAMA_CONTAINER} ollama pull" in str(e.value)


@pytest.mark.parametrize("bad", ["localhost:11434", "ftp://localhost:11434", "http://", "http://host:notaport",
                                 "http://ho st:11434", "javascript:alert(1)", "11434", "//localhost:11434"])
def test_invalid_base_urls_are_rejected(monkeypatch, bad):
    ollama_cfg(monkeypatch, url=bad)
    with pytest.raises(AgentConfigError, match="OLLAMA_BASE_URL"):
        build_default_llm()


@pytest.mark.parametrize("url,expected", [("http://localhost:11434", "http://localhost:11434"),
                                          ("http://localhost:11434/", "http://localhost:11434"),
                                          ("http://ollama:11434", "http://ollama:11434"),
                                          ("https://llm.example.org", "https://llm.example.org"),
                                          ("  http://127.0.0.1:11434  ", "http://127.0.0.1:11434")])
def test_valid_base_urls_are_normalised(monkeypatch, url, expected):
    ollama_cfg(monkeypatch, url=url)
    assert build_default_llm().base_url == expected


@pytest.mark.parametrize("field,value", [("ctx", "abc"), ("ctx", "100"), ("ctx", "999999999"), ("ctx", ""),
                                         ("temp", "hot"), ("temp", "-1"), ("temp", "9"),
                                         ("timeout", "soon"), ("timeout", "-5"), ("timeout", "1")])
def test_invalid_numeric_settings_name_the_setting(monkeypatch, field, value):
    ollama_cfg(monkeypatch, **{field: value})
    name = {"ctx": "OLLAMA_NUM_CTX", "temp": "OLLAMA_TEMPERATURE", "timeout": "OLLAMA_TIMEOUT"}[field]
    with pytest.raises(AgentConfigError, match=name):
        build_default_llm()


def test_invalid_provider_message_lists_ollama_first(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "['ollama', 'anthropic', 'gemini']" in msg and "LLM_PROVIDER=ollama" in msg


# ============================================================ initialization errors
def test_missing_langchain_ollama_package_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_ollama", None)
    ollama_cfg(monkeypatch)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    assert "langchain-ollama" in str(e.value) and "requirements.txt" in str(e.value)


def test_client_construction_errors_do_not_leak_details(monkeypatch):
    class Boom:
        def __init__(self, **kw):
            raise ValueError("internal detail: secret-token-123 at http://internal-host")
    monkeypatch.setattr("langchain_ollama.ChatOllama", Boom)
    ollama_cfg(monkeypatch)
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    msg = str(e.value)
    assert "secret-token-123" not in msg and "internal detail" not in msg and "ValueError" in msg and e.value.__cause__ is None


def test_building_the_client_never_contacts_the_server(monkeypatch):
    """conftest refuses port 11434: if construction opened a connection this would raise."""
    ollama_cfg(monkeypatch)
    build_default_llm()


# ============================================================ anthropic compatibility (existing provider)
def test_anthropic_still_works_next_to_ollama(monkeypatch):
    from langchain_anthropic import ChatAnthropic
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-" + "y" * 30)
    assert isinstance(build_default_llm(), ChatAnthropic)
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    with pytest.raises(AgentConfigError, match="ANTHROPIC_API_KEY"):
        build_default_llm()


def test_ollama_settings_do_not_affect_anthropic(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-" + "y" * 30)
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "not a url")
    assert build_default_llm().model == "claude-sonnet-5-5"


# ============================================================ health check (HTTP is injected)
def tags(*names):
    return lambda url, timeout: {"models": [{"name": n} for n in names]}


def test_health_check_ready(monkeypatch):
    ollama_cfg(monkeypatch)
    r = check_ollama(fetch=tags("qwen2.5:3b", "other:7b"))
    assert r["ok"] is True and "qwen2.5:3b ready" in r["detail"] and r["fix"] == ""


def test_health_check_server_down_gives_the_exact_start_command(monkeypatch):
    ollama_cfg(monkeypatch)

    def down(url, timeout):
        raise urllib.error.URLError("refused")
    r = check_ollama(fetch=down)
    assert r["ok"] is False and "not reachable" in r["detail"]
    assert "docker compose up -d ollama" in r["fix"] and "http://localhost:11434" in r["fix"]


def test_health_check_model_not_pulled_gives_the_exact_pull_command(monkeypatch):
    ollama_cfg(monkeypatch)
    r = check_ollama(fetch=tags("llama3.2:3b"))
    assert r["ok"] is False and "not downloaded" in r["detail"]
    assert f"docker exec -it {OLLAMA_CONTAINER} ollama pull qwen2.5:3b" in r["fix"]


def test_health_check_matches_latest_tag_and_never_raises(monkeypatch):
    ollama_cfg(monkeypatch, model="mistral")
    assert check_ollama(fetch=tags("mistral:latest"))["ok"] is True
    for weird in (lambda u, t: "not a dict", lambda u, t: {"models": "oops"}, lambda u, t: None):
        assert check_ollama(fetch=weird)["ok"] is False                 # garbage from the server is not an error


def test_health_check_reports_bad_configuration_without_a_request(monkeypatch):
    calls = []
    ollama_cfg(monkeypatch, url="not-a-url")
    assert check_ollama(fetch=lambda u, t: calls.append(u) or {})["ok"] is False and calls == []
    ollama_cfg(monkeypatch, model="")
    assert check_ollama(fetch=lambda u, t: calls.append(u) or {})["ok"] is False and calls == []


def test_health_check_uses_the_tags_endpoint_with_a_timeout_that_tolerates_slow_localhost(monkeypatch):
    """Regression: a 3 s timeout gave a false 'not reachable' on Windows, where the first localhost request takes ~3 s."""
    seen = []
    ollama_cfg(monkeypatch)
    check_ollama(fetch=lambda url, timeout: seen.append((url, timeout)) or {"models": []})
    assert seen == [("http://localhost:11434/api/tags", 10.0)]
    assert seen[0][1] >= 8.0


# ============================================================ UI messages for Ollama
def test_service_check_uses_the_ollama_health_check(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ui.rag_tool, "get_collection_stats", lambda *a, **k: {"status": "error", "data": None, "error": "collection_not_found: x"})
    monkeypatch.setattr(ui.graph_tool, "check_connection", lambda *a, **k: {"status": "error", "data": None, "error": "neo4j_unavailable: x"})
    ollama_cfg(monkeypatch)
    monkeypatch.setattr(llm_cfg, "check_ollama", lambda *a, **k: {"ok": False, "detail": "Ollama is not reachable at http://localhost:11434",
                                                                  "fix": "Start Ollama with `docker compose up -d ollama`."})
    s = ui.service_status()["Language model"]
    assert s["ok"] is False and "docker compose up -d ollama" in s["fix"]
    monkeypatch.setattr(llm_cfg, "check_ollama", lambda *a, **k: {"ok": True, "detail": "ollama model qwen2.5:3b ready", "fix": ""})
    assert ui.service_status()["Language model"]["ok"] is True


@pytest.mark.parametrize("error,fragment", [
    ("ConnectError: [WinError 10061] No connection could be made because the target machine actively refused it", "docker compose up -d ollama"),
    ("ConnectError: [Errno 11001] getaddrinfo failed", "http://localhost:11434"),
    ("ResponseError: model 'qwen2.5:3b' not found, try pulling it first (status code: 404)", "ollama pull qwen2.5:3b"),
    ("ReadTimeout: timed out", "OLLAMA_TIMEOUT"),
    ("ResponseError: model requires more system memory (4.2 GiB) than is available (1.1 GiB) (status code: 500)", "OLLAMA_NUM_CTX"),
])
def test_ollama_errors_get_specific_actionable_hints(monkeypatch, error, fragment):
    ollama_cfg(monkeypatch)
    hint = ui.llm_error_hint([{"action": "decide", "status": "error", "error": error}])
    assert fragment in hint and "WinError" not in hint and "status code" not in hint


def test_unrecognised_ollama_errors_fall_back_to_the_generic_hint(monkeypatch):
    ollama_cfg(monkeypatch)
    assert "terminal log" in ui.llm_error_hint([{"action": "decide", "status": "error", "error": "WeirdError: ???"}])


def test_startup_with_missing_ollama_configuration_is_actionable(monkeypatch):
    ollama_cfg(monkeypatch, url="")
    agent, msg = ui.build_agent()
    assert agent is None and "OLLAMA_BASE_URL" in msg and "Restart" in msg


# ============================================================ Docker Compose
@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_ollama_service_definition(compose):
    svc = compose["services"]["ollama"]
    assert svc["image"] == "ollama/ollama" and svc["container_name"] == "student-advisor-ollama"
    assert "11434:11434" in svc["ports"]
    assert svc["volumes"] == ["ollama_data:/root/.ollama"] and "ollama_data" in compose["volumes"]
    assert svc["profiles"] == ["ollama"]                                  # optional: not part of a plain `up`
    assert svc["environment"]["OLLAMA_MAX_LOADED_MODELS"] == "1" and svc["environment"]["OLLAMA_NUM_PARALLEL"] == "1"


def test_ollama_needs_no_gpu_and_has_no_startup_download(compose):
    svc = compose["services"]["ollama"]
    text = json.dumps(svc).lower()
    for forbidden in ("nvidia", "gpus", "deploy", "runtime", "devices", "pull", "command", "entrypoint"):
        assert forbidden not in text, forbidden                           # image default command: just serves


def test_existing_services_volumes_and_network_are_untouched(compose):
    neo = compose["services"]["neo4j"]
    assert neo["image"] == "neo4j:5" and neo["container_name"] == "spa-neo4j" and "profiles" not in neo
    assert neo["ports"] == ["7474:7474", "7687:7687"] and neo["volumes"] == ["neo4j_data:/data"]
    assert set(compose["volumes"]) == {"neo4j_data", "ollama_data"}
    assert "networks" not in compose and "networks" not in compose["services"]["ollama"]   # same default project network
    assert set(compose["services"]) == {"neo4j", "ollama"} and "name" not in compose      # one Compose project


# ============================================================ the agent on a real ChatOllama (HTTP mocked)
def reply(content="", calls=()):
    tool_calls = [ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name=n, arguments=a)) for n, a in calls]
    return ollama.ChatResponse(model="qwen2.5:3b", created_at="2026-01-01T00:00:00Z", done=True, done_reason="stop",
                               message=ollama.Message(role="assistant", content=content, tool_calls=tool_calls or None),
                               prompt_eval_count=10, eval_count=5)


@pytest.fixture()
def server(monkeypatch):
    """Replace only ollama.Client.chat: the real ChatOllama request building and response parsing run."""
    class Server:
        def __init__(self):
            self.script, self.requests = [], []

    s = Server()

    def chat(self, *args, **kwargs):
        s.requests.append(kwargs)
        item = s.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return iter([item])
    monkeypatch.setattr(ollama.Client, "chat", chat)
    ollama_cfg(monkeypatch)
    return s


def make_agent(tmp_path, fake=None):
    fake = fake or FakeTools()
    return AdvisorAgent(tools=fake.specs(), log_path=tmp_path / "log.jsonl"), fake    # real LLM factory -> ChatOllama


def tool_names(req):
    return [t["function"]["name"] for t in req.get("tools") or []]


def test_requests_carry_the_four_tools_and_the_configured_options(server, tmp_path):
    server.script = [reply("Hello!")]
    agent, _ = make_agent(tmp_path)
    assert agent.ask("hi").response.startswith("Hello!")
    req = server.requests[0]
    assert tool_names(req) == [ML_TOOL, RAG_TOOL, GRAPH_TOOL, "ask_user"] and req["model"] == "qwen2.5:3b"
    opts = dict(req["options"]) if not isinstance(req["options"], dict) else req["options"]
    assert opts.get("num_ctx") == 8192 and opts.get("temperature") == 0 and opts.get("num_predict") == config.LLM_MAX_TOKENS
    assert not {"num_gpu", "main_gpu"} & set(opts)
    assert req["messages"][0]["role"] == "system" and "Decision" not in req["messages"][0]["content"]   # constant, cacheable prefix
    assert req["messages"][-1]["role"] == "user" and "Decision 1 of 5" in req["messages"][-1]["content"]


def test_greeting_needs_no_tools(server, tmp_path):
    server.script = [reply("Hello! I can help with study advice.")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("Hi")
    assert fake.total == 0 and r.iterations == 1 and r.status == st.COMPLETED and len(server.requests) == 1


def test_rag_only(server, tmp_path):
    server.script = [reply("", [(RAG_TOOL, {"query": "time management"})]), reply("Plan your week.")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("How can I manage my time?")
    assert (fake.count(RAG_TOOL), fake.count(GRAPH_TOOL), fake.count(ML_TOOL)) == (1, 0, 0)
    assert "time_management_and_planning.md" in r.response and r.iterations == 2


def test_graph_only(server, tmp_path):
    server.script = [reply("", [(GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})]), reply("Learn pandas first.")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("What should I learn before Machine Learning Concepts?")
    assert (fake.count(GRAPH_TOOL), fake.count(RAG_TOOL), fake.count(ML_TOOL)) == (1, 0, 0)
    assert fake.calls[GRAPH_TOOL][0]["query_type"] == "prerequisites" and "NumPy Arrays -> Pandas DataFrames" in r.response


def test_multiple_tools_in_one_response(server, tmp_path):
    server.script = [reply("", [(RAG_TOOL, {"query": "study tips"}), (GRAPH_TOOL, {"query_type": "schema"})]), reply("Both used.")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("study tips and the graph structure")
    assert fake.count(RAG_TOOL) == fake.count(GRAPH_TOOL) == 1 and r.iterations == 2 and len(server.requests) == 2
    second = server.requests[1]["messages"]                                # tool results go back to the model as role=tool
    assert [m["role"] for m in second].count("tool") == 2


def test_clarification_then_continuation_keeps_the_counter(server, tmp_path):
    server.script = [reply("", [("ask_user", {"question": "Which module and presentation?"})]),
                     reply("", [(ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})]), reply("Estimated.")]
    agent, fake = make_agent(tmp_path)
    r1 = agent.ask("Predict my performance")
    assert r1.status == st.NEEDS_CLARIFICATION and "Which module" in r1.response and fake.total == 0
    r2 = agent.ask("BBB 2014J")
    assert r2.status == st.COMPLETED and r2.iterations == 3 and fake.count(ML_TOOL) == 1
    roles = [m["role"] for m in server.requests[1]["messages"]]
    assert roles[-4:-1] == ["assistant", "tool", "user"]                   # question, its result, then the student's reply
    assert roles[-1] == "user" and "Decision 2 of 5" in server.requests[1]["messages"][-1]["content"]   # trailing agent note


def test_five_decisions_then_a_forced_answer_without_tools(server, tmp_path):
    server.script = [reply("", [(RAG_TOOL, {"query": f"q{i}"})]) for i in range(7)]
    server.script[5:] = [reply("Best effort summary.")]                   # reply used by the forced composition call
    agent, fake = make_agent(tmp_path)
    r = agent.ask("keep searching")
    assert r.status == st.LIMIT_REACHED and r.iterations == 5 and fake.count(RAG_TOOL) == 5
    assert len(server.requests) == 6 and not server.requests[5].get("tools")      # 5 decisions + 1 tool-free composition
    assert "limit of 5 agent decisions" in r.response


def test_an_unreachable_server_is_a_clean_error_with_a_hint(server, tmp_path):
    import httpx
    server.script = [httpx.ConnectError("[WinError 10061] target machine actively refused it")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("hello")
    assert r.status == st.ERROR and fake.total == 0
    assert "docker compose up -d ollama" in ui.llm_error_hint(r.log)


def test_a_model_that_was_not_pulled_is_a_clean_error_with_a_hint(server, tmp_path):
    server.script = [ollama.ResponseError("model 'qwen2.5:3b' not found, try pulling it first", 404)]
    agent, _ = make_agent(tmp_path)
    r = agent.ask("hello")
    assert r.status == st.ERROR and "ollama pull qwen2.5:3b" in ui.llm_error_hint(r.log)


def test_a_model_that_ignores_tools_still_answers(server, tmp_path):
    """A small model may answer in prose instead of calling a tool; the agent accepts that as a final answer."""
    server.script = [reply("The prerequisites are pandas and descriptive statistics.")]
    agent, fake = make_agent(tmp_path)
    r = agent.ask("What should I learn before Machine Learning Concepts?")
    assert r.status == st.COMPLETED and fake.total == 0 and "Evidence" not in r.response   # no tool, so no evidence is claimed
