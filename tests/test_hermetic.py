"""The test run must be independent of the developer's real .env and must never reach the internet."""
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from src import config
from src.agent import AdvisorAgent, AgentConfigError
from src.agent.cli import main
from src.agent.llm import build_default_llm

ROOT = Path(__file__).resolve().parent.parent


def test_llm_settings_are_pinned_to_the_defaults_with_no_keys():
    assert config.LLM_PROVIDER == "anthropic" and config.LLM_MODEL == "claude-sonnet-5-5"
    assert config.ANTHROPIC_API_KEY == "" and config.GOOGLE_API_KEY == ""


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_a_real_client_cannot_be_built_by_accident(provider):
    with pytest.raises(AgentConfigError):
        build_default_llm(provider=provider)
    with pytest.raises(AgentConfigError):
        AdvisorAgent()


def test_the_cli_cannot_reach_a_provider_without_an_explicitly_configured_key(capsys):
    assert main(["hello"]) == 2                       # configuration error, no request was made
    assert "Configuration error" in capsys.readouterr().err


@pytest.mark.parametrize("address", [("93.184.216.34", 80), ("8.8.8.8", 443), ("2606:4700:4700::1111", 443),
                                     ("generativelanguage.googleapis.com", 443)])
def test_connections_to_the_internet_are_refused(address):
    s = socket.socket(socket.AF_INET6 if ":" in address[0] else socket.AF_INET)
    try:
        with pytest.raises(RuntimeError, match="must not use the network"):
            s.connect(address)
        with pytest.raises(RuntimeError, match="must not use the network"):
            s.connect_ex(address)
    finally:
        s.close()


def test_local_connections_are_still_allowed():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket()
    try:
        client.connect(server.getsockname())          # loopback works: Neo4j and ChromaDB tests rely on it
    finally:
        client.close()
        server.close()


def test_the_environment_variable_for_offline_model_loading_is_set():
    import os
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_pinning_does_not_depend_on_how_pytest_is_started():
    """A fresh process that reads the real .env must still get pinned settings inside the tests."""
    code = ("import sys; sys.path.insert(0, '.'); import pytest; "
            "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_hermetic.py::test_llm_settings_are_pinned_to_the_defaults_with_no_keys']))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300,
                         env={**__import__("os").environ, "LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": "AIza" + "z" * 35,
                              "LLM_MODEL": "gemini-2.5-pro"})
    assert out.returncode == 0, out.stdout[-800:] + out.stderr[-400:]
