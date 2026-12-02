"""Hermetic test environment, applied to EVERY test.

Why: settings are read from the developer's real `.env`. Without this file a test that only blanks
ANTHROPIC_API_KEY would, on a machine whose `.env` selects Gemini with a real GOOGLE_API_KEY, build a
real Gemini client and send a real request. Two guards make that impossible:

1. LLM settings are pinned to the defaults with EMPTY API keys, whatever `.env` contains. A test that
   needs a provider or key sets its own (the provider tests do), and a test that forgets cannot
   authenticate anywhere: building the client raises a configuration error instead.
2. Network connections to anything but this machine are refused for the whole run (the services the
   tests use, Neo4j and ChromaDB, are local), the local Ollama port (11434) is refused too, and Hugging
   Face is put in offline mode.
"""
import ipaddress
import os
import socket

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # use the cached embedding model; never contact the Hub
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


OLLAMA_PORT = 11434      # a local model server is still a live model: tests must never call it


def _is_local(address) -> bool:
    if not isinstance(address, tuple):               # AF_UNIX path or similar: not a network address
        return True
    if len(address) > 1 and address[1] == OLLAMA_PORT:
        return False
    host = str(address[0])
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False                                  # a hostname other than localhost


def _guarded(real):
    def connect(self, address, *args, **kwargs):
        if not _is_local(address):
            raise RuntimeError(f"tests must not use the network (blocked connection to {address[0]!r})")
        return real(self, address, *args, **kwargs)
    return connect


socket.socket.connect = _guarded(_real_connect)
socket.socket.connect_ex = _guarded(_real_connect_ex)


@pytest.fixture(autouse=True)
def _hermetic_llm_settings(monkeypatch):
    from src import config
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_MODEL", config.DEFAULT_LLM_MODELS["anthropic"])
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "")     # an Ollama client cannot be built unless a test asks for it
    monkeypatch.setattr(config, "OLLAMA_MODEL", "")
