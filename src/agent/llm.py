"""LLM provider configuration for the agent: Ollama (default, local), Anthropic or Gemini, via LangChain.

Provider selection is explicit (LLM_PROVIDER). Ollama runs a local model and needs no API key, only a
reachable server (OLLAMA_BASE_URL) and a pulled model (OLLAMA_MODEL). Anthropic and Gemini each read only
their own key (ANTHROPIC_API_KEY / GOOGLE_API_KEY); there is no silent fallback between providers.
Nothing here sends a request when a chat object is built, and keys are never printed or logged.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Callable
from urllib.parse import urlsplit

from src import config

SUPPORTED_PROVIDERS = ("ollama", "anthropic", "gemini")
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GOOGLE_API_KEY"}
MODEL_PREFIX = {"anthropic": "claude", "gemini": "gemini"}   # sanity check for a model/provider mix-up
KEY_HELP = {
    "anthropic": ("ANTHROPIC_API_KEY is not set. Add an Anthropic API key to your .env file "
                  "(created in the Anthropic Console; a Claude Pro/claude.ai subscription does not include API access)."),
    "gemini": ("GOOGLE_API_KEY is not set. Add a Gemini API key to your .env file "
               "(created in Google AI Studio) and keep LLM_PROVIDER=gemini."),
}
OLLAMA_CONTAINER = "student-advisor-ollama"
OLLAMA_START_HELP = ("Start Ollama with `docker compose up -d ollama`. From Python running on Windows set "
                     "OLLAMA_BASE_URL=http://localhost:11434 in `.env` (the name `ollama` only resolves inside Docker).")


def ollama_pull_help(model: str) -> str:
    return f"Download the model once with `docker exec -it {OLLAMA_CONTAINER} ollama pull {model or 'qwen2.5:3b'}`."


class AgentConfigError(RuntimeError):
    """The agent cannot start because required configuration is missing or invalid.
    Messages name settings, never their values (except non-secret URLs and model names)."""


def normalise_provider(provider: Any) -> str:
    return provider.strip().lower() if isinstance(provider, str) else ""


def active_provider() -> str:
    """The provider selected in the environment (read at call time)."""
    return normalise_provider(config.LLM_PROVIDER)


def key_env_name(provider: str | None = None) -> str:
    prov = normalise_provider(provider) if provider is not None else active_provider()
    return KEY_ENV.get(prov, "OLLAMA_BASE_URL" if prov == "ollama" else "the API key")


def configured_key(provider: str) -> str:
    if provider not in KEY_ENV:
        return ""                                       # Ollama needs no key
    key = config.ANTHROPIC_API_KEY if provider == "anthropic" else config.GOOGLE_API_KEY
    return key if isinstance(key, str) else ""


def missing_key_message(provider: str) -> str:
    return KEY_HELP[provider]


def _resolve_model(provider: str, model: str | None) -> str:
    if model is not None:
        return model
    if provider == "ollama":
        return config.OLLAMA_MODEL
    if provider == active_provider():
        return config.LLM_MODEL                         # LLM_MODEL (or this provider's default)
    return config.DEFAULT_LLM_MODELS[provider]          # LLM_MODEL belongs to the other provider


def _check_model_belongs(provider: str, name: str) -> None:
    for other, prefix in MODEL_PREFIX.items():
        if other != provider and name.lower().startswith(prefix):
            fix = "OLLAMA_MODEL" if provider == "ollama" else "LLM_MODEL"
            raise AgentConfigError(f"{fix}={name!r} looks like a {other} model but LLM_PROVIDER={provider}. "
                                   f"Change {fix} (for example {config.DEFAULT_LLM_MODELS[provider]}) or LLM_PROVIDER in .env.")


# ----------------------------------------------------------------------------- Ollama
def _ollama_url(value: Any) -> str:
    """Validate OLLAMA_BASE_URL (http/https, host, optional valid port) and drop a trailing slash."""
    if not isinstance(value, str) or not value.strip():
        raise AgentConfigError("OLLAMA_BASE_URL is empty. Set it in .env: http://localhost:11434 when Python runs on "
                               "Windows, or http://ollama:11434 when the app runs inside the Docker network.")
    url = value.strip()
    try:
        parts = urlsplit(url)
        port = parts.port                                # raises ValueError for a bad port
    except ValueError:
        port, parts = -1, None
    if parts is None or port == -1 or parts.scheme not in ("http", "https") or not parts.hostname or re.search(r"\s", url):
        raise AgentConfigError(f"OLLAMA_BASE_URL={value.strip()!r} is not a valid URL. Use a full address such as "
                               "http://localhost:11434 (Python on Windows) or http://ollama:11434 (inside Docker).")
    return url.rstrip("/")


def _number(raw: Any, name: str, cast: Callable[[str], Any], lo: float, hi: float) -> Any:
    try:
        value = cast(str(raw).strip())
    except ValueError:
        raise AgentConfigError(f"{name} must be a number between {lo:g} and {hi:g} (got {str(raw).strip()!r}).") from None
    if not lo <= value <= hi:
        raise AgentConfigError(f"{name} must be between {lo:g} and {hi:g} (got {value:g}).")
    return value


def _keep_alive(raw: str) -> str | int:
    """'30m' / '1h' / '-1' (forever) / '0' (unload at once) as Ollama expects them."""
    text = str(raw or "").strip() or "30m"
    if text.lstrip("-").isdigit():
        return int(text)
    if not re.fullmatch(r"\d+(\.\d+)?(ms|s|m|h)", text):
        raise AgentConfigError(f"OLLAMA_KEEP_ALIVE must look like 30m, 1h, 90s or -1 (got {text!r}).")
    return text


def _build_ollama(model: str | None) -> Any:
    base = _ollama_url(config.OLLAMA_BASE_URL)
    name = _resolve_model("ollama", model)
    if not isinstance(name, str) or not name.strip():
        raise AgentConfigError("OLLAMA_MODEL is empty. Set it in .env (for example qwen2.5:3b). "
                               + ollama_pull_help(config.DEFAULT_LLM_MODELS["ollama"]))
    name = name.strip()
    _check_model_belongs("ollama", name)
    num_ctx = _number(config.OLLAMA_NUM_CTX, "OLLAMA_NUM_CTX", int, 512, 131072)
    temperature = _number(config.OLLAMA_TEMPERATURE, "OLLAMA_TEMPERATURE", float, 0.0, 2.0)
    timeout = _number(config.OLLAMA_TIMEOUT, "OLLAMA_TIMEOUT", float, 5.0, 3600.0)
    try:
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise AgentConfigError("LLM_PROVIDER=ollama needs the 'langchain-ollama' package: "
                                   "run  python -m pip install -r requirements.txt") from exc
        # No GPU-specific options on purpose: Ollama picks CPU or GPU by itself. The client is created lazily,
        # so building it never contacts the server.
        # keep_alive is sent with every request: without it the server unloads the model after its own default
        # (5 minutes) and the next question pays the 20+ second reload plus the whole prompt again.
        return ChatOllama(model=name, base_url=base, temperature=temperature, num_ctx=num_ctx,
                          num_predict=config.LLM_MAX_TOKENS, keep_alive=_keep_alive(config.OLLAMA_KEEP_ALIVE),
                          client_kwargs={"timeout": timeout})
    except AgentConfigError:
        raise
    except Exception as exc:
        raise AgentConfigError(f"Could not create the ollama client ({type(exc).__name__}). "
                               "Check OLLAMA_BASE_URL and OLLAMA_MODEL in .env.") from None


def _http_get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:   # scheme already restricted to http/https
        return json.loads(resp.read().decode("utf-8"))


def check_ollama(base_url: str | None = None, model: str | None = None,
                 fetch: Callable[[str, float], Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    """Is the Ollama server reachable and the model downloaded? Never raises; returns {ok, detail, fix}.
    `fetch(url, timeout) -> parsed JSON` is injectable so tests never touch the network. The default timeout is
    generous on purpose: on Windows the first request to `localhost` can take about 3 s (IPv6 lookup first), and a
    false "not reachable" would send the user to restart a server that is fine."""
    try:
        base = _ollama_url(base_url if base_url is not None else config.OLLAMA_BASE_URL)
    except AgentConfigError as exc:
        return {"ok": False, "detail": "OLLAMA_BASE_URL is missing or invalid", "fix": str(exc)}
    name = (model if model is not None else config.OLLAMA_MODEL or "").strip()
    if not name:
        return {"ok": False, "detail": "OLLAMA_MODEL is empty",
                "fix": "Set OLLAMA_MODEL in `.env` (for example qwen2.5:3b). " + ollama_pull_help("")}
    try:
        data = (fetch or _http_get_json)(f"{base}/api/tags", timeout)
        models = [m.get("name") or m.get("model") for m in (data.get("models") or []) if isinstance(m, dict)]
    except Exception:
        return {"ok": False, "detail": f"Ollama is not reachable at {base}", "fix": OLLAMA_START_HELP}
    if name in models or (":" not in name and f"{name}:latest" in models):
        return {"ok": True, "detail": f"ollama model {name} ready at {base}", "fix": ""}
    return {"ok": False, "detail": f"Ollama is running but the model {name} is not downloaded", "fix": ollama_pull_help(name)}


# ----------------------------------------------------------------------------- factory
def build_default_llm(model: str | None = None, api_key: str | None = None, provider: str | None = None) -> Any:
    """Create the chat model from environment configuration.

    provider: "ollama", "anthropic" or "gemini" (default: LLM_PROVIDER). Ollama needs no key. For the others the
    key comes from the provider's own variable (Anthropic API access is separate from a Claude Pro subscription;
    Gemini keys come from Google AI Studio). No request is sent when the object is created.
    """
    prov = normalise_provider(provider) if provider is not None else active_provider()
    if prov not in SUPPORTED_PROVIDERS:
        raise AgentConfigError(f"LLM_PROVIDER must be one of {list(SUPPORTED_PROVIDERS)} "
                               f"(got {config.LLM_PROVIDER!r}). Set LLM_PROVIDER=ollama in .env for the local model."
                               if provider is None else
                               f"provider must be one of {list(SUPPORTED_PROVIDERS)}.")
    if prov == "ollama":
        return _build_ollama(model)
    key = api_key if api_key is not None else configured_key(prov)
    if not isinstance(key, str) or not key.strip():
        raise AgentConfigError(missing_key_message(prov))
    name = _resolve_model(prov, model)
    if not isinstance(name, str) or not name.strip():
        raise AgentConfigError(f"LLM_MODEL is empty; set it in .env (for {prov}, for example "
                               f"{config.DEFAULT_LLM_MODELS[prov]}).")
    name = name.strip()
    _check_model_belongs(prov, name)
    try:
        if prov == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=name, api_key=key.strip(), max_tokens=config.LLM_MAX_TOKENS,
                                 timeout=60, max_retries=2)
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise AgentConfigError("LLM_PROVIDER=gemini needs the 'langchain-google-genai' package: "
                                   "run  python -m pip install -r requirements.txt") from exc
        return ChatGoogleGenerativeAI(model=name, google_api_key=key.strip(), max_output_tokens=config.LLM_MAX_TOKENS,
                                      timeout=60, max_retries=2)
    except AgentConfigError:
        raise
    except Exception as exc:       # never echo the exception text: it could contain the key
        raise AgentConfigError(f"Could not create the {prov} client ({type(exc).__name__}). "
                               f"Check LLM_MODEL and {KEY_ENV[prov]} in .env.") from None


# ----------------------------------------------------------------------------- secrets
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                     # Google API keys
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),                  # Anthropic API keys
    re.compile(r"(?i)([?&]key=)[^&\s\"']+"),                    # key=... in request URLs
    re.compile(r"(?i)(x-goog-api-key|x-api-key|authorization)(['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"),
]


def redact_secrets(text: str) -> str:
    """Remove API keys and the database password from text before it is logged or shown."""
    out = str(text)
    for secret in (config.ANTHROPIC_API_KEY, config.GOOGLE_API_KEY, config.NEO4J_PASSWORD):
        if isinstance(secret, str) and len(secret.strip()) >= 6:
            out = out.replace(secret.strip(), "[redacted]")
    out = _SECRET_PATTERNS[0].sub("[redacted]", out)
    out = _SECRET_PATTERNS[1].sub("[redacted]", out)
    out = _SECRET_PATTERNS[2].sub(r"\1[redacted]", out)
    out = _SECRET_PATTERNS[3].sub(r"\1\2[redacted]", out)
    return out
