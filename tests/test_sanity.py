"""Phase 1 sanity checks: imports and config."""
import importlib

import pytest

MODULES = [
    "langgraph", "langchain", "langchain_anthropic", "langchain_google_genai", "langchain_ollama", "sklearn", "pandas",
    "joblib", "chromadb", "neo4j", "sentence_transformers", "streamlit", "dotenv",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_config_defaults():
    from src import config
    assert config.MAX_ITERATIONS == 5
    assert config.MODEL_DIR.name == "models"
    assert config.OULAD_DIR.name == "oulad"
