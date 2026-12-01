import importlib

import pytest

from chatbot import config


@pytest.fixture
def reload(monkeypatch):
    def load(**env):
        for name in ("EMBEDDER_REPO", "GGUF_REPO", "GGUF_FILE", "GGUF_REVISION"):
            # Empty counts as unset, and stops a local .env from filling the value in.
            monkeypatch.setenv(name, env.get(name, ""))
        return importlib.reload(config)

    yield load
    monkeypatch.undo()
    importlib.reload(config)


def test_model_folders_are_named_after_the_repos(reload):
    loaded = reload(EMBEDDER_REPO="org/some-embedder", GGUF_REPO="org/some-llm-GGUF")
    assert loaded.EMBEDDER_DIR == loaded.SHARED / "models" / "some-embedder"
    assert loaded.GGUF_DIR == loaded.SHARED / "models" / "some-llm-GGUF"


def test_the_pinned_revision_applies_only_to_the_default_llm(reload):
    assert len(reload().GGUF_REVISION) == 40
    assert reload(GGUF_REPO="org/other-GGUF").GGUF_REVISION == "main"
    assert reload(GGUF_REPO="org/other-GGUF", GGUF_REVISION="abc").GGUF_REVISION == "abc"
