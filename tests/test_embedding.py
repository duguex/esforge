"""Tests for dft_utils.embedding — unified embedding client."""

import numpy as np
import pytest


def test_embed_returns_list():
    """embed() returns a list of floats."""
    from dft_utils.embedding import embed
    v = embed("test query")
    assert isinstance(v, list)
    assert len(v) > 0
    assert all(isinstance(x, float) for x in v)


def test_embed_deterministic():
    """Same input produces same embedding (within tolerance)."""
    from dft_utils.embedding import embed
    v1 = embed("hello world")
    v2 = embed("hello world")
    assert len(v1) == len(v2)
    assert all(abs(a - b) < 1e-5 for a, b in zip(v1, v2))


def test_different_inputs_different_embeddings():
    """Different inputs produce different embeddings."""
    from dft_utils.embedding import embed
    v1 = embed("alpha")
    v2 = embed("beta")
    diff = sum(abs(a - b) for a, b in zip(v1, v2))
    assert diff > 0.01, f"embeddings too similar: diff={diff}"


def test_embed_batch():
    """embed_batch returns one vector per input."""
    from dft_utils.embedding import embed_batch
    texts = ["first", "second", "third"]
    vectors = embed_batch(texts)
    assert len(vectors) == 3
    assert len(vectors[0]) == len(vectors[1])
    assert len(vectors[0]) > 0


def test_embed_numpy():
    """embed_numpy returns float32 array of expected shape."""
    from dft_utils.embedding import embed_numpy
    texts = ["a", "b"]
    arr = embed_numpy(texts)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.shape[0] == 2  # 2 texts
    assert arr.shape[1] > 0   # embedding dim
    # Vectors differ
    assert not np.allclose(arr[0], arr[1])


def test_available_backend():
    """available_backend returns a known backend name."""
    from dft_utils.embedding import available_backend, _EMBED_BACKEND
    # Trigger detection
    backend = available_backend()
    assert backend in ("nvidia_nim", "ollama", "sentence_transformers", "none")


@pytest.fixture
def isolated_embedding(monkeypatch, tmp_path):
    """Reset global detection and isolate credentials from the developer shell."""
    import dft_utils.embedding as client

    monkeypatch.setattr(client, "_EMBED_BACKEND", None)
    monkeypatch.setattr(client, "EMBEDDING_DIM", None)
    monkeypatch.setattr(client.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("ESFORGE_EMBED_BACKEND", raising=False)
    return client


def test_nim_backend_has_priority(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    monkeypatch.setattr(client, "_embed_nvidia_nim", lambda texts, *, input_type: [[1.0, 2.0] for _ in texts])
    monkeypatch.setattr(client, "_ollama_available", lambda: pytest.fail("Ollama should not be probed"))
    assert client.available_backend() == "nvidia_nim"


def test_ollama_backend_detected_without_nim_key(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setattr(client, "_ollama_available", lambda: True)
    monkeypatch.setattr(client, "_embed_ollama", lambda texts: [[1.0, 2.0] for _ in texts])
    assert client.available_backend() == "ollama"


def test_sentence_transformers_fallback_without_key_or_ollama(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setattr(client, "_ollama_available", lambda: False)
    monkeypatch.setattr(client, "_embed_sentence_transformers", lambda texts: [[1.0, 2.0] for _ in texts])
    assert client.available_backend() == "sentence_transformers"


def test_explicit_backend_overrides_priority(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    monkeypatch.setenv("ESFORGE_EMBED_BACKEND", "sentence_transformers")
    monkeypatch.setattr(client, "_embed_sentence_transformers", lambda texts: [[1.0, 2.0] for _ in texts])
    assert client.available_backend() == "sentence_transformers"


def test_nim_batches_sort_indices_and_mark_passages(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    calls = []

    def fake_post(url, payload, *, api_key):
        calls.append((url, payload))
        return {"data": [
            {"index": 1, "embedding": [3.0, 4.0]},
            {"index": 0, "embedding": [1.0, 2.0]},
        ]}

    monkeypatch.setattr(client, "_post_json", fake_post)
    vectors = client.embed_batch(["first", "second"], input_type="passage", batch_size=16)
    assert vectors == [[1.0, 2.0], [3.0, 4.0]]
    assert calls[0][1] == {
        "model": client.NVIDIA_EMBED_MODEL,
        "input": ["first", "second"],
        "encoding_format": "float",
        "input_type": "passage",
        "truncate": "END",
    }
    assert client.EMBEDDING_DIM == 2


def test_nim_batch_size_is_honored(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    calls = []

    def fake_post(url, payload, *, api_key):
        calls.append(payload["input"])
        return {"data": [{"index": i, "embedding": [float(i)]} for i in range(len(payload["input"]))]}

    monkeypatch.setattr(client, "_post_json", fake_post)
    client.embed_batch(["a", "b", "c"], batch_size=2)
    assert calls == [["a", "b"], ["c"]]


def test_api_key_bashrc_fallback(isolated_embedding, monkeypatch, tmp_path):
    client = isolated_embedding
    (tmp_path / ".bashrc").write_text('export NVIDIA_API_KEY="test-only-key"\n')
    assert client.load_api_key() == "test-only-key"


def test_rerank_falls_back_without_key(isolated_embedding):
    assert isolated_embedding.rerank("query", ["document"]) is None


def test_rerank_falls_back_on_network_failure(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    monkeypatch.setattr(client, "_post_json", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))
    assert client.rerank("query", ["document"]) is None


def test_rerank_sorts_and_truncates(isolated_embedding, monkeypatch):
    client = isolated_embedding
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only-key")
    calls = []

    def fake_post(url, payload, *, api_key):
        calls.append(payload)
        return {"rankings": [{"index": 0, "logit": 0.1}, {"index": 1, "logit": 2.0}]}

    monkeypatch.setattr(client, "_post_json", fake_post)
    ranked = client.rerank("q", ["a", "b"], top_k=1)
    assert ranked == [{"index": 1, "logit": 2.0}]
    assert calls[0]["query"] == {"text": "q"}
    assert calls[0]["passages"] == [{"text": "a"}, {"text": "b"}]
