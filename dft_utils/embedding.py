"""Unified embedding and reranking client with lazy, stdlib HTTP backends.

NVIDIA NIM is primary when an API key is available, followed by local Ollama
and finally sentence-transformers. Imports of optional backends stay lazy so
CLI cold start remains fast.

Environment
-----------
ESFORGE_EMBED_BACKEND : nvidia_nim | ollama | sentence_transformers (auto if unset)
NVIDIA_API_KEY        : NIM credential (optional fallback: export in ~/.bashrc)
NVIDIA_EMBED_MODEL    : default nvidia/nemotron-3.5-embed-8b
NVIDIA_EMBED_URL      : default https://integrate.api.nvidia.com/v1/embeddings
NVIDIA_RERANK_MODEL   : default nvidia/nemotron-3.5-rerank-8b
NVIDIA_RERANK_URL     : default NVIDIA NIM reranking endpoint
OLLAMA_URL            : default http://localhost:11434
OLLAMA_MODEL          : default nomic-embed-text
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# ── Config ────────────────────────────────────────────────────────────

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "nomic-embed-text")
NVIDIA_EMBED_MODEL = os.environ.get("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b")
NVIDIA_EMBED_URL = os.environ.get(
    "NVIDIA_EMBED_URL", "https://integrate.api.nvidia.com/v1/embeddings"
)
NVIDIA_RERANK_MODEL = os.environ.get("NVIDIA_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b")
NVIDIA_RERANK_URL = os.environ.get(
    "NVIDIA_RERANK_URL",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking",
)
EMBEDDING_DIM: int | None = None  # set after first call


class EmbeddingDimError(ValueError):
    """Query vector and indexed vectors are not the same dimension.

    Raised rather than silently degrading so a backend/model change never
    produces subtly-wrong rankings.
    """


# ── Backends ──────────────────────────────────────────────────────────

def load_api_key() -> str | None:
    """Return the NIM key from the environment or an export in ~/.bashrc.

    The key is never logged or embedded in errors. Parsing uses stdlib only;
    dynamic shell expressions are deliberately ignored.
    """
    value = os.environ.get("NVIDIA_API_KEY", "").strip()
    if value:
        return value
    bashrc = Path.home() / ".bashrc"
    try:
        lines = bashrc.read_text(errors="ignore").splitlines()
    except OSError:
        return None
    for line in lines:
        match = re.match(r"^\s*export\s+NVIDIA_API_KEY=(.+)$", line.strip())
        if not match:
            continue
        value = match.group(1).strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        else:
            value = value.split("#", 1)[0].strip()
        if value and not value.startswith("$"):
            return value
    return None


def _ollama_available() -> bool:
    """Check if the Ollama server is reachable."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _post_json(url: str, payload: dict, *, api_key: str) -> dict:
    """POST JSON with bounded retry/backoff for rate limits and server errors."""
    body = json.dumps(payload).encode()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    for attempt in range(4):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"NVIDIA NIM request failed (HTTP {exc.code})") from exc
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError("NVIDIA NIM request failed") from exc
        time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError("NVIDIA NIM request failed")


def _embed_nvidia_nim(texts: list[str], *, input_type: str) -> list[list[float]]:
    api_key = load_api_key()
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY is not configured")
    payload = {
        "model": NVIDIA_EMBED_MODEL,
        "input": texts,
        "encoding_format": "float",
        "input_type": input_type,
        "truncate": "END",
    }
    response = _post_json(NVIDIA_EMBED_URL, payload, api_key=api_key)
    data = response.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        raise RuntimeError("NVIDIA NIM returned an unexpected embedding count")
    ordered = sorted(data, key=lambda item: int(item["index"]))
    vectors = [[float(x) for x in item["embedding"]] for item in ordered]
    if any(not vector for vector in vectors) or len({len(v) for v in vectors}) != 1:
        raise RuntimeError("NVIDIA NIM returned inconsistent embedding dimensions")
    return vectors


def _embed_ollama(texts: list[str]) -> list[list[float]]:
    """Embed via the local Ollama HTTP API.

    The Ollama server is a system service, independent of the Python
    environment; ``POST /api/embeddings`` is its stable interface. Importing the
    ``ollama`` pip package made backend selection depend on an undeclared
    optional dependency rather than on the server being reachable.
    """
    results: list[list[float]] = []
    for text in texts:
        body = json.dumps({"model": OLLAMA_MODEL, "prompt": text}).encode()
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/embeddings", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise RuntimeError(f"Ollama embeddings request failed: {exc}") from exc
        vector = payload.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Ollama embeddings response has no 'embedding' vector")
        results.append([float(x) for x in vector])
    return results


def _embed_sentence_transformers(texts: list[str]) -> list[list[float]]:
    """Embed via SentenceTransformer (in-process fallback)."""
    os.environ.setdefault("USE_TF", "0")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    import numpy as np
    vecs = model.encode(texts, show_progress_bar=False)
    return vecs.tolist() if isinstance(vecs, np.ndarray) else list(vecs)


def _select_backend() -> str:
    explicit = os.environ.get("ESFORGE_EMBED_BACKEND", "").strip().lower()
    if explicit:
        if explicit not in ("nvidia_nim", "ollama", "sentence_transformers"):
            raise ValueError(f"unknown ESFORGE_EMBED_BACKEND: {explicit}")
        return explicit
    if load_api_key():
        return "nvidia_nim"
    if _ollama_available():
        return "ollama"
    return "sentence_transformers"


# ── Public API ────────────────────────────────────────────────────────

_EMBED_BACKEND: str | None = None


def embed(text: str, *, input_type: str = "query") -> list[float]:
    """Embed one text; use ``input_type='passage'`` when indexing documents."""
    return embed_batch([text], input_type=input_type)[0]


def embed_batch(
    texts: list[str], *, input_type: str = "passage", batch_size: int = 16
) -> list[list[float]]:
    """Embed texts with NIM batches (default), Ollama or sentence-transformers.

    NIM accepts at most 16 inputs per request here; smaller batches also bound
    request size for unusually long documents. Empty input returns ``[]``.
    """
    global _EMBED_BACKEND, EMBEDDING_DIM

    if not texts:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if _EMBED_BACKEND is None:
        _EMBED_BACKEND = _select_backend()
    backend = _EMBED_BACKEND

    if backend == "nvidia_nim":
        results = []
        for start in range(0, len(texts), batch_size):
            results.extend(
                _embed_nvidia_nim(texts[start:start + batch_size], input_type=input_type)
            )
    elif backend == "ollama":
        results = _embed_ollama(texts)
    else:
        results = _embed_sentence_transformers(texts)

    if not results or len(results) != len(texts):
        raise RuntimeError("embedding backend returned an unexpected count")
    if len({len(vector) for vector in results}) != 1:
        raise EmbeddingDimError("embedding backend returned inconsistent dimensions")
    if EMBEDDING_DIM is not None and EMBEDDING_DIM != len(results[0]):
        raise EmbeddingDimError(
            f"embedding dimension changed from {EMBEDDING_DIM} to {len(results[0])}"
        )
    EMBEDDING_DIM = len(results[0])
    return results


def embed_numpy(texts: list[str], *, input_type: str = "passage") -> "Any":
    """Embed documents as a float32 array (for bulk indexing)."""
    import numpy as np
    return np.asarray(embed_batch(texts, input_type=input_type), dtype=np.float32)


def available_backend() -> str:
    """Return the selected backend name, detecting it lazily on first use."""
    if _EMBED_BACKEND is None:
        embed("ping")
    return _EMBED_BACKEND or "none"


def rerank_available() -> bool:
    """Whether a NIM reranking credential is configured (no network request)."""
    return load_api_key() is not None


def rerank(
    query: str, documents: list[str], *, top_k: int | None = None
) -> list[dict] | None:
    """Rerank documents with NIM; return ``None`` when unavailable.

    Each returned item contains the original ``index`` and NIM ``logit``.
    Missing credentials, network errors and malformed responses are deliberately
    non-fatal so pure FTS5 search remains usable.
    """
    api_key = load_api_key()
    if not api_key or not documents:
        return None
    payload = {
        "model": NVIDIA_RERANK_MODEL,
        "query": {"text": query[:2000]},
        "passages": [{"text": doc[:2000]} for doc in documents],
        "truncate": "END",
    }
    try:
        response = _post_json(NVIDIA_RERANK_URL, payload, api_key=api_key)
        rankings = response.get("rankings")
        if not isinstance(rankings, list):
            return None
        result = []
        for item in rankings:
            index = int(item["index"])
            if not 0 <= index < len(documents):
                return None
            result.append({"index": index, "logit": float(item["logit"])})
        result.sort(key=lambda item: item["logit"], reverse=True)
        return result if top_k is None else result[:top_k]
    except Exception:
        return None

def embedding_dim() -> int:
    """Dimension of the currently-active embedding backend.

    Trigger an embed if not yet known. Raises if no backend is available.
    """
    if EMBEDDING_DIM is None:
        embed("ping")
    if EMBEDDING_DIM is None:
        raise EmbeddingDimError("embedding backend unavailable; cannot determine dim")
    return EMBEDDING_DIM


def array_dim(rows: "Any") -> int:
    """Column dimension of a 2-D numpy array (rows x D)."""
    import numpy as np
    arr = np.asarray(rows)
    if arr.ndim != 2:
        raise EmbeddingDimError(f"expected 2-D [N, D] array, got shape {arr.shape}")
    return int(arr.shape[1])


def normalize_array(rows: "Any") -> "Any":
    """L2-normalize each row of a ``[N, D]`` array in place-safe manner.

    Zero-norm rows stay zero (avoids NaN). Returns a new array.
    """
    import numpy as np
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise EmbeddingDimError(f"expected 2-D [N, D] array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def normalize_vector(v: "Any") -> "Any":
    """L2-normalize a single ``[D]`` vector."""
    import numpy as np
    vec = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine_row_scores(query_vec: "Any", doc_rows: "Any") -> "Any":
    """Cosine similarity of ``query_vec`` against every row of ``doc_rows``.

    Guards that both sides share a dimension before any dot product, and
    L2-normalizes both sides so the result is a true cosine in ``[-1, 1]``.
    Raises :class:`EmbeddingDimError` on mismatch — never silently degrades.
    """
    import numpy as np
    q = np.asarray(query_vec, dtype=np.float32)
    docs = np.asarray(doc_rows, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if q.ndim != 2 or docs.ndim != 2:
        raise EmbeddingDimError(
            f"expected 2-D query [{q.shape}] and docs [{docs.shape}]"
        )
    if q.shape[1] != docs.shape[1]:
        raise EmbeddingDimError(
            f"query dim {q.shape[1]} != indexed dim {docs.shape[1]}; "
            "embedding backend changed or index was built with a different model"
        )
    q_n = normalize_vector(q[0]).reshape(1, -1)
    docs_n = normalize_array(docs)
    return np.dot(docs_n, q_n.T).flatten()
