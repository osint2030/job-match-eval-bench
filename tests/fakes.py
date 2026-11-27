"""Shared test doubles."""

import numpy as np

from jobmatch.pipeline import ScoredJob, SearchResult
from jobmatch.toy import TOY_JOBS

# Each concept is one axis. Words listed under a concept light up that axis, which lets a "query"
# and a "job" that share no words still be close if they talk about the same concept.
CONCEPTS = [
    {"celery", "redis", "postgresql", "queues", "asynchronous", "queue", "relational"},  # backend
    {"react", "typescript", "redux", "interfaces"},  # frontend
    {"kubernetes", "terraform", "prometheus", "clusters"},  # infra
    {"pytorch", "mlflow", "models", "airflow"},  # ml
    {"spring", "hibernate", "rabbitmq", "enterprise"},  # java
    {"vulnerabilities", "owasp", "threat", "security"},  # security
    {"python", "sql", "reports", "dashboards"},  # analytics-ish
]


class ConceptEmbedder:
    name = "fake-concepts"
    dim = len(CONCEPTS) + 1

    def __init__(self):
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vec(self, text: str) -> np.ndarray:
        words = {w.strip(".,()[]:").lower() for w in text.split()}
        v = np.array([len(words & c) for c in CONCEPTS] + [0.01], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        self.doc_calls.append(list(texts))
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        self.query_calls.append(text)
        return self._vec(text)


TEXT_TO_ID = {j.text: j.id for j in TOY_JOBS}


class TableCrossEncoder:
    """Scores a document from a fixed id -> score table (default 0) and records every call."""

    name = "fake-ce"

    def __init__(self, table: dict[str, float]):
        self.table, self.calls = table, []

    def score(self, pairs):
        self.calls.append(list(pairs))
        return [self.table.get(TEXT_TO_ID[doc], 0.0) for _, doc in pairs]


class StubHybrid:
    """Returns a fixed fused ranking and records the k it was asked for."""

    def __init__(self, ids):
        self.ids, self.asked, self.queries = ids, [], []
        self.timings = {"rrf": 0.001}

    def search(self, query, k=10):
        self.asked.append(k)
        self.queries.append(query)
        hits = [ScoredJob(i, 1.0 / (r + 1), "rrf") for r, i in enumerate(self.ids[:k])]
        return SearchResult(hits, dict(self.timings))


FUSED_IDS = ["toy-1", "toy-2", "toy-3", "toy-4", "toy-5", "toy-6"]
