"""Disk cache for raw API responses (search results, query plans), for development reruns.

The reranker keeps its own cache (rerank.py) because it also caches across different top_n.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any


class ResponseCache:
    """Raw API responses on disk, keyed by the request, for development reruns.

    Entries older than `ttl_s` are ignored, so cached results go stale the way search results
    do. Only successful responses are written; a failed call is retried on the next run."""

    def __init__(self, directory: Path, ttl_s: float):
        self.directory = directory
        self.ttl_s = ttl_s

    def _path(self, key: Any) -> Path:
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.directory / f"{digest}.json"

    def get(self, key: Any) -> Any | None:
        path = self._path(key)
        try:
            if time.time() - path.stat().st_mtime > self.ttl_s:
                return None
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def put(self, key: Any, value: Any) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
