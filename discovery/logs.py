"""Structured logging (Phase 8.2).

Modules log as before (`log = logging.getLogger(__name__)`); events worth querying carry
fields in `extra`, always with an `event` name:

    log.info("run finished", extra={"event": "run_finished", "status": "completed", ...})

`bind(**fields)` adds fields to every record logged inside it, in this task and the tasks
it starts (contextvars), so a run's records all carry its run_id, exam_domain_id and level,
and a worker's its job_id, without passing them around.

`configure(json_output=True)` writes one JSON object per line to stderr: ts, severity,
logger, msg, then the bound and `extra` fields (and exc for a traceback). With json_output=False
it's the plain format the CLIs always used.
"""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_context: ContextVar[dict[str, Any] | None] = ContextVar("log_context", default=None)

# Attributes every LogRecord has; anything else on a record came from `extra` or bind().
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}

PLAIN_FORMAT = "%(levelname)s %(name)s: %(message)s"


@contextmanager
def bind(**fields: Any) -> Iterator[None]:
    token = _context.set({**(_context.get() or {}), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def bound() -> dict[str, Any]:
    """The fields bound here (for tests and debugging)."""
    return dict(_context.get() or {})


class ContextFilter(logging.Filter):
    """Copies the bound fields onto each record; a field given in `extra` wins."""

    def filter(self, record: logging.LogRecord) -> bool:
        for k, v in (_context.get() or {}).items():
            if not hasattr(record, k):
                setattr(record, k, v)
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "severity": record.levelname,  # not "level": that's a run's learner level
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in vars(record).items():
            if k not in _STANDARD and k != "taskName" and not k.startswith("_"):
                data[k] = v
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)


def configure(*, json_output: bool = False, level: int = logging.INFO) -> None:
    """Replace the root handlers with one stderr handler in the chosen format."""
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(ContextFilter())
    handler.setFormatter(JsonFormatter() if json_output else logging.Formatter(PLAIN_FORMAT))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # these log every request at INFO; a run makes hundreds
    for name in ("httpx", "httpx2"):  # httpx2: the Anthropic SDK's client
        logging.getLogger(name).setLevel(logging.WARNING)
