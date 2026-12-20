"""Tiny thread-safe TTL cache used for the dashboard's query layer.

Streamlit reruns every page script on each interaction; caching query results
for a few seconds keeps pages fast and avoids hammering the database.  The TTL
is configured in ``config.yaml`` / ``DASHBOARD_CACHE_TTL_SECONDS``.
"""

from __future__ import annotations

import functools
import threading
import time
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

_LOCK = threading.Lock()
_STORE: dict[str, tuple[float, Any]] = {}
_DEFAULT_TTL: float = 10.0


def configure(ttl_seconds: float) -> None:
    """Set the default TTL used by :func:`cached` (seconds, >= 0)."""
    global _DEFAULT_TTL
    _DEFAULT_TTL = max(0.0, float(ttl_seconds))


def clear() -> None:
    """Drop every cached entry (used by the manual refresh button)."""
    with _LOCK:
        _STORE.clear()


def stats() -> dict[str, int]:
    with _LOCK:
        return {"entries": len(_STORE)}


def cached(ttl: float | None = None, namespace: str = "") -> Callable[[F], F]:
    """Cache a function's return value for ``ttl`` seconds.

    Objects exposing a ``url`` attribute as first argument (the :class:`Database`)
    are keyed by that URL so separate databases never share entries.  Exceptions
    are never cached.
    """

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            seconds = _DEFAULT_TTL if ttl is None else float(ttl)
            if seconds <= 0:
                return fn(*args, **kwargs)
            url = getattr(args[0], "url", "") if args else ""
            key = f"{namespace or fn.__module__}.{fn.__name__}|{url}|{args[1:]!r}|{sorted(kwargs.items())!r}"
            now = time.monotonic()
            with _LOCK:
                hit = _STORE.get(key)
                if hit and hit[0] > now:
                    return _copy(hit[1])
            value = fn(*args, **kwargs)
            with _LOCK:
                # Opportunistically drop expired entries.
                if len(_STORE) > 256:
                    for stale in [k for k, (exp, _) in _STORE.items() if exp <= now]:
                        _STORE.pop(stale, None)
                _STORE[key] = (now + seconds, value)
            return _copy(value)

        return wrapper  # type: ignore[return-value]

    return decorator


def _copy(value: Any) -> Any:
    copy_method = getattr(value, "copy", None)
    if callable(copy_method) and not isinstance(value, (str, bytes)):
        try:
            return copy_method()
        except Exception:
            return value
    return value
