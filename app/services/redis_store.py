import json
import os
import re
from datetime import datetime, timezone
from dotenv import load_dotenv
import redis

load_dotenv()


def _normalize_redis_url(raw_url: str) -> str:
    url = raw_url.strip().strip('"').strip("'")
    if not url:
        return ""
    # Handle accidental paste of full `redis-cli --tls -u redis://...` command
    match = re.search(r"(rediss?://\S+)", url)
    if match:
        url = match.group(1)
    # Upstash requires TLS (`rediss://`); upgrade plain `redis://` automatically
    if "upstash.io" in url and url.startswith("redis://"):
        url = "rediss://" + url[len("redis://"):]
    return url


def _sanitize_error(exc: Exception) -> str:
    return re.sub(r"://[^@]+@", "://***@", f"{type(exc).__name__}: {exc}")


REDIS_URL = _normalize_redis_url(os.getenv("REDIS_URL") or "")

_redis_client: redis.Redis | None = None
_last_redis_error: str | None = None


def _connect_redis() -> redis.Redis | None:
    global _redis_client, _last_redis_error
    if not REDIS_URL:
        _last_redis_error = "REDIS_URL is empty or missing"
        return None
    try:
        client = redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        client.ping()
        _redis_client = client
        _last_redis_error = None
        return _redis_client
    except Exception as exc:
        _last_redis_error = _sanitize_error(exc)
        print(f"Warning: Redis unavailable ({_last_redis_error}); using in-memory fallback.")
        _redis_client = None
        return None


_connect_redis()

# Fallback stores used only when REDIS_URL is unset or unreachable
_FALLBACK_PROGRESS: dict[int, dict] = {}
_FALLBACK_CHAT: dict[int, list[dict]] = {}


def redis_health_status() -> str:
    """Reports live Redis connection state (or sanitized error reason) for /health."""
    client = _redis_client or _connect_redis()
    if client is None:
        return f"fallback_memory ({_last_redis_error or 'unconfigured'})"
    try:
        client.ping()
        return "connected"
    except Exception as exc:
        return f"disconnected ({_sanitize_error(exc)})"


# ---------------------------------------------------------------------------
# 1. Computer Vision Job Progress Tracking (TTL-backed)
# ---------------------------------------------------------------------------

def set_cv_progress(analysis_id: int, percent: int, step: str, ttl_seconds: int = 3600) -> None:
    payload = {"percent": int(percent), "step": step}
    client = _redis_client or _connect_redis()
    if client is not None:
        try:
            client.setex(f"cv:progress:{analysis_id}", ttl_seconds, json.dumps(payload))
            return
        except Exception:
            pass
    _FALLBACK_PROGRESS[analysis_id] = payload


def get_cv_progress(analysis_id: int) -> dict | None:
    client = _redis_client or _connect_redis()
    if client is not None:
        try:
            raw = client.get(f"cv:progress:{analysis_id}")
            if raw:
                return json.loads(raw)
        except Exception:
            pass
    return _FALLBACK_PROGRESS.get(analysis_id)


def clear_cv_progress(analysis_id: int) -> None:
    client = _redis_client or _connect_redis()
    if client is not None:
        try:
            client.delete(f"cv:progress:{analysis_id}")
        except Exception:
            pass
    _FALLBACK_PROGRESS.pop(analysis_id, None)


# ---------------------------------------------------------------------------
# 2. Multi-Turn AI Coach Conversation Memory (Sliding Window)
# ---------------------------------------------------------------------------

def append_chat_message(
    user_id: int,
    role: str,
    content: str,
    max_messages: int = 12,
    ttl_seconds: int = 86400,
) -> None:
    """Appends a chat turn and trims history to the latest `max_messages` turns."""
    entry = {
        "role": role,
        "content": content,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    client = _redis_client or _connect_redis()
    if client is not None:
        key = f"chat:history:{user_id}"
        try:
            pipe = client.pipeline()
            pipe.rpush(key, json.dumps(entry))
            pipe.ltrim(key, -max_messages, -1)
            pipe.expire(key, ttl_seconds)
            pipe.execute()
            return
        except Exception:
            pass

    history = _FALLBACK_CHAT.setdefault(user_id, [])
    history.append(entry)
    if len(history) > max_messages:
        _FALLBACK_CHAT[user_id] = history[-max_messages:]


def get_chat_history(user_id: int, limit: int = 12) -> list[dict]:
    """Returns recent conversation turns in chronological order."""
    client = _redis_client or _connect_redis()
    if client is not None:
        key = f"chat:history:{user_id}"
        try:
            raw_items = client.lrange(key, -limit, -1)
            return [json.loads(item) for item in raw_items]
        except Exception:
            pass
    return list(_FALLBACK_CHAT.get(user_id, [])[-limit:])


def clear_chat_history(user_id: int) -> None:
    client = _redis_client or _connect_redis()
    if client is not None:
        try:
            client.delete(f"chat:history:{user_id}")
        except Exception:
            pass
    _FALLBACK_CHAT.pop(user_id, None)