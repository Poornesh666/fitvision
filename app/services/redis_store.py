import json
import os
from datetime import datetime, timezone
from dotenv import load_dotenv
import redis

load_dotenv()

REDIS_URL = (os.getenv("REDIS_URL") or "").strip()

_redis_client: redis.Redis | None = None
if REDIS_URL:
    try:
        client = redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        _redis_client = client
    except Exception as exc:
        print(f"Warning: Redis unavailable ({exc}); using in-memory fallback.")
        _redis_client = None

# Fallback stores used only when REDIS_URL is unset or unreachable
_FALLBACK_PROGRESS: dict[int, dict] = {}
_FALLBACK_CHAT: dict[int, list[dict]] = {}


def redis_health_status() -> str:
    """Reports live Redis connection state for the /health endpoint."""
    if _redis_client is None:
        return "fallback_memory"
    try:
        _redis_client.ping()
        return "connected"
    except Exception:
        return "disconnected"


# ---------------------------------------------------------------------------
# 1. Computer Vision Job Progress Tracking (TTL-backed)
# ---------------------------------------------------------------------------

def set_cv_progress(analysis_id: int, percent: int, step: str, ttl_seconds: int = 3600) -> None:
    payload = {"percent": int(percent), "step": step}
    if _redis_client is not None:
        try:
            _redis_client.setex(f"cv:progress:{analysis_id}", ttl_seconds, json.dumps(payload))
            return
        except Exception:
            pass
    _FALLBACK_PROGRESS[analysis_id] = payload


def get_cv_progress(analysis_id: int) -> dict | None:
    if _redis_client is not None:
        try:
            raw = _redis_client.get(f"cv:progress:{analysis_id}")
            if raw:
                return json.loads(raw)
        except Exception:
            pass
    return _FALLBACK_PROGRESS.get(analysis_id)


def clear_cv_progress(analysis_id: int) -> None:
    if _redis_client is not None:
        try:
            _redis_client.delete(f"cv:progress:{analysis_id}")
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
        "role": role,  # "user" or "assistant"
        "content": content,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    if _redis_client is not None:
        key = f"chat:history:{user_id}"
        try:
            pipe = _redis_client.pipeline()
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
    if _redis_client is not None:
        key = f"chat:history:{user_id}"
        try:
            raw_items = _redis_client.lrange(key, -limit, -1)
            return [json.loads(item) for item in raw_items]
        except Exception:
            pass
    return list(_FALLBACK_CHAT.get(user_id, [])[-limit:])


def clear_chat_history(user_id: int) -> None:
    if _redis_client is not None:
        try:
            _redis_client.delete(f"chat:history:{user_id}")
        except Exception:
            pass
    _FALLBACK_CHAT.pop(user_id, None)