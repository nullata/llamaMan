# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The day each API key was last used (#211).

Keys are checked on every request, so a use is noted here in memory and the
stored date (storage `touch_api_key`) is written only when today's isn't
stored yet: at most once a day per key from this process. A failed write never
fails the request; the key's next use tries again.
"""

import logging
import threading
from datetime import datetime, timezone

logger = logging.getLogger("llamaman")

_lock = threading.Lock()
_written: dict[str, str] = {}   # key id -> the day this process last stored


def today() -> str:
    """Today's UTC date, YYYY-MM-DD."""
    return datetime.now(timezone.utc).date().isoformat()


def record_use(storage, key_id: str | None) -> None:
    """Note that `key_id` was used today, writing it through `storage` if
    today's date isn't stored yet."""
    if not key_id:
        return
    day = today()
    with _lock:
        if _written.get(key_id) == day:
            return
    try:
        storage.touch_api_key(key_id, day)
    except Exception as e:
        logger.debug("api key %s: last-used date not stored: %s", key_id, e)
        return
    with _lock:
        _written[key_id] = day
