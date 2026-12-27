# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
from abc import ABC, abstractmethod
from copy import deepcopy


def request_title(request_body: str | None) -> str:
    """A logged conversation's title, from its first request: the first user
    message, else the prompt, else the uploaded file's name (audio)."""
    try:
        req = json.loads(request_body or "{}")
    except (json.JSONDecodeError, ValueError, TypeError):
        return ""
    if not isinstance(req, dict):
        return ""
    msgs = req.get("messages") or []
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, str) and c:
                    return c[:120]
    prompt = req.get("prompt")
    if isinstance(prompt, str) and prompt:
        return prompt[:120]
    upload = req.get("file")
    if isinstance(upload, dict) and isinstance(upload.get("name"), str):
        return upload["name"][:120]
    return ""


class KBNotSupportedError(RuntimeError):
    """The active backend cannot host the knowledge base (JSON backend, or a
    MariaDB older than the VECTOR-capable minimum). Raised by the StorageBackend
    kb_* defaults; core/kb.py re-exports it as its own signal."""


class KBUnavailableError(RuntimeError):
    """KB is supported but cannot serve right now (database offline/degraded,
    no embedding model locked yet). Defined here so storage and core share one
    exception type without a storage->core import."""


class StorageBackend(ABC):
    """Abstract interface for persistent storage.

    Two implementations exist:
      - JsonBackend (default): stores data in JSON files, zero dependencies
      - MariaDBBackend (optional): stores data in MariaDB, enabled via DATABASE_URL
    """

    def is_degraded(self) -> bool:
        """True when the backend is serving from a local fallback because its
        real store is unreachable. Only ResilientBackend ever returns True; the
        default lets any caller ask any backend without a type check."""
        return False

    # -- Instances & Downloads (state) --

    @abstractmethod
    def save_state(self, instances: list[dict], downloads: list[dict],
                   node_id: str | None = None) -> None:
        """Atomically persist both instances and downloads.

        When `node_id` is given, only that node's rows are replaced; rows owned
        by other cluster nodes are left untouched. This keeps a shared database
        (or shared state file) safe for multi-node use - each node manages only
        its own instances/downloads. `node_id=None` replaces everything (legacy
        single-writer behavior).
        """
        ...

    @abstractmethod
    def load_instances(self, node_id: str | None = None) -> list[dict]:
        """Return persisted instances. Scoped to `node_id` when given; legacy
        rows that predate node scoping (no node_id) are treated as belonging to
        the caller so existing single-node installs upgrade seamlessly."""
        ...

    @abstractmethod
    def load_downloads(self, node_id: str | None = None) -> list[dict]:
        ...

    # -- Presets --

    @abstractmethod
    def get_all_presets(self) -> dict[str, dict]:
        ...

    @abstractmethod
    def get_preset(self, model_path: str) -> dict | None:
        ...

    @abstractmethod
    def save_preset(self, model_path: str, data: dict) -> None:
        ...

    @abstractmethod
    def delete_preset(self, model_path: str) -> None:
        ...

    # -- Auth --

    @abstractmethod
    def get_user(self, username: str) -> dict | None:
        """Return user dict with keys: username, password_hash. None if not found."""
        ...

    @abstractmethod
    def save_user(self, username: str, password_hash: str) -> None:
        ...

    @abstractmethod
    def user_count(self) -> int:
        """Return total number of users. Used to detect first-run."""
        ...

    # -- Settings --

    @abstractmethod
    def get_settings(self) -> dict:
        """Return the global settings dict. Returns {} if not set."""
        ...

    @abstractmethod
    def save_settings(self, settings: dict) -> None:
        """Persist the global settings dict."""
        ...

    @abstractmethod
    def merge_settings(self, patch: dict) -> dict:
        """Recursively merge a partial settings patch and return the updated settings."""
        ...

    @abstractmethod
    def edit_settings_list(self, key: str, *, add: list[dict] | None = None,
                           remove_ids: list[str] | None = None) -> list[dict]:
        """Add and/or remove entries of a list-valued settings key, atomically.

        Entries are dicts carrying a unique "id"; an addition replaces any
        existing entry with the same id. Removals happen before additions.
        Returns the resulting list.

        Exists for the same reason as upsert_model_file: settings are ONE shared
        row updated by read-modify-write, so doing the read, the edit and the
        write in the caller loses concurrent changes - both from other threads
        and, on a shared database, from other nodes. Here the whole cycle runs
        under the backend's own lock.

        Expressing the *edit* rather than the resulting list also matters when a
        node is running offline against a local mirror: replaying "add this
        entry" merges with whatever peers did during the outage, where replaying
        a whole list would silently drop their additions.
        """
        ...

    @abstractmethod
    def replace_settings_key(self, key: str, value) -> None:
        """Atomically set ONE settings key, leaving every other key untouched.

        merge_settings cannot express this for dict-valued keys: it deep-merges,
        so keys the caller intends to REMOVE survive. The alternative callers
        used to reach for - get_settings(), mutate, save_settings() - rewrites
        the whole blob and drops anything another writer changed in between,
        which on a shared database means any other node's settings edit.
        """
        ...

    @staticmethod
    def _apply_list_edit(current, add=None, remove_ids=None) -> list[dict]:
        """Shared semantics for edit_settings_list. Both backends use this so
        the two implementations cannot drift."""
        entries = [e for e in (current or []) if isinstance(e, dict) and e.get("id")]
        if remove_ids:
            drop = set(remove_ids)
            entries = [e for e in entries if e.get("id") not in drop]
        for entry in (add or []):
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            entries = [e for e in entries if e.get("id") != entry["id"]]
            entries.append(deepcopy(entry))
        return entries

    # -- API Keys --

    @abstractmethod
    def get_api_keys(self) -> list[dict]:
        """Return all API keys. Each dict has: id, name, key_hash, created_at,
        and last_used_on (YYYY-MM-DD, None until the key is first used)."""
        ...

    @abstractmethod
    def save_api_key(self, key_entry: dict) -> None:
        """Add or update an API key entry. Never moves last_used_on back: an
        entry without it keeps the stored date, and an older one is ignored."""
        ...

    @abstractmethod
    def delete_api_key(self, key_id: str) -> None:
        """Delete an API key by id."""
        ...

    @abstractmethod
    def verify_api_key(self, raw_key: str) -> bool:
        """Check if a raw bearer token matches any stored key hash."""
        ...

    def touch_api_key(self, key_id: str, day: str) -> None:
        """Record that a key was used on `day` (YYYY-MM-DD, UTC). Only moves
        last_used_on forward, so nodes sharing a database keep the newest; an
        unknown key is ignored."""
        return None

    def get_api_key_id(self, raw_key: str) -> str | None:
        """id of the stored key matching a raw bearer token, or None. Used
        where the caller's identity matters (per-key KB ownership). The
        default can't identify anyone, which callers treat as a denial."""
        return None

    # -- Per-node model file metadata --
    #
    # Facts about the bytes of a model file on ONE node's disk: which repo it
    # came from and the content hash it was last known to have. Node-scoped
    # because two nodes can hold different files at the same path, and a hash
    # describes a physical file, not a logical model. (The logical, cluster-wide
    # metadata - presets, display names - stays in the shared presets table.)
    #
    # Deliberately a table rather than a key in the settings blob: settings are
    # one shared row updated by read-modify-write, so concurrent stamps from
    # several nodes can lose writes. These are per-row upserts.

    @abstractmethod
    def get_model_files(self, node_id: str) -> dict[str, dict]:
        """model_path -> {"repo_id", "sha256"} for one node. Empty if none."""
        ...

    @abstractmethod
    def upsert_model_file(self, node_id: str, model_path: str,
                          repo_id: str = "", sha256: str = "") -> None:
        """Insert or update one node's record for a model file.

        Only non-empty fields are written, so stamping a hash never clears a
        previously recorded repo_id and vice versa.
        """
        ...

    @abstractmethod
    def delete_model_files(self, node_id: str, path_prefix: str) -> None:
        """Drop a node's records for `path_prefix` and anything beneath it,
        mirroring how deleting a model removes a directory and its contents."""
        ...

    # -- Cluster registry --

    @abstractmethod
    def register_node(self, node: dict, snapshot: dict | None = None) -> None:
        """Insert or update a node in the shared cluster registry and stamp a
        fresh heartbeat.

        `node` carries: node_id, node_name, advertise_url, vendor, llama_image.
        `snapshot` (when given) replaces the node's published metadata blob
        (system info, gpus, instances, downloads, images). Identity-only calls
        (e.g. join) may omit it.
        """
        ...

    @abstractmethod
    def list_nodes(self) -> list[dict]:
        """Return all registered nodes. Each dict has the identity fields plus
        `last_heartbeat_at` (ISO string or None) and `snapshot` (dict)."""
        ...

    @abstractmethod
    def get_node(self, node_id: str) -> dict | None:
        """Return one node dict (as in list_nodes) or None if not registered."""
        ...

    @abstractmethod
    def remove_node(self, node_id: str) -> None:
        """Remove a node from the registry (used on graceful leave)."""
        ...

    # -- Request Log --

    @abstractmethod
    def append_request_log(self, record: dict, mode: str) -> None:
        """Persist one inference turn.

        `record` must contain at minimum `conversation_id` (32-char hex) and
        `created_at` (epoch milliseconds). Other envelope fields (inst_id,
        model, endpoint, path, duration_ms, prompt_tokens, completion_tokens,
        status_code, streamed, request_body, response_body) are optional.

        `mode` is the active recording mode: 'per_request' or 'per_conversation'.
        Backends may use it to shape storage layout; callers pass the setting
        value through so backends remain the sole source of layout knowledge.
        Must never be called with mode 'off'.
        """
        ...

    @abstractmethod
    def list_conversations(self, limit: int = 100) -> list[dict]:
        """Return the most recent conversations with rolled-up metadata.

        Each dict contains: conversation_id, model, first_seen_at (epoch ms),
        last_seen_at (epoch ms), turn_count, title (truncated first user msg).
        Ordered by last_seen_at descending.
        """
        ...

    @abstractmethod
    def get_conversation_turns(self, conversation_id: str) -> list[dict]:
        """Return all recorded turns for a conversation, ordered by created_at.
        Each dict is the full envelope + bodies. Empty list if not found."""
        ...

    @abstractmethod
    def prune_request_log(self, older_than) -> int:
        """Delete records with created_at < older_than (a datetime or ISO string).
        Returns count pruned."""
        ...

    @abstractmethod
    def clear_request_log(self) -> int:
        """Delete every recorded turn. Returns count deleted."""
        ...

    @abstractmethod
    def request_log_stats(self, inst_id: str | None = None,
                          since=None) -> dict:
        """Aggregate recorded turns into rollup metrics for the stats UI.

        Optionally filtered to one `inst_id` and to turns at/after `since`
        (a datetime or ISO string). Returns a dict with: turn_count,
        prompt_tokens, completion_tokens (sums), avg_tokens_per_sec,
        max_tokens_per_sec, avg_ttft_ms, avg_duration_ms, error_count
        (status_code >= 400), streamed_count, first_seen_at, last_seen_at
        (ISO or None). Token-rate fields are None when no turn carried them.
        """
        ...

    # -- Knowledge base (MCP feature) --
    #
    # Cluster-wide, NOT node-scoped: the KB is deliberately shared knowledge,
    # like the cluster registry (both documented exceptions to the node-scoping
    # convention). Requires the MariaDB backend on server >= 11.8 (VECTOR type
    # + VECTOR INDEX). The defaults here raise so the JSON backend needs no
    # kb_* code at all — it IS the "unsupported" implementation — while
    # MariaDBBackend overrides every method. kb_available() is the never-raising
    # probe; callers use it (via core/kb.py) instead of try/except.

    def kb_available(self) -> bool:
        """True when this backend can host the KB. Never raises."""
        return False

    def kb_server_version(self) -> tuple[int, int] | None:
        """(major, minor) of the backing database, or None when not applicable.
        Never raises."""
        return None

    # Ownership: topics carry owner_key_id ('' = shared pool). The read
    # methods take visible_to=<api key id> to limit results to that key's own
    # topics plus the shared pool; None means unrestricted (admin/global).

    def ensure_kb_tables(self) -> None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_create_topic(self, name: str, description: str = "",
                        owner_key_id: str = "") -> dict:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_list_topics(self, visible_to: str | None = None) -> list[dict]:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_update_topic(self, topic_id: int, name: str | None = None,
                        description: str | None = None) -> dict:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_delete_topic(self, topic_id: int) -> None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_upsert_document(self, topic_id: int, title: str, content: str,
                           source: str = "") -> dict:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_get_document(self, document_id: int) -> dict | None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_list_documents(self, topic_id: int | None = None,
                          visible_to: str | None = None) -> list[dict]:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_delete_document(self, document_id: int) -> None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_meta_get(self) -> dict:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_meta_set(self, **kv) -> None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_insert_chunks(self, document_id: int,
                         chunks: list[tuple[int, str, list[float]]]) -> int:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_search(self, query_vec: list[float], topic_id: int | None = None,
                  limit: int = 8, visible_to: str | None = None) -> list[dict]:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_clear_chunks(self) -> None:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    def kb_counts(self) -> dict:
        raise KBNotSupportedError("knowledge base requires the MariaDB backend")

    # -- Schema migrations --

    # Pre-cluster installs recorded ONE version for the whole database. On a
    # shared database that is wrong: the first node to upgrade runs the
    # migrations and bumps it, so every node upgrading afterwards sees the new
    # number and skips them. Anything a migration does per node was therefore
    # silently never done on nodes 2..N.
    SCHEMA_VERSION_KEY = "_schema_version"                  # legacy, global
    SCHEMA_VERSION_BY_NODE_KEY = "_schema_version_by_node"  # {node_id: version}

    # Migrations up to and including this one predate per-node versioning and
    # only ever did global, shared-database work, so a node joining later can
    # safely inherit the old global number for them. Everything from the next
    # version onward must be run by every node individually - which is exactly
    # why the seed is capped here rather than taking the global value as-is.
    LEGACY_GLOBAL_MAX_VERSION = 3

    def _node_key(self) -> str:
        try:
            from core.cluster import get_node_id
            return get_node_id() or "local"
        except Exception:
            return "local"

    def get_schema_version(self) -> int:
        """Applied schema version for THIS node (0 if it has never migrated)."""
        try:
            settings = self.get_settings()
        except Exception:
            return 0

        by_node = settings.get(self.SCHEMA_VERSION_BY_NODE_KEY, {})
        if isinstance(by_node, dict) and self._node_key() in by_node:
            try:
                return int(by_node[self._node_key()] or 0)
            except (TypeError, ValueError):
                return 0

        # First run under per-node versioning. Inherit the old global value so an
        # existing install doesn't replay migrations it has already applied, but
        # cap it so per-node migrations still run here.
        try:
            legacy = int(settings.get(self.SCHEMA_VERSION_KEY, 0) or 0)
        except (TypeError, ValueError):
            legacy = 0
        return min(legacy, self.LEGACY_GLOBAL_MAX_VERSION)

    def set_schema_version(self, version: int) -> None:
        version = int(version)
        patch = {self.SCHEMA_VERSION_BY_NODE_KEY: {self._node_key(): version}}
        # Keep the legacy global key moving forward too, so a node still on an
        # older build reads a sane number and doesn't replay old migrations.
        if version <= self.LEGACY_GLOBAL_MAX_VERSION:
            patch[self.SCHEMA_VERSION_KEY] = version
        self.merge_settings(patch)

    @abstractmethod
    def migration_lock(self):
        """Context manager preventing concurrent migration runs.

        MariaDB uses a server-side advisory lock so multi-worker setups
        serialize cleanly; the JSON backend uses a lockfile.
        """
        ...

    def apply_migration_001_timestamps(self) -> None:
        """Backend-specific implementation of migration 001.

        Converts legacy epoch timestamps in the request_log and api_keys
        tables (or their JSON-backend equivalents) to native datetime / ISO
        strings. Default is a no-op so backends that don't need it can omit.
        """
        return None

    def apply_migration_002_request_metrics(self) -> None:
        """Backend-specific implementation of migration 002.

        Adds the request_log tokens_per_sec / ttft_ms metric columns where the
        backend uses a fixed schema. The JSON backend stores schema-less
        records so it needs nothing; default is a no-op.
        """
        return None

    def apply_migration_005_api_key_last_used(self) -> None:
        """Backend-specific implementation of migration 005.

        Adds the api_keys.last_used_on column where the backend uses a fixed
        schema. The JSON backend's records just gain the field, so it needs
        nothing; default is a no-op.
        """
        return None

    def apply_migration_003_node_scoped_state(self) -> None:
        """Backend-specific implementation of migration 003.

        Adds a node_id column to the instances/downloads tables and backfills
        existing rows with the local node id (the only writer before clustering
        existed). The JSON backend infers ownership at the read boundary
        (missing node_id => local), so it needs nothing; default is a no-op.
        """
        return None
