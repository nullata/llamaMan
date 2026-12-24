# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""API keys remember the day they were last used (#211).

Storage keeps a `last_used_on` date (YYYY-MM-DD, UTC) per key, `None` until
the key is first used. Touching a key only moves the date forward, so nodes
sharing one database keep the newest, and saving a key never moves it back.
MariaDB gets the column from migration 005; the JSON file just gains the field.
"""

import os
import tempfile
import unittest
from unittest.mock import Mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from sqlalchemy import create_engine, text
from sqlalchemy.orm import scoped_session, sessionmaker
from sqlalchemy.pool import StaticPool

from core import migrations
from storage.json_backend import JsonBackend
from storage.mariadb_backend import ApiKeyRow, MariaDBBackend

KEY = {"id": "k1", "name": "laptop", "key_hash": "h" * 64, "prefix": "llm-abcd",
       "created_at": "2026-12-01T10:00:00Z"}


def _sqlite_mariadb(create_tables=True):
    """MariaDBBackend's real SQL against an in-memory SQLite database."""
    b = MariaDBBackend.__new__(MariaDBBackend)
    b._engine = create_engine("sqlite://", poolclass=StaticPool,
                              connect_args={"check_same_thread": False})
    if create_tables:       # only api_keys: other tables use MariaDB-only types
        ApiKeyRow.__table__.create(b._engine)
    b._session_factory = scoped_session(sessionmaker(bind=b._engine))
    return b


class _Contract:
    """What every backend does with last_used_on."""

    def setUp(self):
        self.b = self.backend()
        self.b.save_api_key(dict(KEY))

    def last_used(self, key_id="k1"):
        return {k["id"]: k.get("last_used_on") for k in self.b.get_api_keys()}[key_id]

    def test_last_used_starts_empty(self):
        self.assertIsNone(self.last_used())

    def test_touch_sets_last_used(self):
        self.b.touch_api_key("k1", "2026-12-24")
        self.assertEqual(self.last_used(), "2026-12-24")

    def test_touch_never_moves_it_back(self):
        self.b.touch_api_key("k1", "2026-12-24")
        self.b.touch_api_key("k1", "2026-12-20")
        self.assertEqual(self.last_used(), "2026-12-24")

    def test_saving_a_key_keeps_last_used(self):
        self.b.touch_api_key("k1", "2026-12-24")
        self.b.save_api_key({**KEY, "name": "renamed"})
        self.assertEqual(self.last_used(), "2026-12-24")
        self.assertEqual(self.b.get_api_keys()[0]["name"], "renamed")

    def test_saving_a_newer_date_moves_it_forward_but_never_back(self):
        # The mirror is refreshed by saving the database's rows, dates included.
        self.b.touch_api_key("k1", "2026-12-20")
        self.b.save_api_key({**KEY, "last_used_on": "2026-12-24"})
        self.assertEqual(self.last_used(), "2026-12-24")
        self.b.save_api_key({**KEY, "last_used_on": "2026-12-10"})
        self.assertEqual(self.last_used(), "2026-12-24")

    def test_touching_an_unknown_key_does_nothing(self):
        self.b.touch_api_key("nope", "2026-12-24")
        self.assertIsNone(self.last_used())
        self.assertEqual([k["id"] for k in self.b.get_api_keys()], ["k1"])


class JsonBackendLastUsed(_Contract, unittest.TestCase):

    def backend(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = tmp.name
        return JsonBackend(os.path.join(d, "state.json"), os.path.join(d, "presets.json"),
                           os.path.join(d, "users.json"), os.path.join(d, "settings.json"),
                           api_keys_file=os.path.join(d, "api_keys.json"))


class MariaDBBackendLastUsed(_Contract, unittest.TestCase):

    def backend(self):
        return _sqlite_mariadb()


class Migration005(unittest.TestCase):

    def test_migration_adds_last_used_on(self):
        b = _sqlite_mariadb(create_tables=False)
        with b._engine.begin() as c:      # api_keys as it was before #211
            c.execute(text("CREATE TABLE api_keys (id VARCHAR(32) PRIMARY KEY, name VARCHAR(255), "
                           "key_hash VARCHAR(64) NOT NULL, prefix VARCHAR(16), created_at DATETIME)"))
            c.execute(text("INSERT INTO api_keys (id, name, key_hash) VALUES ('k1', 'old', 'h')"))

        def column_type(table, column):   # INFORMATION_SCHEMA, the SQLite way
            with b._engine.connect() as c:
                rows = c.execute(text(f"PRAGMA table_info({table})")).fetchall()
            return next((r[2].lower() for r in rows if r[1] == column), None)
        b._column_type = column_type

        b.apply_migration_005_api_key_last_used()
        self.assertEqual(column_type("api_keys", "last_used_on"), "date")
        b.apply_migration_005_api_key_last_used()      # runs again harmlessly
        b.touch_api_key("k1", "2026-12-24")
        self.assertEqual(b.get_api_keys()[0]["last_used_on"], "2026-12-24")

    def test_it_runs_as_migration_5(self):
        self.assertEqual(migrations.CURRENT_SCHEMA_VERSION, 5)
        storage = Mock()
        migrations.MIGRATIONS[5](storage)
        storage.apply_migration_005_api_key_last_used.assert_called_once_with()

    def test_the_json_backend_needs_nothing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = tmp.name
        b = JsonBackend(os.path.join(d, "s.json"), os.path.join(d, "p.json"),
                        os.path.join(d, "u.json"), os.path.join(d, "set.json"))
        self.assertIsNone(b.apply_migration_005_api_key_last_used())



class ApiList(unittest.TestCase):
    """GET /api/api-keys shows the date, and still never the hash."""

    def setUp(self):
        from flask import Flask
        from unittest.mock import patch
        import api.api_keys as api_keys
        self.keys = [{**KEY, "last_used_on": "2026-12-24"},
                     {**KEY, "id": "k2", "name": "unused", "last_used_on": None}]
        p = patch.object(api_keys, "get_storage", lambda: Mock(get_api_keys=lambda: self.keys))
        p.start()
        self.addCleanup(p.stop)
        app = Flask(__name__)
        app.secret_key = "test"
        app.register_blueprint(api_keys.bp)
        self.client = app.test_client()
        with self.client.session_transaction() as s:
            s["user"] = "admin"

    def listed(self):
        return {k["id"]: k for k in self.client.get("/api/api-keys").get_json()}

    def test_list_includes_last_used_on(self):
        self.assertEqual(self.listed()["k1"]["last_used_on"], "2026-12-24")
        self.assertNotIn("key_hash", self.listed()["k1"])

    def test_a_never_used_key_is_null(self):
        self.assertIn("last_used_on", self.listed()["k2"])
        self.assertIsNone(self.listed()["k2"]["last_used_on"])



class Docs(unittest.TestCase):
    """Every language's API.md describes the field under the key list."""

    LANGS = ("en", "bg", "de", "es", "fr", "ja", "pt-BR", "ru", "zh-CN")

    def test_api_docs_describe_last_used_on(self):
        for lang in self.LANGS:
            with open(os.path.join(REPO_ROOT, "docs", lang, "API.md"), encoding="utf-8") as f:
                text = f.read()
            keys = text[text.find("`/api/api-keys`"):text.find("\n## ", text.find("`/api/api-keys`"))]
            for needle in ("`GET /api/api-keys`", "`last_used_on`", "`YYYY-MM-DD`", "`null`"):
                self.assertTrue(needle in keys, f"{lang}/API.md: no {needle} under Auth & keys")


if __name__ == "__main__":
    unittest.main()
