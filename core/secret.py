# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.
"""Flask session signing key (#183).

Previously, with no SECRET_KEY env var, the key was
sha256(/etc/machine-id) - constant inside a container image - or the
sha256 of the literal "llamaman" when the file was absent. Every stock
Docker install shared a key, so forging an admin session cookie was
possible for anyone who knew the scheme.

Now: the env var still wins; otherwise one random token is generated at
first boot and persisted in DATA_DIR/secret_key (mode 0600 on POSIX
filesystems) so sessions survive restarts. Existing sessions log out
once on upgrade - intended.
"""
import os
import secrets
import sys
import tempfile

from config import logger

SECRET_KEY_FILE = "secret_key"
_FILE_MODE = 0o600

# The example value docker-compose.yml used to ship. It is public, so it is
# no secret: it is ignored (with an error in the log) and the generated key
# is used instead. Refusing to boot would leave a stack that only uncommented
# the example crash-looping after an update.
_PLACEHOLDER = "change-me-to-something-random"


def _persist(data_dir: str, key: str) -> str:
    """Write the key atomically and create-if-absent; return the key that is
    actually on disk. Two nodes sharing one DATA_DIR (JSON-backend cluster,
    docs CLUSTERING.md) may generate at the same first boot: the hard link
    makes that a race where the first writer wins and the loser adopts the
    winner's key instead of clobbering it."""
    os.makedirs(data_dir, exist_ok=True)
    # mkstemp: O_EXCL, mode 0600, unique name - no fixed-name tmp window,
    # no symlink following, no interleaving between two writers.
    fd, tmp = tempfile.mkstemp(dir=data_dir, prefix=".secret_key.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, os.path.join(data_dir, SECRET_KEY_FILE))
            return key
        except FileExistsError:
            # Someone else won: adopt theirs if it is usable, else replace.
            existing = _read(data_dir)
            return existing if existing else _replace(tmp, data_dir, key)
        except OSError:
            # Filesystems without hard links (some FUSE/SMB mounts): fall
            # back to a plain atomic rename.
            return _replace(tmp, data_dir, key)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _replace(tmp: str, data_dir: str, key: str) -> str:
    os.chmod(tmp, _FILE_MODE)
    os.replace(tmp, os.path.join(data_dir, SECRET_KEY_FILE))
    return key


def _usable(text: str) -> str:
    return text.strip()


def _read(data_dir: str) -> str:
    """Return the stored key, or "" when absent/empty/undecodable (those
    regenerate). Unreadable files (permissions, a directory where Docker
    created a bind-mount stub) are a misconfiguration: fail loudly with the
    same exit code the LLAMAMAN_NODE_NAME banner uses, instead of silently
    rotating the key (which would hide the problem and make a shared-DATA_DIR
    node diverge) or dumping a raw traceback mid-boot."""
    path = os.path.join(data_dir, SECRET_KEY_FILE)
    try:
        with open(path, "r") as f:
            return _usable(f.read())
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError:
        logger.warning("%s is not readable text - generating a new session key", path)
        return ""
    except OSError as e:
        logger.error(
            "Cannot read the session key at %s: %s\n"
            "Fix the file's ownership/permissions, or set SECRET_KEY in the "
            "environment.", path, e)
        sys.exit(78)  # EX_CONFIG, like the config.py startup banner


def get_secret_key(data_dir: str) -> str:
    """Return the session signing key: SECRET_KEY env var wins; otherwise a
    random token is generated once and persisted under data_dir."""
    env = os.environ.get("SECRET_KEY", "").strip()
    if env == _PLACEHOLDER:
        logger.error(
            "SECRET_KEY is set to the docker-compose example value, which is "
            "public - ignoring it and using the generated key in %s instead. "
            "Set a random value (e.g. the output of "
            "\"python3 -c 'import secrets; print(secrets.token_hex(32))'\") "
            "or remove the line.", os.path.join(data_dir, SECRET_KEY_FILE))
        env = ""
    if env:
        if len(env) < 32:
            logger.warning("SECRET_KEY is shorter than 32 characters - "
                           "use a longer random value.")
        return env

    existing = _read(data_dir)
    if existing:
        try:
            os.chmod(os.path.join(data_dir, SECRET_KEY_FILE), _FILE_MODE)
        except OSError:
            pass  # non-POSIX mounts (drvfs/SMB) ignore modes; fine
        return existing

    key = secrets.token_hex(32)
    try:
        return _persist(data_dir, key)
    except OSError as e:
        logger.warning(
            "Could not persist the session key in %s (%s) - sessions will "
            "reset on restart. Set SECRET_KEY to fix.", data_dir, e)
    logger.warning("SECRET_KEY is not set - using a generated key at %s. "
                   "Set SECRET_KEY in the environment to control it.",
                   os.path.join(data_dir, SECRET_KEY_FILE))
    return key
