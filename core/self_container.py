# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""What Docker knows about llamaMan's own container (issue #124).

Used to stop asking for things the container already tells us: the Docker
network the sibling llama-server containers must join (LLAMA_NETWORK), and
whether the instance port range is actually published. Everything here is
best effort - outside Docker, or without access to the socket, it returns
nothing and the environment values apply as before.
"""

import os
import re
import socket
import threading

from config import IN_DOCKER, logger

_lock = threading.Lock()
_cache: dict = {}
_IGNORED_NETWORKS = ("bridge", "host", "none")
_DEFAULT_NETWORK = "llamaman-net"


def own_container():
    """The docker-py Container llamaMan runs in, or None."""
    with _lock:
        if "container" in _cache:
            return _cache["container"]
        container = None
        if IN_DOCKER:
            try:
                from core.helpers import get_docker_client
                client = get_docker_client()
                for ref in _container_refs():
                    try:
                        container = client.containers.get(ref)
                        break
                    except Exception:
                        continue
            except Exception as e:
                logger.debug("own container lookup failed: %s", e)
        _cache["container"] = container
        return container


def _container_refs() -> list[str]:
    """Ways to name our own container: the hostname (Docker's default is the
    short id) and the id found in /proc/self/mountinfo."""
    refs = [socket.gethostname()]
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as f:
            m = re.search(r"/containers/([0-9a-f]{64})/", f.read())
        if m:
            refs.append(m.group(1))
    except OSError:
        pass
    return refs


def attached_networks() -> list[str]:
    c = own_container()
    if c is None:
        return []
    nets = ((c.attrs or {}).get("NetworkSettings") or {}).get("Networks") or {}
    return [n for n in nets if n not in _IGNORED_NETWORKS]


def published_ports() -> dict[int, list[int]]:
    """{container port: [host ports]} for TCP ports published by our container."""
    c = own_container()
    if c is None:
        return {}
    out = {}
    ports = ((c.attrs or {}).get("NetworkSettings") or {}).get("Ports") or {}
    for key, bindings in ports.items():
        port, _, proto = key.partition("/")
        if proto != "tcp" or not bindings:
            continue
        hosts = sorted({int(b["HostPort"]) for b in bindings if b.get("HostPort")})
        if hosts:
            out[int(port)] = hosts
    return out


def llama_network() -> str:
    """The network sibling containers join: LLAMA_NETWORK when set, else the
    network llamaMan's own container is on, else llamaman-net."""
    explicit = os.environ.get("LLAMA_NETWORK", "").strip()
    if explicit:
        return explicit
    with _lock:
        if "network" in _cache:
            return _cache["network"]
    nets = attached_networks()
    if _DEFAULT_NETWORK in nets or not nets:
        name = _DEFAULT_NETWORK
    else:
        name = sorted(nets)[0]
    with _lock:
        _cache["network"] = name
    return name


def startup_checks() -> None:
    """Log what was detected, and anything that will not work as configured."""
    if own_container() is None:
        return
    nets = attached_networks()
    explicit = os.environ.get("LLAMA_NETWORK", "").strip()
    if explicit and nets and explicit not in nets:
        logger.warning(
            "LLAMA_NETWORK=%s, but this container is on %s: instances started on %s "
            "can't be reached by llamaMan. Remove LLAMA_NETWORK to use this container's "
            "network, or attach the container to %s.", explicit, ", ".join(nets), explicit, explicit)
    elif not explicit:
        logger.info("Docker network for instances: %s (detected from this container)", llama_network())

    from config import PORT_RANGE_END, PORT_RANGE_START
    published = published_ports()
    wanted = range(PORT_RANGE_START, PORT_RANGE_END + 1)
    missing = [p for p in wanted if p not in published]
    if missing and len(missing) < len(wanted):
        logger.warning(
            "Instance ports %d-%d: %d of them aren't published by this container (%s), so "
            "instances on them that run behind llamaMan's proxy (idle timeout, max concurrent, "
            "sampling overrides) can't be reached from outside. Publish the whole range.",
            PORT_RANGE_START, PORT_RANGE_END, len(missing), _short(missing))
    elif missing:
        logger.warning(
            "Instance ports %d-%d (PORT_RANGE_START/END) aren't published by this container. "
            "Instances behind llamaMan's proxy listen inside this container on these ports, so "
            "they can't be reached from outside. Publish them, e.g. \"HOST_START-HOST_END:%d-%d\".",
            PORT_RANGE_START, PORT_RANGE_END, PORT_RANGE_START, PORT_RANGE_END)


def _short(ports: list[int]) -> str:
    return ", ".join(str(p) for p in ports[:6]) + (" ..." if len(ports) > 6 else "")
