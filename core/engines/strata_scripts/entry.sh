set -eu
T=/opt/strata/terminal
if [ ! -x "$T/python/bin/python3" ]; then
  echo "llamaman: 0.1.x image, starting its own entrypoint"
  cd /opt/strata && exec ./docker-entrypoint.sh
fi
PY="$T/python/bin/python3"
INSTALL=/data/install
mkdir -p "$INSTALL" /data/Strata-data /data/home /data/state
# llama.cpp at setup.py's pinned commit ships in the image (as docker/entrypoint.sh links it)
if [ -d /opt/strata/seed/third_party/llama.cpp ] && [ ! -e "$INSTALL/third_party/llama.cpp" ]; then
  mkdir -p "$INSTALL/third_party" && ln -s /opt/strata/seed/third_party/llama.cpp "$INSTALL/third_party/llama.cpp"
fi
# TAG: a family whose setup names its run config otherwise (DeepSeek-V4.1-Flash)
case "$FAMILY" in qwen) prefix="" ;; *) prefix="${TAG:-$FAMILY-}" ;; esac
tag=$(printf '%s%s' "$prefix" "$MODEL" | tr 'A-Z' 'a-z')
cfg="$INSTALL/strata-$tag.json"
export STRATA_CONTROL_INSTALL=1 STRATA_INSTALL_DIR="$INSTALL" PYTHONNOUSERSITE=1 PYTHONPATH="$T"
cd "$T"
# 0.2.17 moves the RAM budget setup wrote under the 0.2.16 rule (RAM less 24 GB)
# to its new one (RAM less 17 GB) once per folder, from Control's first command
# (strata_cli/ram_budget_move.py), which this entrypoint never runs. Same call
# here; it leaves a mark so it looks only once, and older images lack the module.
"$PY" -c 'import sys; from strata_cli import ram_budget_move; ram_budget_move.run([sys.argv[1]])' "$INSTALL" 2>&1 || true
if [ "${REINSTALL:-0}" = "1" ] || [ ! -f "$cfg" ]; then
  # An own-path family's pack is only the tokenizer read from its GGUF, and setup
  # keeps one that exists: without this a different fine-tune of that size would
  # be served with the last one's.
  if [ -n "${PARALLEL:-}" ]; then rm -rf "/data/Strata-data/packs/$tag"; fi
  set -- --setup --yes --no-start --family "$FAMILY" --model "$MODEL" --context "$CONTEXT" \
    --vision "$VISION" --data-dir /data/Strata-data --host 127.0.0.1 --port "$SERVE_PORT" --low-ram "${LOW_RAM:-auto}"
  if [ -n "${KV:-}" ]; then set -- "$@" --kv "$KV"; fi
  if [ -n "${GPUS:-}" ]; then set -- "$@" --gpus "$GPUS"; fi
  if [ -n "${GPU:-}" ]; then set -- "$@" --gpu "$GPU"; fi
  # Inkling-2-Mini plans its memory for this many slots (setup.py --parallel)
  if [ -n "${PARALLEL:-}" ] && [ "$FAMILY" = "inkling-2-mini" ]; then set -- "$@" --parallel "$PARALLEL"; fi
  # ...and so does Muse-Glimmer (PARALLEL_SETUP: its setup plans the memory for them)
  if [ -n "${PARALLEL:-}" ] && [ -n "${PARALLEL_SETUP:-}" ]; then set -- "$@" --parallel "$PARALLEL"; fi
  # Each family choice is passed only when one is picked (unset: the image's default).
  # Qwen4-35B-A3B: Loop, the PLE table a .strata build reads, and the effort of an
  # instance from before it became llamaMan's Thinking override (_option_env)
  if [ -n "${EFFORT:-}" ]; then set -- "$@" --effort "$EFFORT"; fi
  if [ -n "${LOOP:-}" ]; then set -- "$@" --loop "$LOOP"; fi
  if [ -n "${PLE:-}" ]; then set -- "$@" --ple "$PLE"; fi
  # Qwen4-35B-A3B and Ling-3.2-Air: MTP; Ling-3.2-Air: thinking, memory tier
  if [ -n "${MTP:-}" ]; then set -- "$@" --mtp "$MTP"; fi
  if [ -n "${THINKING:-}" ]; then set -- "$@" --thinking "$THINKING"; fi
  if [ -n "${TIER:-}" ]; then set -- "$@" --tier "$TIER"; fi
  if [ -n "${GGUF_DIR:-}" ]; then
    set -- "$@" --gguf-dir "$GGUF_DIR"
    echo "Setting up $tag from the GGUF files in $GGUF_DIR"
  else
    echo "Setting up $tag: no GGUF files mounted, setup downloads the model"
  fi
  "$PY" setup.py "$@"
fi
[ -f "$cfg" ] || { echo "[X] setup wrote no run config at $cfg" >&2; exit 1; }
# Where each later card's layers start: read by the server from the config at
# every start (serve/server.py layer_split_value), so not part of the setup;
# with several cards and none given, back to the engine's own split.
if [ -n "${GPUS:-}" ]; then
  "$PY" -c 'import json, sys; p = sys.argv[1]; c = json.load(open(p)); c["layer_split"] = sys.argv[2]; json.dump(c, open(p, "w"), indent=1)' \
    "$cfg" "${LAYER_SPLIT:-auto}"
fi
# Requests at once (own-path families): also read from the config at every start,
# so changing it needs no setup. 1 clears the key rather than leaving an old N.
if [ -n "${PARALLEL:-}" ]; then
  "$PY" -c 'import json, sys; p = sys.argv[1]; n = int(sys.argv[2]); c = json.load(open(p)); c.pop("parallel", None); c.update({"parallel": n} if n > 1 else {}); json.dump(c, open(p, "w"), indent=1)' \
    "$cfg" "$PARALLEL"
fi
# Skipping rarely used experts (STRATA_ROUTE_TAIL_SKIP: 0 = off, 1-9 = the rank).
# Written into the config's "env", because that wins over the container's own
# environment (serve/server.py child_env) and setup writes 0 there for Unsloth's
# files. Read at every start, so changing it needs no setup.
if [ -n "${ROUTE_TAIL_SKIP:-}" ]; then
  "$PY" -c 'import json, sys; p, v = sys.argv[1], sys.argv[2]; c = json.load(open(p)); e = c.get("env") if isinstance(c.get("env"), dict) else {}
if e.get("STRATA_ROUTE_TAIL_SKIP") != v: e["STRATA_ROUTE_TAIL_SKIP"] = v; c["env"] = e; json.dump(c, open(p, "w"), indent=1)' \
    "$cfg" "$ROUTE_TAIL_SKIP"
fi
# The engine's conversation cache (CONV_CACHE_MIB / CONV_CACHE_SLOTS, see
# CONV_CACHE_SCRIPT): read at every start, so changing it needs no setup, and
# a failure here leaves the start as Strata would make it.
"$PY" -c "${CONV_CACHE_SCRIPT:-}" "$cfg" || echo "llamaman: conversation cache settings not applied" >&2
export STRATA_NO_ACQUIRE=1
"$PY" -c "$RELAY_SCRIPT" &
exec "$PY" serve/server.py --engine strata --config "$cfg" --host 127.0.0.1 --port "$SERVE_PORT"
