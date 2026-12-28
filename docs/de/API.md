# REST API

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../en/API.md) zurückliegen; maßgeblich ist die englische Fassung.

Alle Endpoints akzeptieren / liefern JSON. Verwaltungs-Endpoints erfordern ein Session-Cookie (Browser-Login) oder `Authorization: Bearer <key>`. Modellbereitstellende Endpoints erfordern ebenfalls einen API-Key, wenn `require_auth` aktiv ist (Standard): `Authorization: Bearer <key>` oder `x-api-key: <key>`, wie ihn Anthropic-Clients senden. Authentifizierungsdetails: [Authentication](CONFIGURATION.md#authentication-detail).

## Inhalt

- [Authentifizierung und Keys](#authentifizierung-und-keys) · [Instanzen](#instanzen) · [Downloads, Modelle und Presets](#downloads-modelle-und-presets) · [Modellfehler auf Inferenz-Routen](#model-errors-on-inference-routes) · [Einstellungen, System und Request-Log](#einstellungen-system-und-request-log) · [Ollama-, OpenAI- und Anthropic-Kompatibilität](#ollama--openai-compat)

## Authentifizierung und Keys

| Methode | Endpoint | Beschreibung |
|---|---|---|
| `GET` / `POST` | `/login` | Login-Seite / Authentifizierung |
| `GET` / `POST` | `/setup` | Ersteinrichtung |
| `GET` | `/logout` | Sitzung beenden |
| `GET` / `POST` | `/api/api-keys` | API-Keys auflisten / erstellen |
| `DELETE` | `/api/api-keys/<id>` | Widerrufen |

**Key-Liste** (`GET /api/api-keys`): pro Key `id`, `name`, `prefix`, `created_at` und `last_used_on`, das UTC-Datum (`YYYY-MM-DD`), an dem der Key zuletzt irgendwo akzeptiert wurde (Modell-API, Port einer Instanz, Management-API, MCP-Endpunkt der Knowledge Base), oder `null`, wenn nie. Es wird höchstens einmal pro Tag und Key gespeichert, ist also ein Tag, keine Uhrzeit. Der Key selbst und sein Hash werden nie zurückgegeben.

## Instanzen

| Methode | Endpoint | Beschreibung |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Auflisten / starten |
| `GET` / `DELETE` | `/api/instances/<id>` | Abrufen / stoppen und entfernen |
| `POST` | `/api/instances/<id>/restart` | Gestoppte/schlafende Instanz neustarten |
| `DELETE` | `/api/instances/<id>/remove` | Datensatz einer gestoppten Instanz entfernen |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Tail / SSE-Stream der Logs |
| `GET` | `/api/next-port` | Nächsten verfügbaren Port aus dem Pool abrufen |
| `POST` | `/api/preview-command` | Den äquivalenten `llama-server ...`-Befehl für einen Launch-Body rendern (genutzt vom UI-Tool „Copy llama.cpp command“; startet keine Instanz) |

**Launch-Body** (`POST /api/instances`): Die Felder des Startformulars, serialisiert als JSON. Siehe das [Launch-Settings-Referenzdokument](LAUNCH-SETTINGS.md#launch-settings-reference) für jedes Feld und seinen Standardwert; Enum-Felder (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) akzeptieren nur die dort aufgeführten Werte und fallen auf den Referenzstandard zurück. Numerische Felder, die als `null` übergeben oder weggelassen werden, nutzen den Standardwert der Referenz; unbekannte Felder werden ignoriert. Ein Start oder Neustart, der am aktuellen Zustand des Nodes scheitert (Port belegt, Modelllimit erreicht, eine Instanz pro Modell, ein Start läuft bereits), liefert `409`.

Wichtige Randfall-Besonderheiten:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp schätzt VRAM), `-2` = **all** (alle Layer erzwingen), `0` = nur CPU (kein GPU-Gerät am Container angebunden), positives N = exakt N Layer.
- `n_cpu_moe_layers`: `0` (Standard) lässt beide MoE-Flags weg. `-1` übergibt `--cpu-moe` (alle gerouteten Experten auf CPU). Positives N übergibt `--n-cpu-moe N` (Experten der ersten N Layer auf CPU). Wirkungslos bei dichten (Dense-) Modellen.
- `threads`: Wenn gesetzt, übergibt dies `--threads N` an llama-server **und** setzt das CPU-Kontingent des Containers auf N Kerne.
- `threads_batch`: null / weggelassen → das Flag wird nicht übergeben und llama-server fällt auf `--threads` zurück.
- `flash_attn`: Veraltete `true` / `false`-Werte aus Konfigurationen vor der Tri-State-Einführung werden beim Lesen normalisiert (`true` → `"on"`, `false` → `"off"`), sodass keine Speichermigration erforderlich ist.
- `cache_type_v` quantisierte Werte erfordern `flash_attn: "on"` – `"auto"` ist keine Garantie; llama-server verweigert andernfalls den Start.
- `spec_draft_model` ist erforderlich, wenn `spec_enabled: true` und `spec_type` nicht `"draft-mtp"` ist – ein Request ohne dieses Feld wird mit 400 abgewiesen.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / weggelassen lässt das Flag weg. `0` ist ein gültiger Wert ungleich null und wird durchgereicht.

## Downloads, Modelle und Presets

| Methode | Endpoint | Beschreibung |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Auflisten / starten |
| `GET` / `DELETE` | `/api/downloads/<id>` | Abrufen / abbrechen |
| `DELETE` | `/api/downloads/<id>/remove` | Abgeschlossenen/fehlgeschlagenen Eintrag entfernen |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Tail / SSE-Stream |
| `GET` | `/api/models` | Gefundene Modelle (enthält `repo_id`, falls bekannt; archivierte Modelle sind als `archived` mit `restore_path` markiert) |
| `POST` | `/api/models/delete` | Von Festplatte löschen (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Layer-Anzahl aus GGUF-Metadaten lesen |
| `GET` | `/api/disk-space` | Freier/belegter Speicherplatz auf dem Modell-Volume |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Preset abrufen / speichern / löschen (`GET /api/presets` listet alle auf) |
| `GET` | `/api/engines` | Inferenz-Engines dieses Nodes: Verfügbarkeit (mit Begründung), Fähigkeiten, Startfelder, Strata-Modellkatalog, die empfohlenen Modelle von whisper.cpp (jeweils mit ihrem Download-Stand auf diesem Node) und seine Sprachen |
| `GET` | `/api/archive` | Archivstatus (`enabled`, `available`, `reason`, `free_bytes`) und Verschiebe-Jobs |
| `POST` | `/api/archive` | Modell archivieren: `{"path": "/models/..."}` (verschiebt den gesamten Ordner). 409 bei Nutzung |
| `POST` | `/api/archive/restore` | Archiviertes Modell wiederherstellen: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Eingereihten/laufenden Move-Job abbrechen (Quelle bleibt erhalten) oder abgeschlossenen entfernen |
| `POST` | `/api/engines/strata/download` | Shards eines Strata-Modells vorab herunterladen (`{"model": "strata/qwen-IQ2_XS"}`, optional `hf_token_id` / `speed_limit_mbps`) |
| `POST` | `/api/engines/whisper/download` | Eines der empfohlenen whisper.cpp-Modelle herunterladen (`{"model": "ggml-base.bin"}`, optional `hf_token_id` / `speed_limit_mbps`). 409, wenn es schon heruntergeladen ist oder einen unfertigen Download hat |

Download-Body: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. Ein leerer `filename` zieht das gesamte Repository.

Instanzen und Presets akzeptieren ein optionales `engine` (`llamacpp` als Standard oder `strata`; abgeleitet aus einem `/strata/...`-Modellpfad) sowie für Strata zusätzlich `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (leer = auto oder die Schicht, bei der jede weitere GPU beginnt, z. B. `18` oder `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (ganze Sekunden; leer = Stratas Standard, `0` = aus), `strata_conv_cache_mib` (MB; leer = Stratas Wahl, `0` = aus), `strata_conv_cache_slots` (`1`-`64`; leer = Stratas Standard, 4) und `strata_route_tail_skip` (`0` = aus, Standard, oder `1`-`9`; nicht für Qwen3.6-35B-A3B und Inkling-2-Mini). Qwen3.6-35B-A3B akzeptiert außerdem `strata_parallel` (`1` bis `8`, Standard `1`) und Inkling-2-Mini von `1` bis `64`; jede andere Strata-Familie lehnt es über `1` ab. Ein Launch aus einer `.strata`-Datei von Inkling-2-Mini nimmt standardmäßig `strata`, und `llamacpp` wird dafür abgelehnt. Qwen4-35B-A3B nimmt `strata_kv` (`int8`/`q4_0`/`k8v4`, Standard `int8`), `strata_mtp` (`auto`/`on`/`off`, Standard `auto`) und `strata_loop` (`off`/`on`, Standard `off`); ein Launch aus seiner `.strata`-Datei nimmt ebenfalls standardmäßig `strata`. Sein `thinking_override` nimmt `off`/`low`/`high`/`xhigh`; ein älteres `strata_effort` wird als dieses gelesen. Ling-3.2-Air nimmt `strata_thinking` (`off`/`on`, Standard `off`), `strata_mtp` (`auto`/`on`/`off`, Standard `auto`) und `strata_tier` (`auto`/`A`/`B`/`C`, Standard `auto`). Jedes davon nimmt außerdem `""`, den Standard: kein Flag, das Setup des Images wählt (die genannten Standards sind die des Images). Strata-Modellpfade sind virtuell: `/strata/<family>-<SIZE>`, z. B. `PUT /api/presets/strata/qwen-IQ2_XS`. Siehe [Strata](STRATA.md).

Die Engine `whisper` (whisper.cpp) akzeptiert `whisper_cpu_only` (`true`/`false`), `whisper_threads` (eine ganze Zahl; `0`, der Standard, ist die Hälfte der Kerne des Nodes) und `whisper_language` (`auto`, der Standard, oder ein Sprachcode, den whisper.cpp kennt, etwa `en`). Sie braucht kein `ctx_size`, und `max_concurrent` ist immer `1`. Eine whisper.cpp-Modelldatei (`ggml-*.bin`) läuft standardmäßig auf `whisper`, und die anderen Engines lehnen sie ab. Siehe [Sprache zu Text](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Modellfehler auf Inferenz-Routen

Wenn ein Modell nicht bedient werden kann, geben die Ollama-Routen `{"error": "<message>"}` zurück und die OpenAI-Routen `{"error": {"message": "<message>", "code": "<code>"}}`. Die Anthropic-Routen geben `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}` zurück; der Typ folgt dem Status: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) und `timeout_error` (504).

| Status | Code | Bedeutung |
|---|---|---|
| `429` | `group_full` | Andere Nodes hosten die Gruppe und die Warteschlange mindestens eines Peers ist voll. Ein erneuter Versuch kann funktionieren. |
| `503` | `group_unavailable` | Andere Nodes hosten die Gruppe, aber keiner kann die Anfrage annehmen. Die Meldung benennt jeden Node und den Grund. |
| `503` | `group_stopped` | Jedes Mitglied der Gruppe auf diesem Node ist gestoppt |
| `503` | `model_stopping` | Das Mitglied wird heruntergefahren |
| `503` | `wake_failed` | Das Aufwecken des Modells ist fehlgeschlagen |
| `503` | `wake_timeout` | Das Modell wurde nicht rechtzeitig healthy |
| `503` | `model_limit` | **Max models loaded at once** (Settings → Node & limits) ist erreicht und nichts kann verdrängt werden |

Ein Modell, das schlicht unbekannt ist, gibt `model '<name>' not found` zurück (als `500` auf Ollama-Routen, `503` auf OpenAI-Routen und `404` (`not_found_error`) auf Anthropic-Routen, ohne Code). Eine weitergeleitete Anfrage, die auf einem Peer in ein Timeout läuft, gibt `504` zurück. Ein Modell, das gestartet wurde oder bereits geladen wurde, aber nie bereit wird, gibt `500` ohne Code zurück, und die Anfrage versucht kein anderes Mitglied. Wenn das Modell selbst eine Anfrage ablehnt, etwa weil der Prompt länger als sein Kontext ist, gibt jede Route den Status und die Meldung des Modells weiter.

## Einstellungen, System und Request-Log

| Methode | Endpoint | Beschreibung |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Globale Einstellungen abrufen / speichern. Node-spezifische Schlüssel umfassen `eager_wake_enabled` und `eager_wake_polls`; siehe [Aufwecken unter Last](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | CPU-Auslastung, Kernanzahl, RAM-Auslastung |
| `GET` | `/api/gpu-info` | VRAM und Auslastung pro GPU (nativ; Fallback auf Container-Exec). Eine GPU, die nicht in **GPUs instances may use** steht, hat `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` – stets erreichbar, keine Authentifizierung erforderlich |
| `GET` | `/api/request-log/conversations` | Kürzliche Konversationen mit aggregierten Metadaten (`limit`-Query, Standard: 100, Max: 500) |
| `GET` | `/api/request-log/conversations/<id>` | Alle aufgezeichneten Turns einer Konversation, älteste zuerst |
| `GET` | `/api/request-log/stats` | Aggregierte Metriken (Token, durchschn./Peak-Token/s, TTFT, Latenz, Fehler, Stream-Anzahl). Optional `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Ollama-, OpenAI- und Anthropic-Kompatibilität

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate starten automatisch).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat startet automatisch). In einem Cluster wird `/v1/embeddings` wie die anderen Inferenz-Routen über die Nodes geroutet.
Anthropic: `/v1/messages` (startet automatisch) und `/v1/messages/count_tokens`, nach `model` geroutet wie die OpenAI-Routen, auch im Cluster. Der Key kann in `x-api-key` kommen. Sampling-Overrides setzen nur `temperature`, `top_p` und `top_k`; Thinking und Token-Limits gelten wie auf dem Instanz-Port. Anthropic-Clients folgen dem Eviction-Umschalter der OpenAI-API.
`/v1/models` enthält die Felder von OpenAI und die von Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), sodass beide SDKs dieselbe Liste lesen. `/v1/models/<id>` liefert ein Modell.
Rerank: `/v1/rerank` (auch `/rerank`, `/v1/reranking`), per `model` geroutet wie `/v1/embeddings` und automatisch gestartet. Die Instanz muss llama-server mit `--reranking` ausführen (z. B. Extra Args `--reranking`); sonst kommt der eigene 501-Fehler von llama-server zurück.
Entscheidungsmodelle: `/v1/systemone` (startet automatisch) – siehe [Entscheidungsmodelle](MODELS.md#decision-models).
Sprache zu Text: `/v1/audio/transcriptions` und `/v1/audio/translations` (`multipart/form-data`, starten automatisch), nach `model` geroutet wie die anderen Routen, auch im Cluster. `/v1/models` listet Sprachmodelle; die Ollama-API lässt sie weg. Ein Modell der falschen Art für die Route liefert `422`, ein Upload über dem Limit `413`. Siehe [Sprache zu Text](WHISPER.md#api).
Knowledge Base: `/api/kb/*` (nur Administratoren) und der MCP-Endpoint `/mcp/knowledge` – siehe [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Node-zu-Node-Endpoints im Cluster nutzen `X-Cluster-Secret` – siehe [Clustering](CLUSTERING.md).
