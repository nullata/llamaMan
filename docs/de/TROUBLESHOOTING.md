# Fehlerbehebung

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../en/TROUBLESHOOTING.md) zurückliegen; maßgeblich ist die englische Fassung.

Die vollständige Tabelle „Symptom → Behebung“. Die [README](../../README.md#troubleshooting) enthält die neun häufigsten Zeilen für den Erstbetrieb; alles Weitere finden Sie hier.

| Symptom | Behebung |
|---|---|
| Instanz verbleibt auf **starting** | Logs über die Schaltfläche „Logs“ prüfen. Häufig: OOM, Tippfehler im Modellpfad, beschädigtes GGUF, Image nicht gepullt |
| **starting** mit leerem Log direkt nach dem Start | Das Docker-Image des Modells wird noch heruntergeladen; das Log füllt sich, sobald der Container startet. **Stop** bricht den Start ab |
| Embedding- oder Rerank-Anfragen bekommen 429 oder 504 | **Max Concurrent** der Instanz begrenzt sie wie Chat-Anfragen. Wert oder **Max Queue Depth** erhöhen, oder auf `0` setzen |
| _"Docker image not found"_ | Passendes Image pullen: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (oder `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ beim Start | Sicherstellen, dass `/var/run/docker.sock` gemountet ist (Standard in `docker-compose.yml`) |
| Keine GPU / CUDA-Fehler | Sicherstellen, dass das NVIDIA Container Toolkit installiert ist und `docker run --gpus all` auf dem Host funktioniert |
| Keine GPU / ROCm-Fehler | Sicherstellen, dass `/dev/kfd` und `/dev/dri` existieren und Ihr Benutzer in der Gruppe `video`/`render` ist |
| Keine GPU / Intel-Arc-Fehler | Sicherstellen, dass `/dev/dri` zugänglich ist und Ihr Benutzer in der Gruppe `video`/`render` ist |
| Vulkan-Image schlägt mit _"Unable to find group render"_ fehl | **GPU type** `vulkan` (Settings → Node & limits) setzen, damit llamaMan die Host-GIDs für render/video numerisch anhängt (namensbasiertes group_add schlägt bei Images fehl, deren /etc/group keinen `render`-Eintrag enthält) |
| GPU-Statistiken nicht verfügbar | NVIDIA: Block `deploy.resources.reservations` einkommentieren. AMD/Intel: sicherstellen, dass `/sys/class/drm:ro` gemountet ist. Intel Arc zeigt VRAM als n/a: zusätzlich `/dev/dri` als Gerät an den llamaMan-Container übergeben (`devices:`, nicht als Volume) und für Karten der A-Serie oder Kernel vor 6.18 die Capability `PERFMON` hinzufügen |
| Falscher GPU-Hersteller erkannt | **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) setzen, um die Erkennung zu überschreiben |
| Instanz verbleibt im Bare-Metal-Betrieb auf **starting** | Der Container ist healthy, aber llamaman kann ihn nicht erreichen. `LLAMAMAN_IN_DOCKER=false`/`true` explizit setzen, wenn die automatische Erkennung für Ihre Laufzeitumgebung fehlschlägt |
| Strata: _"Docker image 'strata:latest' not found"_ | Strata-Image unter Settings → Docker Images pullen oder bauen (oder `docker build -t strata .` in einem Klon des Strata-Repos ausführen). Siehe [Strata](STRATA.md) |
| Strata-Modelle werden nicht aufgeführt | **Strata engine** (Settings → Node & limits) setzen; der Node muss NVIDIA oder AMD im ROCm-Modus sein (**GPU type** `cuda` / **GPU type** `rocm`, falls die Erkennung fehlschlägt; **GPU type** `vulkan` wird abgelehnt). `GET /api/engines` zeigt die Ursache an |
| Die Engine-Option **Strata** ist ausgegraut | In der Bibliothek ist ein Modell ausgewählt, das Strata nicht ausführen kann. Strata führt nur seine eigenen Modelldateien (einschließlich der `.strata`- und GGUF-Dateien von Inkling-2-Mini), umbenannte Kopien davon und Qwen3.6-35B-A3B-Fine-Tunes aus (siehe [Strata](STRATA.md#qwen36-35b-a3b-und-fine-tunes)). Das ausgewählte Modell erneut anklicken, um die Auswahl aufzuheben, dann Strata wählen und dessen **Models**-Liste öffnen, um eines herunterzuladen |
| Strata-Instanz verbleibt auf **starting** | Beim ersten Start für einige Minuten normal (Download + Pack). Die Karte zeigt die Phase; das Log zeigt das Setup von Strata. „setup failed“ bedeutet, dass das Setup abbrach – Zeile `[X]` im Log prüfen |
| Strata-Karte meldet _"this Strata image can't run ... yet: update it"_ | Die Engine des Images unterstützt diese Modellfamilie nicht. Ein neueres Strata-Image unter Settings → Docker Images pullen oder bauen |
| Strata-Log: _"... is not the published file (SHA-256 ..."_ bei einem Coder-Modell | Strata 0.2.17 hat Shard 1 des Coder-IQ1_M neu gepinnt. Die alte Datei funktioniert, liefert aber die alten Gewichte. Für den neuen Build den Ordner des Modells unter `MODELS_DIR/strata/` löschen, in llamaMan neu herunterladen und neu starten |
| Stats-Modal ist leer | **Settings → App Settings → Request recording** aktivieren (siehe [Request-Aufzeichnung & Statistiken](CONFIGURATION.md#request-recording--stats)) |
| Start schlägt mit GPU/CDI-Fehler auf einem Host ohne GPU-Passthrough fehl | Für reine CPU-Nutzung ohne GPU-Gerät **GPU Layers** auf `0` setzen oder die GPU-Laufzeitumgebung korrigieren |
| Port-Konflikt | Das Formular schlägt automatisch einen freien Port vor; bei Bedarf anpassen |
| Modell wird in OpenWebUI nicht angezeigt | Sicherstellen, dass `OLLAMA_BASE_URL=http://llamaman:42069` gesetzt ist. Prüfen, ob `/api/tags` Modelle zurückgibt |
| OpenWebUI erhält 401 | `require_auth` ist aktiv (Standard). API-Key erstellen und `OPENAI_API_KEYS` in OpenWebUI setzen |
| OpenAI- oder Anthropic-Client erhält 503 bei voller Modellauslastung | **Max models loaded at once**-Limit erreicht und die OpenAI- und Anthropic-API können standardmäßig nicht verdrängen. Limit erhöhen oder die Eviction-Umschalter aktivieren: [Modell-Eviction](MODELS.md#model-eviction) |
| Container werden nach dem Stoppen nicht aufgeräumt | llamaMan entfernt Container beim Stoppen. Bei verwaisten Containern nach einem Absturz: `docker ps --filter name=llamaman-` oder llamaMan neustarten (Orphan-Adoption läuft beim Start) |
| Client (Hermes / OpenWebUI / etc.) meldet das trainierte Kontextfenster statt des Preset-Limits | Auf 1.1.2+ aktualisieren. `/api/ps` enthält nun `context_length` mit dem Runtime-ctx, mit dem die Instanz gestartet wurde, und `model_info["<arch>.context_length"]` von `/api/show` wird mit dem effektiven Limit überschrieben |
| Client, der nach einem Queue-Gruppennamen fragt, erhält seinen eigenen Standard-ctx (z. B. 128k) statt des realen Deployment-ctx | `/api/show` und `/v1/models` antworten nun für eine Queue-Gruppe auf jedem geclusterten Node – selbst ohne lokalen Member – unter Nutzung des Runtime-ctx des Peers aus dem geteilten Status. Multi-Member-Gruppen melden das Minimum aller aktiven Member, sodass der angekündigte Wert für jedes Dispatch-Ziel sicher ist. Siehe [Clustering](CLUSTERING.md) |
| Queue-Gruppen-Request liefert `group_full` oder `group_unavailable` zurück | Kein Node konnte die Anfrage annehmen, und die Meldung benennt jeden Node und den Grund. `group_full` kann bei einem erneuten Versuch funktionieren. Für den Rest die benannten Nodes prüfen: [Wenn eine Gruppe nicht bedient werden kann](CLUSTERING.md#when-a-group-cant-be-served) |
| Queue-Gruppenname fehlt in `/api/tags` und `/v1/models` | Gestoppte Mitglieder und Mitglieder auf Offline- oder View-Only-Nodes werden nicht aufgelistet. Prüfen, ob das Mitglied läuft, und `CLUSTER_ADVERTISE_URL` auf seinem Node prüfen: [Queue-Gruppen](CLUSTERING.md#queue-groups) |
| Schlafendes Warteschlangengruppen-Mitglied startet, ohne dass ein Request es erreicht | Erwartetes Verhalten, wenn seine Gruppe ausgelastet bleibt: [Aufwecken unter Last](CLUSTERING.md#waking-under-load). `eager_wake_enabled` auf diesem Node auf `false` setzen, um es zu deaktivieren |
