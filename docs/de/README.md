<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Ein Endpunkt für alle Ihre lokalen Modelle.</h3>

<p align="center">
  Startet <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>-, <a href="STRATA.md">Strata</a>- und <a href="WHISPER.md">whisper.cpp</a>-Container auf einem Rechner oder einem ganzen Cluster, legt sie schlafen, weckt und verdrängt sie,<br>hinter einer einzigen Ollama-, OpenAI- und Anthropic-kompatiblen API, gesteuert über ein Browser-UI.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-schnellstart"><b>Schnellstart</b></a> ·
  <a href="#-dokumentation"><b>Doku</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Releases</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <b>Deutsch</b> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt-BR/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../../README.md) zurückliegen; maßgeblich ist die englische Fassung.

## 🦙 Was es ist

llamaMan ist eine Orchestrierungs-Engine für lokale Inferenz-Server. Es startet [llama.cpp](https://github.com/ggml-org/llama.cpp)-, [Strata](STRATA.md)- und [whisper.cpp](WHISPER.md)-Container auf einem oder mehreren Rechnern, legt sie schlafen, weckt und verdrängt sie und stellt sie alle hinter einen einzigen Ollama- und OpenAI-kompatiblen Endpunkt — gesteuert über ein Browser-UI und eine REST-API. Ein fertiges Docker-Image ist auf Docker Hub veröffentlicht: **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

Es enthält selbst keinen Inferenz-Code und hat keine GPU-Abhängigkeit: Engines laufen als Geschwister-Container über den Docker-Socket, ein llama.cpp-Upgrade heißt also nur, ein neueres `server`-Image zu pullen. Anfragen an ein Modell, das nicht läuft, starten oder wecken es bei Bedarf, und ist das Limit gleichzeitig geladener Modelle erreicht, wird das am längsten untätige verdrängt, um Platz zu schaffen. Mit aktiviertem Clustering teilen Nodes ihren Zustand über eine gemeinsame Datenbank und Heartbeats, und eine Anfrage an eine Queue-Gruppe geht an das am wenigsten ausgelastete wache Mitglied auf einem beliebigen Node — staut sich dessen lokale Queue, wandert sie zu einem Peer mit freier Kapazität.

> Die Flag-Semantik von llama-server ist die maßgebliche Quelle auf llama.cpp-Seite: **[server CLI reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Funktionen

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Universelles GPU-Image**<br>
ein Ablauf für NVIDIA, AMD (ROCm), Intel Arc, CPU; Hersteller wird automatisch erkannt (Vulkan ist opt-in über **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Ollama, OpenAI + Anthropic Proxy auf `:42069`**<br>
Open WebUI lässt sich direkt anbinden; Modelle starten bei Bedarf automatisch und werden per LRU verdrängt, sobald **Max models loaded at once** (Settings → Node & limits) erreicht ist

</td>
</tr>
<tr>
<td valign="top">

**📚 Modellbibliothek + Downloader**<br>
HuggingFace-Downloads mit Speed-Limits, Fortsetzung, Auto-Retry, Republish-Erkennung mit atomarem Re-Pull

</td>
<td valign="top">

**🚀 One-Click-Launch + Presets**<br>
jeder llama.cpp-Regler (Spec-Decoding, MoE-Offload, KV-Quant, mmproj, PDF-Input …) ist ein vollwertiges UI-Feld, mit Live-Preset-Updates für Felder, die keinen Neustart brauchen

</td>
</tr>
<tr>
<td valign="top">

**📈 Instanz-Monitoring**<br>
VRAM pro GPU, Container-CPU/RAM, TTFT / Durchsatz / Latenz pro Instanz

</td>
<td valign="top">

**🖼️ Bild-, PDF- & Sprach-Input**<br>
Vision-Modelle mit `--mmproj`; PDFs werden seitenweise gerastert; [Sprache zu Text](WHISPER.md) mit whisper.cpp, auf GPU oder CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Multi-Node-Clustering** <sub>opt-in</sub><br>
heterogene Nodes als ein logischer Cluster; aggregiertes Dashboard; Load Balancing über gemeinsame Warteschlangen

</td>
<td valign="top">

**🔐 Auth**<br>
Benutzerkonten, API-Keys (Bearer-Tokens), Auth-Umschalter pro Endpoint

</td>
</tr>
<tr>
<td valign="top">

**⚡ Strata-Engine** <sub>opt-in · NVIDIA oder AMD</sub><br>
[Strata](https://github.com/Niko1221/Strata)-Instanzen neben llama.cpp-Instanzen starten

</td>
<td valign="top">

**🧠 Knowledge Base + MCP-Server** <sub>opt-in · MariaDB-Backend</sub><br>
Dokumente als Topics ablegen, mit dem eigenen Embedding-Modell nach Bedeutung durchsuchen und das Ganze für jeden MCP-Client bereitstellen - alles lokal

</td>
</tr>
</table>

## 📸 Screenshots

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: Bibliothek, Quants, Fähigkeiten und Downloads</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: Modell wählen, jede llama.cpp-Option einstellen</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: Durchsatz, Latenz, Tokens und Konversationen</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: Hardware und Limits pro Node, clusterweite Timeouts</sub></p></td>
</tr>
</table>

## 📋 Voraussetzungen

- Docker mit Zugriff auf `/var/run/docker.sock`
- **Eine** der folgenden Optionen:
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) für NVIDIA-GPUs
  - [ROCm-kompatibles Setup](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) für AMD-GPUs
  - Intel Arc mit Zugriff auf `/dev/dri`
  - Nur CPU

## 🚀 Schnellstart

Bearbeiten Sie zuerst `docker-compose.yml`:

- Setzen Sie `HOST_MODELS_DIR` / `HOST_LOGS_DIR` auf die **tatsächlichen Host-Pfade**, die Ihren Volume-Mounts zugrunde liegen (llamaMan gibt sie beim Spawnen von Geschwister-Containern an den Docker-Daemon weiter).
- `LLAMAMAN_NODE_NAME` (`srv1` in der Beispiel-Compose-Datei; es gibt **keinen eingebauten Standardwert** - die App startet ohne ihn nicht) ist **für jede Installation erforderlich** - er ist der Partitionsschlüssel für den gespeicherten Zustand dieses Deployments. Einmal wählen, beibehalten (eine spätere Änderung verwaist den gespeicherten Zustand).

Starten:

```bash
docker compose up --build
```

llamaMan erkennt die GPU und wählt das passende llama.cpp-Image (CUDA, ROCm, SYCL oder CPU). Um ein anderes Image festzulegen oder Vulkan zu nutzen, stellen Sie es unter **Settings → Docker Images** und **Settings → Node & limits** ein - ohne Änderung an der Compose-Datei.

Für natives NVIDIA-VRAM-Monitoring zusätzlich `deploy.resources.reservations` in `docker-compose.yml` einkommentieren.

- **Management-UI**: <http://localhost:5000> (Admin auf `/setup` anlegen)
- **Ollama-kompatible API**: <http://localhost:42069>
- **llama-server-Instanzports**: 8000-8020 (Instanzen hinter llamaMans Proxy sind mit der Beispiel-Compose-Datei über die Host-Ports 18000-18020 erreichbar)

> **Sicherheitshinweis:** Das gemountete `/var/run/docker.sock` gibt dem Container die volle Kontrolle über Docker auf dem Host. Es gelten die üblichen Implikationen von Docker-Socket-Zugriff.

Bare-Metal-Betrieb (Dev, WSL)? Siehe [Bare-Metal-Betrieb](CONFIGURATION.md#running-bare-metal).

## 🧩 Minimale Compose-Konfiguration

Drei Variablen sind erforderlich; alles andere hat einen Standardwert oder wird in der App eingestellt:

| Variable | Beschreibung |
|---|---|
| `LLAMAMAN_NODE_NAME` | Eindeutiger, stabiler Name dieses Deployments - einmal wählen, beibehalten |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Tatsächliche Host-Pfade hinter den Volumes für Modelle und Logs (der Docker-Daemon mountet sie in die llama-server-Container) |

Optional: `DATABASE_URL` (MariaDB statt JSON-Dateien), `SECRET_KEY` und `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` für Clustering. Das Docker-Netzwerk und das Archiv-Volume werden am Container erkannt.

Modell-Limit, Timeouts, GPU-Typ und -Geräte, Standard-Images und Strata-Optionen sind nach **Settings → Node & limits** und **Settings → Docker Images** umgezogen. Ihre alten Umgebungsvariablen gelten weiter, bis ein Wert in Settings gespeichert wird, sind aber veraltet - die UI und das Startlog listen auf, welche noch genutzt werden. Vollständige Referenz: [Umgebungsvariablen](CONFIGURATION.md#environment-variables).

## 🏁 Ihr erstes Modell

1. **Modell besorgen.** Entweder eine `.gguf` in Ihr Modellverzeichnis legen, oder das UI öffnen, ein HuggingFace-Repository unter **Models → Download** wählen und llamaMan es ziehen lassen.
2. **Starten.** Auf dem Dashboard **Launch** klicken, das Modell in der Bibliothek wählen und starten. llamaMan spawnt einen llama-server-Container, und die Instanz erscheint mit einem Status-Badge. Die Defaults (4096 ctx, automatische GPU-Layer) funktionieren für die meisten Modelle; **Save Preset** merkt sich Ihre Einstellungen. Jedes Launch-Feld ist in [Launch settings](LAUNCH-SETTINGS.md) dokumentiert.
3. **API-Key anlegen.** Unter **API Keys** einen anlegen (`llm-xxxxxxxxxx`). Modell-Endpoints verlangen standardmäßig ein Bearer-Token.
4. **Client darauf zeigen.** Jeder OpenAI-, Ollama- oder Anthropic-Client funktioniert gegen `:42069` (das Anthropic-SDK sendet an `/v1/messages`). Für Open WebUI:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI listet Ihre Modelle über `/api/tags` (nach GGUF-Dateinamen-Stem, sofern Sie keinen **Display Name** setzen); die Auswahl startet es automatisch, wartet bis healthy und proxyt dann. Setzen Sie pro Modell einen **Display Name**, um einen freundlichen Namen statt des rohen Quant-Dateinamens zu zeigen.

> **Cap-Hinweis:** Das Modell-Limit ist standardmäßig 1 (**Settings → Node & limits**). Mit gesetztem Cap verdrängt die Ollama-Verbindung bei vollen Slots das LRU-Modell, die OpenAI-Verbindung (`OPENAI_API_BASE_URLS`) liefert jedoch, wie ein Anthropic-Client, standardmäßig **503** - wählen Sie einen der beiden Wege oder erhöhen Sie das Cap. Regeln: [Modell-Eviction](MODELS.md#model-eviction).

Wenn etwas schiefgeht, deckt [Fehlerbehebung](#-fehlerbehebung) unten die häufigsten Erststart-Fehler ab.

## 🔐 Authentifizierung

Zwei Anmeldeinformations-Typen:

- **Session-Cookies** für das UI (über `/setup` beim ersten Start angelegt)
- **API-Keys** für externe Clients (`Authorization: Bearer llm-xxxxxxxxxx`), verwaltet unter **API Keys** im UI

Der Umschalter **„Require authentication for all endpoints“** (standardmäßig aktiv) steuert, ob modellbereitstellende Endpoints ein Bearer-Token verlangen. Details: [Authentication](CONFIGURATION.md#authentication-detail).

## 🏗️ Architektur

llamaMan ist eine kleine Python-App, die llama.cpp-Code niemals direkt anfasst. Sie spawnt jedes `llama-server` als Geschwister-Container über den Docker-Socket, überwacht die Flotte und stellt eine OpenAI/Ollama-Vordertür bereit.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'ui-sans-serif, system-ui, sans-serif', 'fontSize': '14px', 'primaryColor': '#ecfdf5', 'primaryBorderColor': '#10b981', 'primaryTextColor': '#064e3b', 'lineColor': '#64748b', 'clusterBkg': '#f8fafc', 'clusterBorder': '#cbd5e1', 'edgeLabelBackground': '#f8fafc'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 40, 'rankSpacing': 60}}}%%
flowchart LR
  client[Client<br/>Open WebUI / any OpenAI or Ollama client]

  subgraph nodeA[Node A]
    lmA[llamaman<br/>:5000 UI · :42069 compat]
    subgraph workersA[llama-server siblings on host GPUs]
      wA1[qwen2.5-14b]
      wA2[gpt-oss-20b]
    end
  end

  subgraph nodeB[Node B]
    lmB[llamaman]
    subgraph workersB[llama-server siblings]
      wB1[qwen2.5-14b]
      wB2[deepseek-v3]
    end
  end

  db[(Shared storage<br/>presets · instance state · heartbeats)]

  client -->|prompt| lmA
  lmA -->|forward when a peer is less loaded| lmB
  lmA --> wA1
  lmA --> wA2
  lmB --> wB1
  lmB --> wB2
  lmA <-.-> db
  lmB <-.-> db

  classDef core fill:#059669,stroke:#064e3b,color:#fff
  classDef worker fill:#0891b2,stroke:#164e63,color:#fff
  classDef ext fill:#64748b,stroke:#334155,color:#fff
  class lmA,lmB core
  class wA1,wA2,wB1,wB2 worker
  class client,db ext
```

Das Single-Node-Bild (Standard) ist nur die obere Hälfte - ein llamaman-Container, N `llama-server`-Geschwister auf dem lokalen Docker-Daemon, keine Cluster-Peers, JSON-Dateien statt der gemeinsamen DB. Clustering ist opt-in und additiv.

Wie es im Detail funktioniert - Request-Flow, Queue-bewusstes Dispatching, Fehlerverhalten, Design-Trade-offs: [Architecture](ARCHITECTURE.md).

## 📖 Dokumentation

| Leitfaden | Inhalt |
|---|---|
| [Launch settings](LAUNCH-SETTINGS.md) | Jedes Launch-Formular-Feld und sein llama-server-Flag: ctx, KV-Cache, GPU-Layer, MoE-Offload, Spec-Decoding, Sampling-Overrides, Nebenläufigkeit & Queueing, Live-Preset-Updates, [Image & PDF input](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), Proxy pro Instanz, Idle-Timeout |
| [Models](MODELS.md) | Display Names, Modell-Updates, [Entscheidungsmodelle](MODELS.md#decision-models) (`/v1/systemone`), [Modell-Eviction](MODELS.md#model-eviction), Download-Einstellungen, Docker-Image-Verwaltung, Modell-Archiv, Backup & Restore, Bereinigung |
| [Configuration & storage](CONFIGURATION.md) | Bare-Metal-Installationen, Auth-Details, GPU-Stats, Request-Aufzeichnung, JSON- vs. MariaDB-Backends, [einen DB-Ausfall überstehen](CONFIGURATION.md#surviving-a-database-outage-local-mirror) und die vollständige [Umgebungsvariablen](CONFIGURATION.md#environment-variables)-Referenz |
| [Clustering](CLUSTERING.md) | Multi-Node-Setup: gemeinsame DB, Heartbeats, Load Balancing über gemeinsame Warteschlangen, Aufwecken unter Last, Routing-Fehler |
| [Knowledge Base & MCP](KNOWLEDGE-BASE.md) | Topics, Embeddings, MCP-Endpoint, Zugriffsmodi |
| [Strata](STRATA.md) | Die zweite Inferenz-Engine: Setup, Katalog, Grenzen, Design-Notizen |
| [Sprache zu Text](WHISPER.md) | whisper.cpp: Modelle, Launch-Einstellungen, Images, `/v1/audio/transcriptions` und `/v1/audio/translations`, das Request-Log |
| [REST API](API.md) | Kern-Endpoints: Instanzen, Downloads, Presets, Einstellungen, Request-Log, Eigenheiten des Launch-Bodies |
| [Troubleshooting](TROUBLESHOOTING.md) | Die vollständige Symptom → Fix-Tabelle |

## 🩺 Fehlerbehebung

| Symptom | Fix |
|---|---|
| Instanz hängt bei **starting** | Logs über den Logs-Button prüfen. Üblich: OOM, Tippfehler im Modellpfad, defektes GGUF, Image nicht gezogen |
| _"Docker image not found"_ | Passendes Image ziehen: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (oder `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ beim Start | Sicherstellen, dass `/var/run/docker.sock` gemountet ist (Standard in `docker-compose.yml`) |
| Keine GPU / CUDA-Fehler | Sicherstellen, dass das NVIDIA Container Toolkit installiert ist und `docker run --gpus all` auf dem Host funktioniert |
| GPU-Stats nicht verfügbar | NVIDIA: den Block `deploy.resources.reservations` einkommentieren. AMD/Intel: sicherstellen, dass `/sys/class/drm:ro` gemountet ist. Intel Arc zeigt VRAM als n/a: zusätzlich `/dev/dri` als Gerät an den llamaMan-Container übergeben (`devices:`, nicht als Volume) und für Karten der A-Serie oder Kernel vor 6.18 die Capability `PERFMON` hinzufügen |
| Modell erscheint nicht in OpenWebUI | Sicherstellen, dass `OLLAMA_BASE_URL=http://llamaman:42069`. Prüfen, ob `/api/tags` Modelle liefert |
| OpenWebUI bekommt 401 | `require_auth` ist aktiv (Standard). API-Key anlegen und `OPENAI_API_KEYS` in OpenWebUI setzen |
| OpenAI- oder Anthropic-Client bekommt 503, wenn Modelle voll sind | **Max models loaded at once**-Cap erreicht und die OpenAI- und Anthropic-API können standardmäßig nicht verdrängen. Cap erhöhen oder Eviction-Umschalter aktivieren: [Modell-Eviction](MODELS.md#model-eviction) |
| Portkonflikt | Das Formular schlägt automatisch einen freien Port vor; bei Bedarf anpassen |

Vollständige Tabelle: [Troubleshooting](TROUBLESHOOTING.md).

## 🙏 Danksagungen

Diese Arbeit wäre ohne [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) und [Strata](https://github.com/Niko1221/Strata) nicht möglich.

## 📄 Lizenz

llamaMan ist unter der [Elastic License 2.0](../../LICENSE) lizenziert. Sie dürfen die Software nutzen, kopieren, verbreiten und ändern, vorbehaltlich:

- Keine Bereitstellung der Software für Dritte als gehosteter / verwalteter Dienst, bei dem der Dienst Nutzern Zugriff auf einen wesentlichen Teil seiner Funktionen oder Funktionalität gibt.
- Kein Entfernen oder Verschleiern von Lizenz-, Urheberrechts- oder sonstigen Hinweisen des Lizenzgebers.

### Drittanbieter-Lizenzen

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** von Fonticons, Inc. - Icons (CC BY 4.0), Fonts (SIL OFL 1.1) und Code (MIT). Der vollständige Lizenztext liegt bei in [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
