# Architektur, Request-Flow & Design-Entscheidungen

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../en/ARCHITECTURE.md) zurückliegen; maßgeblich ist die englische Fassung.

Wie llamaMan unter der Haube funktioniert. Die Single-Node-Übersicht befindet sich in der [README](../../README.md#architecture); diese Seite ergänzt die Cluster-Perspektive sowie detaillierte Einblicke.

## Inhalt

- [Cluster-Ansicht](#cluster-ansicht) · [Funktionsweise](#funktionsweise) · [Ports und wie Clients sich verbinden](#ports-and-clients) · [Request-Flow](#request-flow) · [Design-Entscheidungen und Trade-offs](#design-entscheidungen-und-trade-offs)

## Cluster-Ansicht

```mermaid
flowchart TB
  client([Client])
  subgraph A[Node A]
    lmA[llamaMan]
    a1[qwen2.5-14b]
    a2[gpt-oss-20b]
  end
  subgraph B[Node B]
    lmB[llamaMan]
    b1[qwen2.5-14b]
    b2[deepseek-v3]
  end
  db[(Shared MariaDB<br/>presets · instance state · heartbeats)]
  client -->|prompt| lmA
  lmA ==>|forward when peer is less loaded| lmB
  lmA --> a1
  lmA --> a2
  lmB --> b1
  lmB --> b2
  lmA -.- db
  lmB -.- db
  classDef core fill:#4f46e5,stroke:#312e81,color:#fff
  classDef worker fill:#0d9488,stroke:#134e4a,color:#fff
  classDef ext fill:#64748b,stroke:#334155,color:#fff
  class lmA,lmB core
  class a1,a2,b1,b2 worker
  class client,db ext
```

## Funktionsweise

**Containerisiert vs. Bare-Metal.** llamaMan läuft standardmäßig in Docker (`llamaman-net`, erreicht Geschwister-Container über deren Containernamen) oder als Bare-Metal-Prozess auf dem Host (erreicht gestartete Container über `localhost` auf deren publizierten Ports). Der Modus wird automatisch erkannt; erzwingen über `LLAMAMAN_IN_DOCKER`.

**Heterogene Cluster.** Jeder Node besitzt seine eigene Hardware (GPU-Anzahl/-Hersteller/-VRAM), seine eigenen Modelldateien auf der Festplatte, sein eigenes llama.cpp-Image und seine eigenen hardwarebezogenen Preset-Overrides. Die gemeinsame Datenbank enthält Presets, Benutzer, API-Keys, knotenbezogene Instanzzustände und Cluster-Heartbeats – nicht die Modelldateien selbst. Siehe [Clustering](CLUSTERING.md).

**Queue-bewusstes Dispatching + knotenübergreifendes Work-Stealing.** Wenn zwei Nodes dasselbe Modell (oder denselben `share_queue_group`-Alias) bereitstellen, wird ein eingehender Request für diesen Namen an das wache Mitglied geroutet, das aktuell die wenigsten laufenden Requests verarbeitet. Gesunde Mitglieder kommen zuerst, dann solche, die noch laden, und schlafende Mitglieder erst nach allem, was wach ist, einschließlich Fallbacks. Ist der ausgewählte Node ausgelastet, versucht sein `RequestGate` weiterhin, den Request an einen Peer mit einem freien Slot auf einem gesunden Mitglied zu übergeben, anstatt ihn in die Warteschlange zu stellen. Bleibt eine Gruppe ausgelastet, wacht ein schlafendes Mitglied vorzeitig auf; siehe [Aufwecken unter Last](CLUSTERING.md#waking-under-load). Gestoppte Mitglieder werden niemals gestartet, um die Last auszugleichen.

**Modell-Laden + LRU-Eviction.** Der `:42069`-Kompatibilitätsproxy startet Modelle bei Bedarf automatisch. Sobald **Max models loaded at once** (Settings → Node & limits) erreicht ist, wird die am längsten nicht genutzte Nicht-Admin-Instanz gestoppt, um Platz zu schaffen. Schlafende Instanzen belegen weiterhin einen Slot; der Idle-Timeout ist eine separate Achse. Vollständige Regeln: [Modell-Eviction](MODELS.md#model-eviction).

**Resilienter Speicher.** MariaDB liegt auf dem kritischen Pfad jedes Requests (die Authentifizierung liest Einstellungen und Keys bei jedem Aufruf). Ein lokaler JSON-Spiegel in `DATA_DIR/db_mirror/` schreibt jedes knotenbezogene Update direkt durch (Write-Through); öffnet der Schutzschalter (Circuit Breaker), fallen Lesezugriffe auf den Spiegel zurück und Schreibzugriffe werden protokolliert und bei Wiederverbindung nachgespielt. Standardmäßig deaktiviert, Aktivierung über eine einzelne Einstellung: [Surviving a database outage](CONFIGURATION.md#surviving-a-database-outage-local-mirror).

**Multimodal.** Vision-Modelle laden ihren `--mmproj`-Projektor parallel zum Haupt-GGUF. Sowohl OpenAI `image_url` / `file` als auch Ollama `images[]` funktionieren. PDFs werden seitenweise gerastert oder über den Fast-Path als extrahierter Text verarbeitet, wenn das PDF digital erzeugt wurde. Details: [Bild- & PDF-Input](LAUNCH-SETTINGS.md#image--pdf-input).

**Fehlerverhalten.** Ein ausgefallener Container wird vom Poller erkannt und markiert; der Instanz-Slot wird beim nächsten Tick freigegeben. Ein beendeter llamaman-Prozess übernimmt beim Neustart markierte Container, die noch laufen (Gate, Sidecar-Proxy und Log-Tail-Relay werden neu aufgebaut), sodass keine `--restart=always`-Verrenkungen nötig sind. Ein Peer-Node, der sein Heartbeat-Fenster verpasst, wird vom Dispatching ausgeschlossen, bis er zurückkehrt.

**llama.cpp ohne Rebuild von llamaman aktualisieren:** Ziehen Sie ein neueres `server-*`-Image über die Benutzeroberfläche (Settings → Docker Images, siehe [Docker-Image-Verwaltung](MODELS.md#docker-image-management)) oder rufen Sie den Pull-Endpoint auf. Neue Instanzen starten mit dem neuen Image; bestehende Instanzen laufen weiter, bis Sie sie neustarten.

<a id="ports-and-clients"></a>
## Ports und wie Clients sich verbinden

Jedes laufende Modell hat einen eigenen Port aus einem Pool (`PORT_RANGE_START`–`PORT_RANGE_END`, Standard 8000–8020). Ein Port bedient jeweils ein Modell.

### Die Modell-API verwenden

Der empfohlene Weg ist die Modell-API von llamaMan: Ollama-, OpenAI- und Anthropic-kompatibel, auf `:42069` (`LLAMAMAN_PROXY_PORT`) und auf dem UI-Port `:5000`. Ein Client sendet einen Modellnamen, und llamaMan startet oder weckt das Modell, setzt das Modelllimit durch, stellt Anfragen in die Warteschlange und verteilt sie über die Nodes. Der eigene Port eines Modells tut nichts davon.

Ein Modell kann mit jedem Namen angefragt werden, den die API in `/api/tags` und `/v1/models` listet:

| Name | Herkunft | Was eine Anfrage bewirkt |
|---|---|---|
| Dateiname | Die GGUF-Datei, z. B. `Qwen2.5-14B-Instruct-Q4_K_M` | Startet dieses Modell auf diesem Node |
| **Display Name** | Im Startformular gesetzt. Ersetzt den Dateinamen in der Liste. | Wie der Dateiname |
| **Queue group name** | Queue-Sharing an, mit einem Gruppennamen im Startformular | Geht an das am wenigsten ausgelastete Mitglied der Gruppe, auf jedem Node. Jedes Mitglied wird auf seinem Node weiter unter seinem eigenen Namen gelistet, und dieser Name erreicht nur dieses eine Deployment. |
| `name@node` | **Settings → Cluster → Advertise hosted node tag** | Startet das Modell nur auf diesem Node |
| Modell eines anderen Nodes | **Settings → Cluster → Advertise remote node models** | Geht an den Node, der es hat |

### Der eigene Port eines Modells

Sie können sich direkt mit dem Port eines Modells verbinden. llamaMan verwaltet diese Verbindungen nicht: kein Modelllimit, keine Warteschlange über Nodes, kein Wecken einer gestoppten Instanz. Der Port ist außerdem nicht fest:

| Instanz | Ihr Port |
|---|---|
| Läuft oder startet | Von der Instanz belegt |
| Schläft | Behalten, damit die Instanz auf demselben Port aufwacht |
| Gestoppt | Zurück in den Pool für andere Instanzen |
| Nach einem Stopp neu gestartet | Nimmt einen Port aus dem Pool: den alten, wenn er noch frei ist, sonst einen anderen |

### Modelllimit

**Settings → Node & limits → Max models loaded at once** (Standard 1, pro Node; früher die Umgebungsvariable `LLAMAMAN_MAX_MODELS`) begrenzt, wie viele Modelle gleichzeitig auf einem Node laufen.

| Fall | Zählt zum Limit |
|---|---|
| Neuer Start | Ja |
| Gestoppte Instanz neu gestartet | Ja, wie ein neuer Start: ein inaktives Modell wird verdrängt, um Platz zu machen, oder der Start wird abgelehnt. Die Regeln stehen unter [Modell-Eviction](MODELS.md#model-eviction). |
| Schlafende Instanz geweckt | Kein neuer Platz. Sie zählt schon, während sie schläft. |
| Modell mit **Exclude from Max Models** an (Startformular) | Nie gezählt, nie verdrängt |

## Request-Flow

Ein konkreter OpenAI-kompatibler Chat-Request in einem Zwei-Knoten-Cluster:

1. Client sendet `POST /v1/chat/completions` an `nodeA:42069` mit dem Modell `qwen2.5-14b`.
2. `nodeA` schlägt das Ziel nach: Es ist ein aktives Modell auf diesem Node **und** auf `nodeB`. Beide gehören zur selben effektiven Queue-Gruppe.
3. Der Dispatcher fragt die aktuelle Auslastung jedes Kandidaten ab (ein kurzlebiger gecachter Probe-Call + Kurzzeit-Inflight-Zähler) und stuft wache Mitglieder vor schlafenden ein. Ein Peer, der die Abfrage nicht beantwortet, bleibt anhand seines Snapshots ein Kandidat, wird aber zuletzt eingereiht. `nodeB` ist weniger ausgelastet → der Request wird an die Advertise-URL von `nodeB` (dessen `:5000`-UI/API-Port) auf demselben Pfad weitergeleitet.
4. `nodeB` belegt einen Gate-Slot (429, falls die Queue voll ist und kein Peer Kapazitäten frei hat). Wenn Sampling-Overrides aktiv sind, werden sie injiziert. Falls ein instanzspezifischer Sidecar existiert (Idle / Max-Concurrent / Proxy-Sampling), landet der Request zuerst beim Sidecar, der den Container aufweckt, falls dieser schläft.
5. Der Sidecar leitet an `llama-server` auf dessen internem Port weiter. Der Stream fließt über den Sidecar → `nodeB` → `nodeA` → Client zurück.
6. Beim Ende des Streams: Der Request-Log-Worker erfasst TTFT / Durchsatz / finale Token-Anzahl; der Gate-Slot wird freigegeben; der LRU-Zeitstempel wird aktualisiert, damit diese Instanz nicht als nächste verdrängt wird.

Wäre `nodeB` zwischen dem Heartbeat und diesem Aufruf offline gegangen, hätte der Dispatcher den Verbindungsfehler erkannt und den nächsten Kandidaten neu ausgewählt (in diesem Fall lokal). Dasselbe geschieht, wenn die Queue von `nodeB` voll ist oder wenn er den Request nicht bedienen kann, weil sein Mitglied gerade stoppt oder gestoppt ist oder das Aufwecken fehlgeschlagen ist. Kann kein Node den Request annehmen, erhält der Client ein `429` oder `503`, das jeden Node und den Grund benennt.

## Design-Entscheidungen und Trade-offs

- **Ein Gunicorn-Worker, `gthread`, `preload_app=False`.** Der Live-Status (Instanzen, Gates, Downloads, Idle-Proxies) liegt in In-Memory-Python-Dictionaries; mehrere Worker würden diesen fragmentieren. Nebenläufigkeit wird über Threads realisiert (`threads=32` – dimensioniert für cluster-weitergeleitete Generierungen, die einen Thread für ihre gesamte Dauer belegen). Trade-off: Keine horizontale Skalierung innerhalb eines Hosts; Skalierung erfolgt stattdessen durch das Hinzufügen weiterer Cluster-Nodes.
- **`LLAMAMAN_NODE_NAME` ist verpflichtend.** Er fungiert als Partitions-Key des Speichers. Eine nachträgliche Änderung trennt die Datensätze dieses Nodes ab. Trade-off: Eine zusätzliche Umgebungsvariable selbst bei Single-Node-Installationen, aber eine gemeinsame Datenbank bleibt clusterweit konsistent und Altdaten werden beim ersten Start automatisch übernommen.
- **Der Entry-Node hält die Verbindung.** Ein weitergeleiteter Request belegt sowohl auf dem Entry-Node als auch auf dem Ziel-Node für die gesamte Dauer der Generierung einen Thread – kein clientseitiges Dispatching, sodass jeder OpenAI-/Ollama-Client unverändert funktioniert. Trade-off: Der Thread-Pool des Entry-Nodes begrenzt die maximale Anzahl gleichzeitiger knotenübergreifender Inferenzen.
- **Sentinel-Weiterleitung.** llama.cpp-Werte wie `-2 = all` für `--n-gpu-layers` oder `-1 = --cpu-moe` werden unverändert durchgereicht, anstatt sie auf unserer Seite zu übersetzen. Trade-off: Anfällig für vorgelagerte Bedeutungsänderungen dieser Sentinel-Werte, aber keine Übersetzungsabweichungen und jedes llama-server-Release ist sofort am selben Tag nutzbar.
- **In-Memory-Status, DB als Spiegel.** Die maßgebliche Wahrheit zur Laufzeit sind die Dictionaries auf Modulebene unter einem Lock; die Datenbank ist ein persistenter Spiegel. Trade-off: Ein Absturz zwischen Speicherpunkten verliert Sekunden, keine Requests – jeder zustandsändernde Aufruf erstellt vor der Rückgabe einen Snapshot im Backend.
- **`ResilientBackend` ist standardmäßig deaktiviert.** Bei einer geteilten MariaDB aktiviert eine einzelne Einstellung einen lokalen JSON-Spiegel + Schreibjournal, sodass ein DB-Ausfall nicht jeden Request mit 500 quittiert oder den Start verhindert. Standardmäßig deaktiviert, damit Single-DB-Deployments den einfacheren Codepfad behalten. Trade-off: Der Spiegelmodus gleicht beim Wiederverbinden knotenbezogene Zeilen vollständig ab; er eignet sich daher nicht für Cluster, in denen zwei Nodes dieselben partitionierten Daten gleichzeitig verändern (was designbedingt ohnehin nicht vorkommt).
