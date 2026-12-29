# Sprache zu Text (whisper.cpp)

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../en/WHISPER.md) zurückliegen; maßgeblich ist die englische Fassung.

*(jeder Node, GPU oder CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) macht aus Sprache Text. llamaMan startet dessen `whisper-server` als Geschwister-Container, ein Modell pro Instanz, genauso wie llama.cpp, und stellt ihn auf der Modell-API als OpenAIs Transkriptions- und Übersetzungs-Endpunkte bereit. Einzuschalten ist nichts: Jeder Node hat die Engine.

<a id="contents"></a>
## Inhalt

- [Erste Schritte](#getting-started) · [Images](#images) · [API](#api) · [Request-Log](#request-log) · [Grenzen und Verhalten](#limits-and-behaviour)

<a id="getting-started"></a>
## Erste Schritte

**1. Ein Modell holen.** Im Launcher, ohne gewähltes Modell, unter **Inference Engine** **whisper.cpp** wählen und auf **Models** klicken. Die Liste enthält die eigenen mehrsprachigen Modelle von whisper.cpp aus `ggerganov/whisper.cpp`, jeweils in voller Größe und quantisiert:

| Modell | Voll | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** startet einen gewöhnlichen Download und öffnet die Seite **Models**, wo er unter **Downloads** erscheint. Ist er fertig, zeigt die Liste **downloaded**. Jede andere whisper.cpp-Modelldatei (`ggml-*.bin`) funktioniert auch: in das Modellverzeichnis legen oder unter **Models → Download** herunterladen. llamaMan erkennt ein Whisper-Modell an seinem Header und unterscheidet es so von anderen `.bin`-Dateien. Die Bibliothek führt es mit der Engine **whisper.cpp** und **Speech to text**.

**2. Starten.** Das Modell in der Bibliothek wählen. Die Engine ist bereits whisper.cpp, und das Formular zeigt nur, was whisper-server nutzt:

| Einstellung | Standard | Flag | Hinweise |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | Die gesprochene Sprache, aus den Sprachen, die whisper.cpp kennt. Eine Anfrage kann ihre eigene `language` senden |
| **Threads** | die Hälfte der Kerne des Nodes | `-t` | Eine ganze Zahl. Leer oder `0` nutzt die Hälfte der Kerne, die llamaMan nutzen darf |
| **CPU only** | aus | `--no-gpu` | Startet das CPU-Image ohne angehängte GPU. Ein Node ohne GPU läuft immer auf der CPU |
| **Max Concurrent** | `1`, fest | | whisper-server bearbeitet eine Anfrage nach der anderen. Weitere Anfragen warten in llamaMan, bis zu **Max Queue Depth** |

Das Formular behält außerdem Docker-Image, GPU Devices, Speicherlimit, Idle-Timeout, Queue-Sharing, Auto-Restart und **Exclude from Max Models**. Es blendet die llama.cpp-Felder aus (Context Size, GPU-Layer, Sampling, Thinking, Token-Limits, Anti-Loop, Bild- & PDF-Input, Extra Args), und die API lehnt die llama.cpp-only-Felder für ein whisper.cpp-Modell ab.

**3. Audio senden.** Als Modell den Namen verwenden, den `/v1/models` listet: den Dateinamen ohne `.bin`, z. B. `ggml-base`, oder seinen **Display Name**. Die erste Anfrage startet das Modell, wie bei einem Chat-Modell.

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

Der OpenAI-Client funktioniert unverändert:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

Der Link auf der Instanzkarte öffnet die eigene Upload-Seite von whisper-server.

<a id="images"></a>
## Images

| Node | Image |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD oder GPU-Typ Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (es wird kein ROCm-Image veröffentlicht) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| Keine GPU oder **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

Der GPU-Typ des Nodes bestimmt das Image (**Settings → Node & limits**). **Settings → Docker Images** hat eine whisper.cpp-Karte mit den zwei Images des Nodes, dem für seine GPU und dem CPU-Image, gezogen oder nicht, und jedem anderen für whisper.cpp gezogenen Image. Dort werden sie gezogen, aktualisiert und gelöscht. Sie werden nicht automatisch aktualisiert. Ein Start zieht ein fehlendes Image selbst; die Instanz zeigt **starting** mit leerem Log, bis der Pull fertig ist.

Das CUDA-Image startet ohne GPU nicht, deshalb startet **CPU only** immer das CPU-Image, auch wenn eine Instanz neu startet, nachdem der Schalter geändert wurde. Die Image-Liste des Launch-Formulars folgt dem Schalter. Ein anderes im Formular gewähltes Image, etwa ein eigener Build, bleibt wie gewählt.

Noch nicht auf AMD- oder Intel-Hardware verifiziert; bitte melden, was funktioniert.

<a id="api"></a>
## API

Beide Routen liegen auf der Modell-API (`:42069`), wie die Chat-Routen:

| Methode | Endpunkt | Antwort |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | Die Sprache als Text, in der gesprochenen Sprache |
| `POST` | `/v1/audio/translations` | Die Sprache als englischer Text |

Der Body ist `multipart/form-data`, wie OpenAIs API ihn nimmt: `file` (das Audio, in jedem Format, das ffmpeg liest, etwa mp3, wav, m4a, ogg, flac oder webm) und `model`. Die optionalen `language`, `prompt`, `temperature` und `response_format` gehen unverändert an whisper-server.

`response_format` ist `json` (Standard, `{"text": "..."}`), `verbose_json` (mit Segmenten und Zeiten), `text`, `srt` oder `vtt`. Die Antwort kommt im Content-Type dieses Formats zurück.

Fehler haben die OpenAI-Form ([Modellfehler auf Inferenz-Routen](API.md#model-errors-on-inference-routes)):

| Status | Wann |
|---|---|
| `400` | Kein `file`, ein unbekanntes `response_format` oder eine Datei, die kein für whisper.cpp lesbares Audio ist |
| `413` | Der Upload ist größer als **Largest audio upload**, auch wenn er ohne `Content-Length` gesendet wird |
| `422` | Das `model` ist ein Textmodell; oder ein Sprachmodell wurde an eine Text-Route gesendet (Chat, Completions, Embeddings, Rerank, `/v1/messages`, Ollamas `/api/chat` und `/api/generate`) |

**Largest audio upload** liegt unter **Settings → Node & limits**, für alle Nodes (Standard 25 MB). Es wird nur in den Settings gesetzt; eine Umgebungsvariable dafür gibt es nicht.

`/v1/models` listet Sprachmodelle zusammen mit den anderen. Die Ollama-API (`/api/tags`, `/api/ps`, `/api/show`) lässt sie weg, weil Ollama-Clients nur chatten. Im Cluster geht eine Anfrage für ein Modell auf einem anderen Node dorthin, mit dem Upload so, wie er gesendet wurde.

<a id="request-log"></a>
## Request-Log

Mit eingeschaltetem Request-Recording wird eine Transkription wie ein Chat-Turn aufgezeichnet: die Formularfelder, Dateiname, Größe und `sha256` des Audios und das Transkript als Antwort. Das Audio selbst wird nie gespeichert. Auf die Festplatte geschrieben wird es auch nie: llamaMan liest den Upload im Arbeitsspeicher, und whisper.cpp wandelt ihn im `/tmp` der Instanz um, einem Ordner im Arbeitsspeicher (`tmpfs`), der mit dem Stoppen der Instanz verschwindet. Jede Aufnahme ist ihre eigene Konversation, benannt nach ihrem Dateinamen, und dieselbe Datei kommt bei erneutem Senden dazu.

Die Instanzkarte zählt Transkriptionen als Anfragen. Tokens pro Sekunde und Zeit bis zum ersten Token bleiben leer, da whisper.cpp keine Tokens meldet.

<a id="limits-and-behaviour"></a>
## Grenzen und Verhalten

- **Eine Anfrage nach der anderen** pro Instanz. Für mehr gleichzeitig das Modell auf mehreren Nodes in einer Queue-Gruppe betreiben ([Queue-Gruppen](CLUSTERING.md#queue-groups)).
- **Kein Streaming.** Die Antwort kommt, wenn die ganze Datei fertig ist.
- **Übersetzt wird nur ins Englische**, wie bei Whisper selbst.
- Das Modell-Limit zählt whisper.cpp-Instanzen wie jede andere. **Exclude from Max Models** hält eine kleine heraus.
- **Die Modell-API nutzen, nicht den eigenen Port einer Instanz.** Der Port ist whisper-server selbst, und wer ihn erreicht, kann dessen `/load` aufrufen, das das geladene Modell ersetzt oder kaputt macht. llamaMan ruft es nie auf.
