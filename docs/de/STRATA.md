# Strata-Engine

> **Hinweis:** Dies ist eine Übersetzung und kann hinter der [englischen Fassung](../en/STRATA.md) zurückliegen; maßgeblich ist die englische Fassung.

*(opt-in, NVIDIA oder AMD)* [Strata](https://github.com/Niko1221/Strata) betreibt die Mixture-of-Experts-Familie Qwen3.8-Flash-Next (und ihre Coder-, Swift-1.5- und Unsloth-Varianten), Qwen3.6-35B-A3B und Inkling-2-Mini auf Consumer-GPUs von NVIDIA oder AMD (ROCm) plus System-RAM. llamaMan kann Strata-Instanzen neben llama.cpp-Instanzen starten, überwachen, proxyen, schlafen/wecken und stoppen. Das Verhalten von llama.cpp ändert sich nicht: die Engine-Schicht (`core/engines/`) hält den llama.cpp-Launch byte-für-byte identisch (snapshot-getestet).

## Inhalt

- [Erste Schritte](#getting-started) · [Qwen3.6-35B-A3B und Fine-Tunes](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash und Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Grenzen und Verhalten](#limits-and-behaviour) · [Design-Notizen und Verifikation](#design-notes-and-verification)

<a id="getting-started"></a>
## Erste Schritte

**1. Image besorgen.** Für AMD siehe [AMD (ROCm)](#amd-rocm) weiter unten. Für NVIDIA (der Host braucht den NVIDIA-Treiber **580+**, also CUDA 13, und das NVIDIA Container Toolkit). Nach dem Aktivieren von Strata (Schritt 2) entweder ein vertrauenswürdiges Image per Namen unter **Settings → Docker Images** ziehen (Engine *Strata* in der Pull-Zeile), oder **Pull repo & build latest** nutzen, was das Repository nach `STRATA_SRC_DIR` herunterlädt und **Built image name** über den Docker-Socket für die GPU-Generationen des Nodes baut (aus dem Treiber gelesen; alle unterstützten, falls das fehlschlägt), oder es von Hand bauen:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

Upstream veröffentlicht ein ROCm-Image pro GPU-Familie. Das passende für die Karte unter **Settings → Docker Images** ziehen (Engine *Strata*) oder als **Default Strata image** setzen:

| Karte | Image |
|---|---|
| RX-9000-Serie, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| RX-7000-Serie (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- Der Node muss im ROCm-Modus laufen: an einer AMD-Karte erkannt oder **GPU type** `rocm` (Settings → Node & limits). Mit **GPU type** `vulkan` wird Strata abgelehnt, weil der Vulkan-Modus kein `/dev/kfd` durchreicht. **GPU type** `rocm` auch setzen, wenn neben der AMD-Karte eine Intel-iGPU steckt.
- *Pull repo & build latest* ist auf AMD-Nodes ausgeblendet: Das Dockerfile des Repositorys baut nur die CUDA-Engine.
- Ein Image enthält eine GPU-Familie, daher braucht ein Node mit Karten aus zwei Familien (z. B. RX 7900 XTX + RX 9070) **GPU Devices** auf eine Familie gepinnt.
- RX 6000 (RDNA 2) und die 780M haben kein veröffentlichtes Image und werden nicht unterstützt.
- Noch nicht auf AMD-Hardware verifiziert; bitte melden, was funktioniert.

**2. Aktivieren** auf dem llamaMan-Node: **Strata engine** unter **Settings → Node & limits** einschalten. Settings → Docker Images zeigt dann die Strata-Karte: die gezogenen Strata-Images, das gebaute (heruntergeladener und gebauter Commit, der Build-Button) und ihr Auto-Update. Das Launch-Formular bietet Strata an, sobald eines davon auf dem Node ist.

**3. Launch.** Die Modellbibliothek erhält einen virtuellen Eintrag pro Familie × Größe: `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(experimentell)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Jeder ist seine eigene Instanz und sein eigener Container, daher funktioniert das Modellwechseln wie bei llama.cpp: eine andere Instanz starten oder wecken, mit den üblichen [Eviction](MODELS.md#model-eviction)-Regeln (eine Strata-Instanz ist ein Chat-Modell). Die Einträge erscheinen auch in `/api/tags` und `/v1/models`, und Requests können die ID nutzen (`strata/qwen-IQ2_XS`, beliebige Groß-/Kleinschreibung, `:tag` ignoriert) oder Stratas eigenen Served Name (`qwen3.8-flash-next-iq2_xs`).

Das Launch-Formular verbirgt die nur für llama.cpp geltenden Felder (GPU-Layer, MoE, Threads, parallel, KV-Typen, Flash Attention, Spec-Decoding, mmproj, DRY, Extra Args) und zeigt **Image Input** (no / GPU / CPU), **KV Cache** (Strata-Default int8, `int8`, `q4_0`, `k8v4`) und **Low-RAM Mode** (auto / on / off). Die API lehnt nur für llama.cpp geltende Felder ab, die für ein Strata-Modell gesetzt sind.

Das Dropdown **Inference Engine** bietet Strata für eine Datei an, die Strata ausführen kann (eine seiner Modelldateien oder ein Qwen3.6-35B-A3B-Fine-Tune, in der Bibliothek mit *Strata* markiert), auf einem Node, der Strata ausführen kann und dessen Image hat. Ohne ausgewähltes Modell ist es frei wählbar, und der **Models**-Button daneben öffnet den Katalog direkt zum Herunterladen. Strata ist ausgegraut, solange ein Modell ausgewählt ist, das es nicht ausführen kann - dieses Modell erneut anklicken, um die Auswahl aufzuheben (das Launch-Formular kehrt in seinen Zustand ohne Modell zurück), und die Option wird frei. Eine `.strata`-Datei von Inkling-2-Mini erscheint ebenfalls in der Bibliothek, und Strata ist ihre einzige Engine: Wird sie ausgewählt, ist Strata gesetzt und llama.cpp ausgegraut.

**Erststart.** Bei den Flash-Next-Familien lädt Strata ~58-111 GB herunter, bereitet seinen „Pack“ vor und holt seinen MTP-Layer, bevor der Server seinen Port öffnet ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) ist kleiner und überspringt den MTP-Layer); spätere Starts gehen direkt zum Laden über (1-3 Minuten). Die Instanzkarte zeigt *setting up → downloading (mit %) → preparing pack → loading*, geparst aus dem Container-Log, und der Logs-Button streamt das Log. Zwei Wege zum Herunterladen:

- **Strata herunterladen lassen** in sein `/data`-Volume (Standard).
- **Mit llamaMan vorab herunterladen** (Button im Strata-Abschnitt, oder `POST /api/engines/strata/download`): ein gewöhnlicher Eintrag im Downloads-Tab (Fortschritt, Pause/Fortsetzen, Retry, HF-Tokens, Speed-Limits), der die Shards aus der von Strata gepinnten Hugging-Face-Revision nach `MODELS_DIR/strata/<tag>/` holt. Nach Abschluss werden sie per Bind-Mount in den Container eingebunden, und Stratas Setup nutzt sie, statt herunterzuladen. Ein Launch wird abgelehnt, während dieser Download noch läuft. Der MTP-Layer (~5 GB) und der Pack werden beim Erststart weiterhin von Strata vorbereitet.

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B und Fine-Tunes

Qwen3.6-35B-A3B besitzt einen eigenen Engine-Pfad in Strata und ist eine einzelne GGUF-Datei, ohne Pack oder separaten MTP-Layer.

| Größe | Download | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Fine-Tunes funktionieren.** Jedes einzelne GGUF in der Modellbibliothek kann auf Strata ausgeführt werden, wenn sein Name auf eine dieser Größen endet und entweder sein Name `35B-A3B` enthält oder die Architektur der Datei `qwen35moe` ist. llamaMan mountet es unter dem publizierten Namen, und Strata warnt vor einem abweichenden Build, verweigert die Ausführung jedoch nicht. Clients sprechen es als `strata/qwen36-<size>`, als `qwen3.6-35b-a3b-<size>` oder über einen Queue-Gruppennamen an, nicht über den eigenen Namen des Fine-Tunes.

- **Parallele Anfragen.** Das Feld **Requests at Once** im Launch-Formular (`strata_parallel`, 1 bis 8, Standard 1) legt fest, wie viele Anfragen gleichzeitig verarbeitet werden, und Max Concurrent folgt diesem Wert. Jeder zusätzliche Slot entzieht den Experten bei 32K Kontext etwa 1.5 GB VRAM, und auf 12- oder 16-GB-Karten im Hybridmodus verlangsamen mehr Slots jede Anfrage. Eine Änderung erfordert kein erneutes Setup.
- **Kontext** ist auf 262144 Tokens begrenzt, die trainierte Länge des Modells.
- **Bilder sind vorerst aus.** Sein Bild-Encoder wird noch nicht heruntergeladen oder gemountet.
- **Eine GPU.** Strata nutzt auf diesem Pfad nur die erste GPU. KV Cache, Low-RAM-Modus und Layer Split greifen nicht und sind ausgeblendet.
- **Dateiewechsel erfordert erneutes Setup.** Zwei Dateien derselben Größe teilen sich eine Modell-ID, eine Run-Konfiguration und einen Tokenizer auf dem Volume. Das Starten einer anderen Datei führt das Setup aus und baut den Tokenizer neu auf; sie können nicht nebeneinander auf einem Node laufen.
- **Ältere Images.** Wenn die Engine des Images diese Familie nicht enthält, stoppt das Setup und die Instanzkarte fordert zur Aktualisierung des Images auf.

## Inkling-2-Mini

Strata führt Inkling-2-Mini von Thinking Machines (26.4B-A3.4B) mit einer eigenen Engine aus (`strata-inkling`, in `shapes/inkling2` des Images). Jede Größe ist eine Datei, die wie bei Qwen3.6-35B-A3B unter ihrem veröffentlichten Namen gemountet wird. llamaMan listet die Größen, die das `setup.py` des Images listet (`INKLING_FAMILIES`):

| Größen | Quelle | Download |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Stratas eigene `.strata`-Builds (`strata-engine/Inkling-2-Mini-Strata`), mit eingebautem DSpark-Drafter | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Unsloths GGUFs (`unsloth/Inkling-2-Mini-GGUF`, auf dem Commit, den Strata pinnt) | 7.8-22.9 GB |

Eine Größe im **Models**-Katalog herunterladen und dann aus der Modellbibliothek starten. Die `.strata`-Dateien erscheinen dort mit einem *STRATA*-Badge und laufen nur auf Strata. Clients sprechen es als `strata/inkling-2-mini-<size>` oder `inkling-2-mini-<size>` an.

- **Anfragen auf einmal:** 1 bis 64. Das Setup platziert die Experts mit Platz für so viele Slots, eine Änderung führt das Setup also erneut aus.
- **Kontext:** bis zu 1M Tokens (Menü des Setups: 8K-256K).
- **Bilder:** Das Setup lädt den Reader `Inkling-2-Mini-Vision.strata` (0.64 GB) beim ersten Mal mit aktivierten Bildern ins Daten-Volume. Unsloths `mmproj`-Dateien sind llama.cpp-Projektoren, die Stratas Engine nicht lesen kann.
- **Drafting ist bei den GGUF-Größen aus.** llamaMan lädt nur die Modelldatei herunter, und das Setup draftet nur, wenn eine DSpark-Drafter-Datei daneben liegt. Die `.strata`-Builds tragen ihren Drafter in der Datei.
- KV Cache, Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

## Qwen4-35B-A3B

Strata führt Qwens Qwen4-35B-A3B auf einer eigenen Engine aus (`strata-q4-lite`, ab Strata 0.2.26). llamaMan listet die Builds, die die `setup.py` des Images listet (`QWEN4_FAMILIES`):

| Build | Für | Download | RAM |
|---|---|---|---|
| `Compact` | eine 12-16-GB-Karte | 23.5 GB | 24 GB |
| `Balanced` | eine 24-GB-Karte | 34.7 GB | 35 GB |
| `Ultra` | eine Karte ab 32 GB | 40.1 GB | 40 GB |

Jeder Build ist eine `.strata`-Datei, und das Setup liest auch die Dateien daneben: die PLE-Tabelle (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11,5 GB), den MTP-Sidecar, die Loop-Datei und den Tokenizer. Der Download eines Builds aus dem **Models**-Katalog holt sie alle als einen Download nach `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` (die Downloadgrößen oben enthalten sie), und llamaMan mountet diesen Ordner. Die PLE-Tabelle erscheint nicht in der Modellbibliothek. Eine Build-Datei, deren Ordner eine davon fehlt, wird beim Launch abgelehnt. Clients sprechen es als `strata/qwen4-35b-a3b-<build>` oder `qwen4-35b-a3b-<build>` an.

- **KV Cache** (`strata_kv`): int8 (Standard), k8v4 (etwa 23% kleiner) oder q4_0 (etwa 45% kleiner). Ein kleineres Format verkleinert auch jede Unterhaltung im Conversation Cache, bei etwas weniger genauen Antworten.
- **Drafting** (`strata_mtp`): auto (die Engine entscheidet nach der Karte), on oder off.
- **Loop** (`strata_loop`): standardmäßig aus. Das Modell durchläuft jedes Wort zweimal: langsamer, aber bessere Antworten mit viel weniger Nachdenken. MTP ist aus, solange Loop an ist.
- Eine Änderung einer dieser drei Einstellungen führt das Setup erneut aus. Jede hat außerdem **Image default**, den Standard im Formular: llamaMan übergibt kein Flag, und das Setup des Images wählt (die hier genannten Standards).
- **Thinking** (`thinking_override`, llamaMans Einstellung für jedes Modell) bietet die Stufen dieses Modells: off / low / high / x-high. Eine Änderung gilt ab dem nächsten Request, ohne Setup. Ein von einer älteren Version gespeicherter Thinking Effort (`strata_effort`) bleibt als Thinking-Stufe erhalten.
- **Ein Request gleichzeitig.** **Kontext:** bis 512K Token.
- **Bilder sind aus.** Die Engine liest mit den `.strata`-Builds noch keine Bilder.
- **Unsloths GGUF-Builds** (`UD-Q4_K_XL` 36,2 GB, `UD-IQ4_XS` 32,0 GB, `UD-IQ3_XXS` 28,7 GB, jeweils beide Shards) lassen sich aus dem Katalog herunterladen oder aus der Bibliothek starten. Beim ersten Launch bereitet das Setup sie für die Engine vor und schreibt etwa 20-27 GB (eine Trunk-Ansicht, ein Pack und den MTP-Drafter, den es aus Qwens Repo holt) nach `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, sodass spätere Launches sie wiederverwenden. Eigene Dateien werden nur geprüft, nie verändert. Kontext bis 1M Token; kein Loop (seine Datei ist nicht in Unsloths Repo).
- **Builds aus anderen Repos** (23, von 23,1 bis 60,0 GB): ISTA-DASLabs GSQ-RCO-Dateien (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), die abliterated-Versionen von `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` und `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, ukisais Swift-Versionen (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) und AtomicChats Uncensored-Versionen (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). Ein Download holt die erste Datei des Builds aus seinem Repo, auf dem Commit, den Strata festlegt, und seine Worttabelle aus Unsloths Repo. Die Tabelle wird neben der ersten Datei als `<file>-00002-of-00002.gguf` gespeichert, die Bibliothek zeigt also ein Modell, und llamaMan bindet sie für das Setup unter dem eigenen Namen der Tabelle ein. Jeder Build behält seine eigene Kopie der Tabelle (11,5 bis 21,8 GB). Das Setup bereitet sie vor wie die von Unsloth.
- **Noch nicht gelistet:** die Q8_0-PLE-Tabelle. Das llamaMan-Log nennt die Familien, die ein Image listet und llamaMan nicht unterstützt.
- Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash und Ling-3.2-Air

Strata führt Tencents Hy4.1-Flash und inclusionAIs Ling-3.2-Air (104B-A7.4B) auf eigenen Engines aus. llamaMan listet die Builds, die die `setup.py` des Images listet (`HY4_FAMILIES`, `LING32_FAMILIES`):

| Modell | Build | Download |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172,8 bis 197,1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127,8 bis 170,0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93,6 bis 124,3 GB |
| Ling-3.2-Air | `SQ-96` | 88,7 GB |

Jede Familie hält ihre Builds in einem Ordner, `MODELS_DIR/strata/hy4-flash/` bzw. `MODELS_DIR/strata/ling-3.2-air/`, und llamaMan mountet diesen Ordner. Clients sprechen sie als `strata/hy4-flash-<build>` und `strata/ling-3.2-air-SQ-96` an.

- **Hy4.1-Flash** (Strata 0.2.44 und neuer): Ein Download pro Build holt jede seiner Dateien aus ihrem eigenen Repo: die Modelldatei (bei den Builds von AngelSlim und Xylolabs in zwei Teilen) aus `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` oder `Xylolabs/Hy4.1-flash-GGUF`, den DFly2.1-Drafter aus `strata-engine/Hy4.1-Flash-Strata` (den eines GSQ-RCO-Builds aus dem Repo von ISTA-DASLab) und den Bildleser aus dem Repo von ISTA-DASLab. Ein GSQ-RCO-Build liest beim Antworten zusätzlich die 126,7 GB große Engram-Datei (`Hy4.1-flash-Engram-BF16.gguf`) von der SSD; die GSQ-RCO-Builds teilen sie, ein späterer behält sie also. Die Builds von AngelSlim haben denselben zweiten Teil (63,4 GB), die von Xylolabs ebenso (35,6 GB), trotzdem lädt jeder Build seine eigene Kopie: Setup liest aus dem Ordner nur die eigenen Dateien des Builds. Kontext bis 1M Token. Bilder funktionieren (`strata_vision`). **Drafting** (`strata_mtp`): auto oder off.
- **Die Builds von Hy4.0** (`SQ-64`, `SQ-96`, `SQ-128`, `.strata`-Dateien) sind jetzt die `legacy_models` der Tabelle. Setup führt sie weiter aus, daher bleibt ein Build, den ein Node schon hat, gelistet, mit seiner Engram-Datei (`Hy4-Flash-Engram-Q8.strata`); zum Download werden sie nicht mehr angeboten. Kontext bis 128K Token; Bilder aus.
- Die Modelldatei von **Ling-3.2-Air** liegt auf Hugging Face in zwei Teilen. Der Download holt einen Teil nach dem anderen, hängt ihn an die Datei an und löscht ihn, sodass die Platte in der Spitze etwa 130 GB braucht. Der MTP-Sidecar und die Vision-Datei kommen mit. Kontext bis 256K Token; Bilder funktionieren (`strata_vision`).
  - **Thinking** (`strata_thinking`): standardmäßig aus. Ein Request kann trotzdem das Gegenteil anfordern.
  - **Drafting** (`strata_mtp`): auto (die Engine entscheidet), on oder off.
  - **Memory Tier** (`strata_tier`): auto, A (alles im Videospeicher, eine Karte mit etwa 88 GB), B (die heißen Experten im Videospeicher, der Rest im RAM) oder C (ein Teil im RAM, der Rest von der SSD gelesen, langsam).
  - Eine Änderung einer dieser drei Einstellungen führt das Setup erneut aus. Jede hat außerdem **Image default**, den Standard im Formular: llamaMan übergibt kein Flag, und das Setup des Images wählt (die hier genannten Standards).
- **Ein Request gleichzeitig.** Die Engram-, MTP- und Vision-Dateien erscheinen nicht in der Modellbibliothek, und ein Build, dessen Ordner eine davon fehlt, wird beim Launch abgelehnt.
- KV Cache, Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata führt Metas Muse-Glimmer 1.5 30B aus, ein dichtes Modell, das auch Bilder liest, mit einer eigenen Engine (`strata-glimmer`, ab Strata 0.2.44). llamaMan listet jeden Build, den `setup.py` des Images listet (`GLIMMER_FAMILIES`), die erweiterten eingeschlossen. Jeder Build ist ein GGUF aus einem dieser Repos, auf dem Commit, den Strata festlegt:

| Builds | Repo |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | Kujirachans CHiPS-Abliterated-Repos |

- **Ein Download pro Build** holt die Modelldatei, den DFlash-2-Drafter (etwa 1,6 GB) und den Bildleser (etwa 2 GB), jede aus ihrem eigenen Repo (der Drafter eines Unsloth-Builds kommt aus dem Repo von ISTA-DASLab). Mit allen dreien ist ein Build etwa 14 bis 59 GB groß.
- Alle Builds liegen in `MODELS_DIR/strata/glimmer/`, das llamaMan einbindet; ein zweiter Build behält den Drafter und den Bildleser, die schon da sind. Clients sprechen sie als `strata/glimmer-<build>` an.
- Kontext bis 1M Tokens. Bilder funktionieren (`strata_vision`).
- **Requests at Once** (`strata_parallel`): 1 bis 64. Setup plant den Speicher dafür, eine neue Zahl führt Setup also erneut aus.
- **Drafting** (`strata_mtp`): auto (die Engine entscheidet), on oder off.
- **Thinking** bietet Glimmers Stufen: low, medium, high und xhigh (Stratas Standard). Ein off gibt es nicht: Strata nimmt es als low.
- KV Cache, Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata führt Mistral AIs NemoChonk-Nano-95B-A7B (Mistral 5 Nano) aus, das auch Bilder liest, mit einer eigenen Engine (`strata-nemochonk`, ab Strata 0.2.44). llamaMan listet die Builds, die `setup.py` des Images listet (`NEMOCHONK_FAMILIES`):

| Builds | Repo | Download |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31,0 bis 42,8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53,6 GB, 41,0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53,6 GB, 41,0 GB |

- **Ein Download pro Build** holt die Modelldatei aus ihrem Repo und aus `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` den Bildleser (etwa 1,7 GB), den DMTP5-Drafter (etwa 1,1 GB) und die Tokenizer-Dateien, die wie im Repo in `tokenizer/` im Ordner landen. Das Repo eines CHiPS-Builds hält seine Datei unter dem Namen des offiziellen Builds; llamaMan speichert sie unter ihrem eigenen Namen, sie ersetzt also nie den offiziellen Build.
- Alle Builds liegen in `MODELS_DIR/strata/nemochonk/`, das llamaMan einbindet; ein zweiter Build behält die Dateien, die schon da sind. Clients sprechen sie als `strata/nemochonk-<build>` an.
- Dem offiziellen Repo wird auf `main` gefolgt; die GSQ-RCO- und CHiPS-Repos stehen auf den Commits, die Strata festlegt.
- Kontext bis 1M Tokens. Bilder funktionieren (`strata_vision`). Eine Anfrage auf einmal.
- **Drafting** (`strata_mtp`): auto (die Engine entscheidet), on oder off.
- **Thinking** bietet low, high und xhigh; Strata liest xhigh als NemoChonks max.
- Die Community-GGUFs, die die Tabelle auch listet, werden nicht angeboten.
- KV Cache, Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata führt DeepSeek-V4.1-Flash-1214 aus, das auch Bilder liest, mit einer eigenen Engine (`strata-dsv41`, ab Strata 0.2.44). llamaMan listet die Builds, die `setup.py` des Images listet (`DSV41_FAMILIES`):

| Builds | Repo | Download |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223,5 bis 258,4 GB mit dem IQ4_NL-Engram |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315,9 bis 350,9 GB mit dem MXFP8-Engram |

- **Ein Download pro Build** holt seine fünf Teile, den DSpark-3-Drafter (etwa 8,5 GB) und den Bildleser aus `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, dazu die Engram-Tabelle in dem Format, das neben dem Download-Button gewählt wird: IQ4_NL (ein GGUF von etwa 111 GB, die Vorgabe) oder MXFP8 (die letzten zwei Safetensors von `deepseek-ai/DeepSeek-V4.1-Flash-1214`, etwa 203 GB). Setup nimmt das, was im Ordner liegt; eines davon genügt zum Starten.
- Alle Builds liegen in `MODELS_DIR/strata/deepseek41/`, das llamaMan einbindet; ein zweiter Build behält die Dateien, die schon da sind, auch das Engram. Clients sprechen sie als `strata/deepseek41-<build>` an; Strata stellt sie als `deepseek-v4.1-flash-<build>` bereit.
- Beiden Repos wird auf `main` gefolgt.
- Kontext bis 1M Tokens. Bilder funktionieren (`strata_vision`). Bis zu 8 Anfragen auf einmal (`strata_parallel`); Setup plant seinen Speicher dafür, eine neue Anzahl richtet also neu ein.
- **Drafting** (`strata_mtp`): auto (die Engine entscheidet) oder off.
- **Thinking** bietet low, medium, high und xhigh; Strata liest xhigh als DeepSeeks max.
- KV Cache, Low-RAM Mode, Layer Split und Skip Rarely Used Experts gelten nicht und sind ausgeblendet.

<a id="limits-and-behaviour"></a>
## Grenzen und Verhalten

- **Nur ein Request gleichzeitig** (außer bei [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) und [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent ist auf 1 erzwungen; weitere Requests warten in llamaMans Gate (Max Queue Depth, dann 429).
- **RAM.** Strata lädt 32-62 GB in den RAM (`--ulimit memlock=-1` wird immer gesetzt). Ein **System Memory Limit** erzwingt Low-RAM-Modus (das Setup von 0.2.x sieht das Container-Limit, ältere Images lesen nur den RAM des Hosts); das UI warnt unterhalb von ~64 GB. Ab 0.2.17 lässt das Setup beim RAM-Budget von Unsloth UD-Q4_K_XL / UD-IQ4_XS 17 GB frei statt 24, und llamaMan verschiebt unter 0.2.16 eingerichtete Budgets beim nächsten Start einmalig auf die neue Regel.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) ist ab Strata 0.2.17 standardmäßig aus. Ein gewählter Rang (7 ist Stratas „On“) dekodiert schneller, aber die Antworten weichen leicht vom vollen Modell ab. Der Wert wird bei jedem Start in die Run-Config des Modells geschrieben, eine Änderung braucht also kein neues Setup. Für Qwen3.6-35B-A3B nicht angeboten.
- **Conversation Cache** (`--conversation-cache-mib`) und **Conversations Kept** (`--conversation-cache-slots`). Kommt zwischen zwei Zügen eines Gesprächs eine andere Anfrage, legt Strata das Gespräch im RAM beiseite, damit der nächste Zug dort weitermacht, statt den ganzen Prompt neu zu lesen. Strata bemisst diesen RAM selbst (40 % dessen, was nach dem Laden frei ist, höchstens 8 GB), und ein Gespräch, das nicht hineinpasst, wird verworfen: Ein Qwen4-35B-A3B-Gespräch mit 54K Tokens braucht etwa 1,1 GB. Leer lässt Strata entscheiden (4 Gespräche); ein Conversation Cache von 0 schaltet ihn ab. Beide werden bei jedem Start in die `user_args` der Run-Config geschrieben, eine Änderung braucht also kein Setup. Eine Engine ohne die Option startet ohne sie, und das Startlog sagt es.
- **Coder neu gepinnt (0.2.17).** Strata pinnt jetzt einen neuen IQ1_M-Shard 1 für das Coder-Modell, gleich groß wie der alte. Ein früher von llamaMan geladener Coder läuft weiter, aber Setup meldet ihn als „not the published file“ und nutzt die alten Gewichte. Für den neuen Build den Ordner des Modells unter `MODELS_DIR/strata/` löschen, neu herunterladen und neu starten.
- **Einstellungen sind in Stratas Setup eingebrannt.** Context / Image Input / KV / Low-RAM / GPU-Pinning werden pro Modell auf dem Data-Volume aufgezeichnet. llamaMan merkt sich die Einstellungen, mit denen jedes Modell zuletzt healthy wurde, und übergibt `REINSTALL=1` nur, wenn sie sich ändern (die Dateien werden wiederverwendet).
- **Idle-Timeout** funktioniert (Sleep stoppt den Container; der nächste Request weckt ihn), aber ein Cold Start dauert Minuten, und der weckende Request wartet darauf (**Strata load timeout**, Settings → Node & limits).
- **Eine Instanz pro Strata-Modell pro Node** (Instanzen eines Modells teilen sich dessen Setup auf dem Volume).
- **Nur NVIDIA oder AMD (ROCm).** Die Option ist auf Intel- / Vulkan- / CPU-Nodes und wenn **Strata engine** (Settings → Node & limits) aus ist nicht verfügbar, mit Begründung. In einem Cluster meldet jeder Node seine Engines, daher bieten nur fähige Nodes Strata-Modelle an.
- Bare-Metal-llamaMan erreicht Strata auf demselben Weg wie llama-server (publizierter Port auf `LLAMA_HOST_ADDR`).

---

<a id="design-notes-and-verification"></a>
# Design-Notizen und Verifikation

Diese Seite beschreibt, wie die Integration funktioniert, wovon sie upstream abhängt, ihre Grenzen, und wie man sie auf einem echten NVIDIA-Host
verifiziert.

Upstream-Referenzen zeigen auf Strata-Commit `99f3dbd` (2026-10-03).

## Wie es sich einfügt

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- Die Engine einer Instanz ist `config["engine"]`. Ein fehlender Wert bedeutet llama.cpp, daher bleibt jede bestehende
  Instanz-Zeile, jedes Preset und jedes Container-Label bedeutungsgleich. llama.cpp-Konfigurationen werden niemals mit dem
  Schlüssel gestempelt, weil das das `llamaman.config`-Label des Containers ändern würde.
  `tests/fixtures/llamacpp_container_spec.json` enthält die `containers.run`-Kwargs vor dem Refactoring für 9 Konfigurationen × 5 GPU-Hersteller, und `tests/test_engines.py`
  stellt sicher, dass sie unverändert sind.
- Keine Speicher-Migration nötig. Presets und Instanzen sind in beiden Backends JSON-Blobs (`presets.json` /
  `state.json`, und die MariaDB-`data`-TEXT-Spalten), daher sind `engine` und `strata_*` additive Schlüssel.
- Jedes Strata-Modell ist ein virtueller Eintrag, `/strata/<family>-<SIZE>` (ID `strata/<family>-<SIZE>`), und ist seine
  eigene Instanz und sein eigener Container. Modellwechsel, Eviction, Sleep und Wake funktionieren wie bei GGUF-Dateien.
- `_run_container` nimmt den `container_spec()` der Engine und ergänzt die GPU-Geräte, die die Engine anfordert. Ein
  Strata-Container bekommt:

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images) (sonst das gebaute, dann ein gezogenes Strata-Image) |
  | command | keine (der Entrypoint liest nur Umgebungsvariablen) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (Flash-Next-Familien; als `STRATA_ROUTE_TAIL_SKIP` in das `env` der Run-Config geschrieben), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept; von `CONV_CACHE_SCRIPT` in die `user_args` der Run-Config geschrieben), `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`? (nur Familien mit eigenem Pfad; Anfragen auf einmal; das Setup von Inkling-2-Mini erhält es zusätzlich als `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`, auf AMD `/dev/kfd` + `/dev/dri`, die render/video-GIDs des Hosts und `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)) |
  | mounts | Data-Volume → `/data`; Logs; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>` (`<family>-<SIZE>` bei nicht-qwen; setup.py's groß-/kleinschreibungs-sensitiver Shard-Ordner) (rw), wenn llamaMan vollständige Shards besitzt, und ebenso ein Einzeldatei-Modell aus der Bibliothek, unabhängig von seinem Namen |
  | mem_limit | aus System Memory Limit (erzwingt `LOW_RAM=on`) |
  | network / ports / labels | wie bei llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

## Antworten auf die offenen Fragen

1. **Bereitschaft.** `/health` antwortet `{"status": "ok", ..., "service": "strata"}` vor dem API-Key-Gate
   (`serve/server.py:2172`). Der HTTP-Port öffnet erst, nachdem das Modell geladen ist: `serve()` läuft bei
   `server.py:3008`, nachdem die Engine bei `:2925` startet. Während Strata herunterlädt oder lädt, werden Verbindungen
   abgelehnt, daher braucht llamaMans bestehender Health-Check (`status == "ok"`) keinen Sonderfall. `/v1/models` liefert
   im Lazy-Modus eine leere Liste, solange das Modell nicht geladen ist (`server.py:2190`), taugt also nicht als
   Bereitschaftssignal. `/v1/status` braucht den API-Key, wenn einer gesetzt ist.
2. **Einstellungen.** Alles wird als Umgebungsvariable übergeben, die `docker-entrypoint.sh` liest: `HOST`, `PORT`, `API_KEY`,
   `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION` (`:14-24`). Kommandoargumente werden ignoriert,
   weil der Entrypoint `$@` neu aufbaut (`:42`, `:65`). GPU-Pinning nutzt Container-Nummerierung: Das NVIDIA-Runtime (bzw. `ROCR_VISIBLE_DEVICES` auf AMD)
   nummeriert die von llamaMan angebundenen Host-GPUs um, daher wird Host `1,3` zu `GPUS=0,1`. llamaMan setzt `API_KEY`
   nicht, was zu seiner Arbeitsweise bei llama-server passt (kein Key); sein eigener Proxy und seine Auth sitzen davor.
3. **GGUFs auf der Festplatte wiederverwenden.** `setup.py` hat `--gguf-dir` (`setup.py:2954`), aber der Entrypoint
   reicht es nie weiter. Setup akzeptiert jedoch vollständige Shards, die bereits unter `/data/models/<fam tag><SIZE>/<original name>` liegen (z. B. `IQ3_S`, `coder-IQ1_M`; groß-/kleinschreibungs-sensitiv): es prüft jedes
   gegen sein eigenes Tensor-Verzeichnis und markiert es als fertig (`setup.py:3389-3405`, „#173“). llamaMan bind-mountet
   daher seine Kopie dorthin (read-write, für die `.done`-Markierungen), und erst nachdem sein eigener Download dieser
   Shards abgeschlossen ist. Die Shards werden von den Hugging-Face-Revisionen geholt, die Strata pinnt (`setup.py:65-70`,
   gespiegelt in `core/engines/strata.py`). Der MTP-Layer (~5 GB) und der Pack werden weiterhin im Container vorbereitet.
4. **Memory-Limit / memlock.** Das Setup von 0.2.x nimmt den kleineren Wert aus `/proc/meminfo` und dem cgroup-Limit des Containers
   (`setup.py` `ram_gb`). Ältere Images lesen nur `/proc/meminfo`, also den Host-Gesamt-RAM, daher muss dort ein gedeckelter
   Container um `LOW_RAM=on` bitten (Dockerfile-Kommentar bei `:31`, `docs/INSTALL.md:116-118`). Ohne es wählt Setup den
   In-RAM-Modus, und der Container wird wahrscheinlich OOM-gekillt. llamaMan erzwingt `LOW_RAM=on`, wann immer ein
   Memory-Limit gesetzt ist, und das UI warnt unter 64 GB. `memlock=-1` ist wichtig, weil die Engine einen Teil ihrer Arena
   für GPU-DMA seitenfixiert, und Experten, die sie nicht pinnen kann, über langsamere Host-Kopien laufen
   (`src/prefill/prefill.cpp:110`, `:207-214`). Aus dem Quellcode sieht ein fehlendes memlock-Limit wie eine Verlangsamung
   aus, nicht wie ein Fehler, aber **das konnte ich ohne GPU nicht verifizieren**. llamaMan setzt es immer.

Ebenfalls aus dem Quellcode: auf dem Flash-Next-Pfad bedient Strata jeweils einen Request nach dem anderen (`server.py:1323`). Das Dockerfile setzt `STRATA_EXECV=1`,
daher ist der Server PID 1, und `docker stop` erreicht ihn. Ein mitten im Download gestoppter Container setzt beim nächsten
Start aus seinen `.part`-Dateien fort.

## Design-Entscheidungen

- **Nebenläufigkeit ist auf 1 erzwungen** (auf `strata_parallel` bei einer Familie mit eigenem Pfad) beim Launch, beim Preset-Merge, bei Live-Preset-Änderungen und in gespeicherten
  Presets. Das Gate erzwingt den Sidecar-Proxy, daher passiert Queueing in llamaMan (`RequestGate`), nicht in Strata.
- **`REINSTALL` per Fingerprint.** Context, Vision, KV, Low-RAM und GPU-Pinning werden in Stratas Konfiguration pro Modell
  auf dem Volume aufgezeichnet. `DATA_DIR/strata_setups.json` merkt sich die Einstellungen, mit denen jedes Modell zuletzt healthy wurde,
  mit Data-Volume und Setup-Tag als Schlüssel, und `REINSTALL=1` wird nur gesendet, wenn sie abweichen. Ein unbekannter Fingerprint
  (Erststart über llamaMan, oder ein von Hand eingerichtetes Volume) installiert ebenfalls neu. Das kostet einen Setup-Durchgang, der die Dateien wiederverwendet.
  Der Fingerprint einer Familie mit eigenem Pfad enthält außerdem Pfad, Größe und Änderungszeitpunkt der Quelldatei, und ihr Setup baut den
  Tokenizer neu auf, sodass ein anderer Fine-Tune derselben Größe nicht mit dem des vorherigen bedient wird.
- **Inkling-2-Mini hält zusätzlich `strata_parallel` im Fingerprint**, weil sein Setup die Experts mit Platz für jeden Slot platziert.
- **Eine laufende Instanz pro Strata-Modell pro Node.** Zwei Instanzen eines Modells würden Setup über denselben Dateien ausführen.
- **Ein Launch wird abgelehnt, während llamaMan das Modell noch herunterlädt**, damit der Container es nicht ein zweites
  Mal in sein Volume herunterlädt.
- **Vorab heruntergeladene Shards überspringen die Update-Check-Herkunft.** Eine gepinnte Datei darf nicht auf das `main` des Repositories „aktualisiert“ werden.
- **Virtuelle Modelle werden nur aufgelistet, wo sie laufen können** (**Strata engine**, Settings → Node & limits plus NVIDIA- oder ROCm-GPU): in `/api/models`,
  `/api/tags`, `/v1/models` und der Namensauflösung. Update-Scans und der Cluster-Modell-Snapshot bleiben dateienbasiert. Peers
  erfahren Engine-Verfügbarkeit aus `snapshot.system.engines` (verschachtelt unter `system`, damit ältere Peers es ignorieren).
- **Ladestufe** kommt aus den letzten 64 KB des Container-Logs: Setups `=== Step N ===`-Header, die `\r`-Fortschrittszeile
  des Downloads und das „loading the model“ des Servers. Sie ist best-effort; schlägt sie fehl, wird einfach keine Stufenzeile angezeigt.
- **vLLM (#53)** wäre eine weitere `Engine`: eigenes Image, Kommando, Port (`internal_port`), Health-Semantik und
  Launch-Felder. Die Stellen, die davon ausgehen, dass beide Engines Port 8080 nutzen (die `resolve_llama_endpoint`-Aufrufer),
  sind die, die man dann parametrisieren müsste.

## Ohne GPU nicht verifiziert

- Ein echter Strata-Launch, Erststart-Download, Pack-Build, Laden und Chat. Alles oben wurde gegen den Upstream-Quellcode
  und mit Unit-Tests geprüft, die Docker mocken; kein Strata-Container ist gelaufen.
- Das exakte Log-Format bei einem echten Erststart. Der Stufen-Parser folgt `setup.py`'s `step()`- / `download()`-Ausgabe
  und den Startup-Ausgaben des Servers.
- Verhalten ohne `memlock=-1`, und der tatsächlich genutzte RAM unter `LOW_RAM=on` mit Container-Limit.
- Verschachtelter Bind-Mount (`/data/models/<tag>` über einem benannten Volume unter `/data`) auf den verwendeten
  Docker-Versionen. Docker unterstützt verschachtelte Mounts, aber das wurde hier nicht ausgeführt.

## Bekannte Einschränkungen

- AMD: Das Image wird von Hand gewählt (noch keine Erkennung der gfx-Architektur), nichts prüft vor dem Setup, ob es zur Karte passt, und eine Run-Config, die ein Image einer anderen Variante auf einem geteilten Daten-Volume erstellt hat, wird nicht erkannt.
- Der Vision-Encoder (mmproj) wird immer von Strata selbst heruntergeladen, in das Volume.
- Stratas eigenes Web-UI (`/`, `/settings`, `/load`, `/unload`) ist über den Instanz-Port erreichbar, aber llamaMan
  nutzt und verwaltet es nicht. Dessen Idle-Unload-Funktion ist ungenutzt; llamaMans Sleep stoppt stattdessen den Container.
- Eine Änderung an einer im Setup aufgezeichneten Einstellung führt Stratas Setup-Durchgang beim nächsten Start erneut aus (die Dateien werden wiederverwendet).
- Ein Erststart kann länger dauern als das eigene Timeout eines HTTP-Clients (Open WebUI und andere). llamaMan wartet weiter
  bis zu **Strata load timeout** (Settings → Node & limits), aber der Client gibt vielleicht zuerst auf. Vorab herunterladen, oder einmal aus dem UI starten, bevor Sie es Clients bereitstellen.
- Der Katalog (Familien, Größen, gepinnte Revisionen, Dateinamen) ist ein Spiegel von Stratas `setup.py`. Eine neue
  Upstream-Familie oder -Größe braucht einen passenden Edit in `core/engines/strata.py`.

## Checkliste zur manuellen Verifikation (NVIDIA-Host)

Voraussetzungen: ein NVIDIA-Treiber 580+, ein funktionierendes `docker run --gpus all`, empfohlene 64 GB RAM und etwa 150 GB
freier Festplattenspeicher.

1. **Build:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Optional
   `--build-arg CUDA_ARCHITECTURES=<your arch>` ergänzen. Oder, nach Schritt 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** Es baut nur für die GPU-Generationen dieses Nodes.
2. **Aktivieren:** **Strata engine** unter **Settings → Node & limits** einschalten (kein Neustart nötig).
   - `GET /api/engines` zeigt strata `available: true`, mit seinen Modellen (12 in der eingebauten Liste).
   - Settings → Docker Images → *Manage Strata images* zeigt `strata:latest` als **local**.
3. **Gating:** Auf einem Node ohne NVIDIA- und ohne ROCm-GPU (oder mit **GPU type** `intel` / `vulkan` (Settings → Node & limits)) werden
   Strata-Modelle nicht gelistet, und `POST /api/instances` für `/strata/qwen-IQ2_XS` liefert 400 mit der Begründung.
4. **Aus dem UI starten:** `strata/qwen-IQ2_XS` auswählen.
   - Die nur für llama.cpp geltenden Felder sind verborgen, der Strata-Abschnitt wird angezeigt, und Max Concurrent ist auf 1 fixiert.
   - Ein 32g-Memory-Limit setzen und prüfen, dass die Warnung unter 64 GB erscheint; wieder löschen.
   - Launch.
5. **Erstlauf (Container-Download):**
   - Die Instanzkarte zeigt *setting up → downloading NN% → preparing pack → loading*.
   - Der Logs-Button streamt Stratas Setup-Ausgabe.
   - Die Karte wird **healthy**, und `docker inspect` zeigt `Ulimits: memlock -1`, die Umgebungsvariablen und das `/data`-
     Volume.
6. **Chat:**
   - Über den Ollama-Proxy: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Über `/v1/chat/completions` auf `:42069`, und direkt auf dem Instanz-Port.
   - Auch `model: "qwen3.8-flash-next-iq2_xs"` probieren.
   - Zwei Requests gleichzeitig senden: der zweite steht in der Warteschlange (die Karte zeigt 1/1 aktiv · 1 queued).
7. **Idle-Sleep und Wake:**
   - Idle Timeout auf 1 Minute setzen (die Cold-Start-Warnung erscheint). Nach einer Minute ist die Instanz **sleeping**, und ihr
     Container ist weg.
   - Der nächste Request weckt sie (Minuten) und wird beantwortet.
   - Kein Setup-Durchgang im Log (keine `=== Step`-Zeilen; `REINSTALL` fehlt in `docker inspect`).
8. **Einstellungsänderung:**
   - Den Context auf 65536 ändern und neu starten.
   - `docker inspect` zeigt `REINSTALL=1`, und das Log zeigt einen Setup-Durchgang ohne Download.
   - Beim nächsten Neustart fehlt `REINSTALL` wieder.
9. **Vorab-Download-Pfad:**
   - Ein anderes Modell wählen (z. B. `strata/qwen-Q2_0`) und *Pre-download with llamaMan* klicken.
   - Der Downloads-Tab zeigt den Download der gepinnten Revision.
   - Das Starten während des Downloads wird abgelehnt.
   - Nach Abschluss launchen: `docker inspect` zeigt `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`, und das
     Log zeigt keinen Shard-Download (nur der MTP-Layer und der Pack).
10. **Stop / Remove:** Instanz stoppen. Der Container wird entfernt, und Remove räumt die Karte.
11. **llamaMan mit laufender Strata-Instanz neu starten:**
    - Sie wird wieder angebunden (State-Restore), oder adoptiert, falls der State verloren war: sie aus `state.json` löschen und neu starten.
    - Die Karte zeigt das Strata-Badge und `strata/qwen-IQ2_XS`.
    - Requests funktionieren weiterhin.
12. **Bare-Metal-Modus:**
    - llamaMan mit `python app.py` (`LLAMAMAN_IN_DOCKER=false`) laufen lassen und 4-6 wiederholen.
    - llamaMan erreicht den publizierten Port auf `LLAMA_HOST_ADDR`.
13. **Cluster:**
    - Einen Peer hinzufügen, der Strata nicht ausführen kann (keine NVIDIA- oder ROCm-GPU). Strata-Modelle erscheinen
      für den fähigen Node nur, wenn er der Target-Node ist.
    - Das Starten auf dem fähigen Peer aus dem UI des anderen Nodes funktioniert.
14. **llama.cpp unberührt:** Ein GGUF-Modell wie bisher starten.
    - Die Kommandozeile (`docker inspect` Args) stimmt mit einer vor dem Upgrade überein.
    - Vor dem Upgrade gespeicherte Presets laden und starten unverändert.
