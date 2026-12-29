# Parole en texte (whisper.cpp)

> **Remarque :** ceci est une traduction et peut être en retard sur la [version anglaise](../en/WHISPER.md), qui fait foi.

*(tout nœud, GPU ou CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) transforme la parole en texte. llamaMan lance son `whisper-server` comme conteneur frère, un modèle par instance, comme pour llama.cpp, et le sert sur l'API des modèles sous la forme des endpoints de transcription et de traduction d'OpenAI. Rien à activer : chaque nœud a le moteur.

<a id="contents"></a>
## Sommaire

- [Premiers pas](#getting-started) · [Images](#images) · [API](#api) · [Journal des requêtes](#request-log) · [Limites et comportement](#limits-and-behaviour)

<a id="getting-started"></a>
## Premiers pas

**1. Obtenir un modèle.** Dans le lanceur, sans modèle choisi, choisissez **whisper.cpp** sous **Inference Engine** et cliquez sur **Models**. La liste contient les modèles multilingues de whisper.cpp, issus de `ggerganov/whisper.cpp`, chacun en taille complète et quantifié :

| Modèle | Complet | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** lance un téléchargement ordinaire et ouvre la page **Models**, où il apparaît sous **Downloads**. Une fois terminé, la liste indique **downloaded**. Tout autre fichier de modèle whisper.cpp (`ggml-*.bin`) fonctionne aussi : placez-le dans le répertoire des modèles, ou téléchargez-le sous **Models → Download**. llamaMan distingue un modèle whisper des autres fichiers `.bin` par son en-tête. La bibliothèque l'affiche avec le moteur **whisper.cpp** et **Speech to text**.

**2. Le lancer.** Choisissez le modèle dans la bibliothèque. Le moteur est déjà whisper.cpp, et le formulaire n'affiche que ce qu'utilise whisper-server :

| Réglage | Défaut | Flag | Notes |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | La langue parlée, parmi celles que connaît whisper.cpp. Une requête peut envoyer son propre `language` |
| **Threads** | la moitié des cœurs du nœud | `-t` | Un nombre entier. Vide ou `0` utilise la moitié des cœurs que llamaMan peut utiliser |
| **CPU only** | désactivé | `--no-gpu` | Lance l'image CPU sans GPU attaché. Un nœud sans GPU tourne toujours sur le CPU |
| **Max Concurrent** | `1`, fixe | | whisper-server traite une requête à la fois. Les autres attendent dans llamaMan, jusqu'à **Max Queue Depth** |

Le formulaire garde aussi l'image Docker, GPU Devices, la limite mémoire, l'idle timeout, le partage de file, le redémarrage automatique et **Exclude from Max Models**. Il masque les champs de llama.cpp (Context Size, couches GPU, sampling, Thinking, limites de tokens, Anti-Loop, entrée image & PDF, Extra Args), et l'API refuse les champs propres à llama.cpp pour un modèle whisper.cpp.

**3. Envoyer de l'audio.** Utilisez comme modèle le nom que liste `/v1/models` : le nom du fichier sans `.bin`, par ex. `ggml-base`, ou son **Display Name**. La première requête démarre le modèle, comme pour un modèle de chat.

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

Le client OpenAI fonctionne tel quel :

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

Le lien de la carte de l'instance ouvre la page d'envoi propre à whisper-server.

<a id="images"></a>
## Images

| Nœud | Image |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD, ou type de GPU Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (aucune image ROCm n'est publiée) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| Sans GPU, ou **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

Le type de GPU du nœud choisit l'image (**Settings → Node & limits**). **Settings → Docker Images** a une carte whisper.cpp avec les deux images du nœud, celle de son GPU et celle du CPU, tirées ou non, et toute autre image tirée pour whisper.cpp. On les y tire, met à jour et supprime. Elles ne sont pas mises à jour automatiquement. Un lancement tire lui-même une image manquante ; l'instance affiche **starting** avec un journal vide jusqu'à la fin du pull.

L'image CUDA ne démarre pas sans GPU, donc **CPU only** lance toujours l'image CPU, y compris quand une instance redémarre après un changement de l'interrupteur. La liste d'images du formulaire suit l'interrupteur. Une autre image choisie dans le formulaire, comme votre propre build, est gardée telle quelle.

Pas encore vérifié sur du matériel AMD ou Intel ; merci de signaler ce qui fonctionne.

<a id="api"></a>
## API

Les deux routes sont sur l'API des modèles (`:42069`), comme les routes de chat :

| Méthode | Endpoint | Réponse |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | La parole en texte, dans la langue parlée |
| `POST` | `/v1/audio/translations` | La parole en texte anglais |

Le corps est en `multipart/form-data`, comme le prend l'API d'OpenAI : `file` (l'audio, dans tout format que lit ffmpeg, comme mp3, wav, m4a, ogg, flac ou webm) et `model`. Les champs facultatifs `language`, `prompt`, `temperature` et `response_format` vont à whisper-server tels qu'envoyés.

`response_format` vaut `json` (par défaut, `{"text": "..."}`), `verbose_json` (avec segments et horodatages), `text`, `srt` ou `vtt`. La réponse revient avec le content type de ce format.

Les erreurs ont la forme OpenAI ([Erreurs de modèle sur les routes d'inférence](API.md#model-errors-on-inference-routes)) :

| Statut | Quand |
|---|---|
| `400` | Pas de `file`, un `response_format` inconnu, ou un fichier qui n'est pas de l'audio lisible par whisper.cpp |
| `413` | L'envoi dépasse **Largest audio upload**, y compris sans `Content-Length` |
| `422` | Le `model` est un modèle de texte ; ou un modèle de parole a été envoyé à une route de texte (chat, completions, embeddings, rerank, `/v1/messages`, `/api/chat` et `/api/generate` d'Ollama) |

**Largest audio upload** se trouve sous **Settings → Node & limits**, pour tous les nœuds (25 MB par défaut). Il se règle uniquement dans Settings ; aucune variable d'environnement ne le définit.

`/v1/models` liste les modèles de parole avec les autres. L'API Ollama (`/api/tags`, `/api/ps`, `/api/show`) les laisse de côté, car les clients Ollama ne font que du chat. Dans un cluster, une requête pour un modèle d'un autre nœud y est envoyée avec l'envoi tel quel.

<a id="request-log"></a>
## Journal des requêtes

Avec l'enregistrement des requêtes activé, une transcription est enregistrée comme un tour de chat : les champs du formulaire, le nom, la taille et le `sha256` de l'audio, et la transcription comme réponse. L'audio lui-même n'est jamais stocké. Il n'est jamais écrit sur le disque non plus : llamaMan lit le fichier envoyé en mémoire, et whisper.cpp le convertit dans le `/tmp` de l'instance, un dossier en mémoire (`tmpfs`) qui disparaît quand l'instance s'arrête. Chaque enregistrement est sa propre conversation, intitulée d'après son nom de fichier, et le même fichier renvoyé la rejoint.

La carte de l'instance compte les transcriptions comme requêtes. Ses tokens par seconde et son temps jusqu'au premier token restent vides, car whisper.cpp ne rapporte pas de tokens.

<a id="limits-and-behaviour"></a>
## Limites et comportement

- **Une requête à la fois** par instance. Pour plus en parallèle, faites tourner le modèle sur plusieurs nœuds dans un groupe de file ([Groupes de file](CLUSTERING.md#queue-groups)).
- **Pas de streaming.** La réponse arrive quand tout le fichier est traité.
- **La traduction se fait vers l'anglais uniquement**, comme dans Whisper lui-même.
- La limite de modèles compte les instances whisper.cpp comme les autres. **Exclude from Max Models** en garde une petite en dehors.
- **Utilisez l'API des modèles, pas le port propre d'une instance.** Ce port est whisper-server lui-même, et quiconque l'atteint peut appeler son `/load`, qui remplace ou casse le modèle chargé. llamaMan ne l'appelle jamais.
