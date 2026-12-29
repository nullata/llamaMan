# Voz a texto (whisper.cpp)

> **Nota:** esta es una traducción y puede ir por detrás de la [versión en inglés](../en/WHISPER.md), que es la de referencia.

*(cualquier nodo, GPU o CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) convierte la voz en texto. llamaMan ejecuta su `whisper-server` como contenedor hermano, un modelo por instancia, igual que llama.cpp, y lo sirve en la API de modelos como los endpoints de transcripción y traducción de OpenAI. No hay nada que activar: todos los nodos tienen el motor.

<a id="contents"></a>
## Contenido

- [Primeros pasos](#getting-started) · [Imágenes](#images) · [API](#api) · [Registro de peticiones](#request-log) · [Límites y comportamiento](#limits-and-behaviour)

<a id="getting-started"></a>
## Primeros pasos

**1. Consigue un modelo.** En el lanzador, sin ningún modelo elegido, elige **whisper.cpp** en **Inference Engine** y pulsa **Models**. La lista tiene los modelos multilingües propios de whisper.cpp, de `ggerganov/whisper.cpp`, cada uno a tamaño completo y cuantizado:

| Modelo | Completo | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** inicia una descarga normal y abre la página **Models**, donde aparece en **Downloads**. Cuando termina, la lista dice **downloaded**. Cualquier otro archivo de modelo de whisper.cpp (`ggml-*.bin`) también sirve: ponlo en el directorio de modelos o descárgalo en **Models → Download**. llamaMan distingue un modelo whisper de otros archivos `.bin` por su cabecera. La biblioteca lo muestra con el motor **whisper.cpp** y **Speech to text**.

**2. Lánzalo.** Elige el modelo en la biblioteca. El motor ya es whisper.cpp, y el formulario muestra solo lo que usa whisper-server:

| Ajuste | Por defecto | Flag | Notas |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | El idioma hablado, de entre los que conoce whisper.cpp. Una petición puede enviar su propio `language` |
| **Threads** | la mitad de los núcleos del nodo | `-t` | Un número entero. Vacío o `0` usa la mitad de los núcleos que llamaMan puede usar |
| **CPU only** | desactivado | `--no-gpu` | Ejecuta la imagen de CPU sin GPU conectada. Un nodo sin GPU siempre funciona en la CPU |
| **Max Concurrent** | `1`, fijo | | whisper-server atiende una petición cada vez. Las demás esperan en llamaMan, hasta **Max Queue Depth** |

El formulario también conserva la imagen Docker, GPU Devices, el límite de memoria, el idle timeout, la cola compartida, el reinicio automático y **Exclude from Max Models**. Oculta los campos de llama.cpp (Context Size, capas de GPU, sampling, Thinking, límites de tokens, Anti-Loop, entrada de imagen y PDF, Extra Args), y la API rechaza los campos exclusivos de llama.cpp para un modelo whisper.cpp.

**3. Envía audio.** Usa como modelo el nombre que lista `/v1/models`: el nombre del archivo sin `.bin`, p. ej. `ggml-base`, o su **Display Name**. La primera petición arranca el modelo, como con un modelo de chat.

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

El cliente de OpenAI funciona tal cual:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

El enlace de la tarjeta de la instancia abre la página de subida propia de whisper-server.

<a id="images"></a>
## Imágenes

| Nodo | Imagen |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD, o tipo de GPU Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (no se publica imagen ROCm) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| Sin GPU, o **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

El tipo de GPU del nodo elige la imagen (**Settings → Node & limits**). **Settings → Docker Images** tiene una tarjeta de whisper.cpp con las dos imágenes del nodo, la de su GPU y la de CPU, descargadas o no, y cualquier otra imagen descargada para whisper.cpp. Ahí se descargan, actualizan y borran. No se actualizan solas. Un lanzamiento descarga por sí mismo una imagen que falte; la instancia muestra **starting** con el log vacío hasta que termina la descarga.

La imagen CUDA no arranca sin GPU, así que **CPU only** siempre ejecuta la imagen de CPU, también cuando una instancia se reinicia tras cambiar el interruptor. La lista de imágenes del formulario sigue al interruptor. Otra imagen elegida en el formulario, como una compilación propia, se mantiene tal como se eligió.

Aún no verificado en hardware AMD o Intel; por favor, informa de lo que funcione.

<a id="api"></a>
## API

Las dos rutas están en la API de modelos (`:42069`), como las rutas de chat:

| Método | Endpoint | Respuesta |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | La voz como texto, en el idioma hablado |
| `POST` | `/v1/audio/translations` | La voz como texto en inglés |

El cuerpo es `multipart/form-data`, como lo toma la API de OpenAI: `file` (el audio, en cualquier formato que lea ffmpeg, como mp3, wav, m4a, ogg, flac o webm) y `model`. Los opcionales `language`, `prompt`, `temperature` y `response_format` llegan a whisper-server tal como se envían.

`response_format` es `json` (por defecto, `{"text": "..."}`), `verbose_json` (con segmentos y tiempos), `text`, `srt` o `vtt`. La respuesta vuelve con el content type de ese formato.

Los errores tienen la forma de OpenAI ([Errores del modelo en rutas de inferencia](API.md#model-errors-on-inference-routes)):

| Estado | Cuándo |
|---|---|
| `400` | Sin `file`, un `response_format` desconocido, o un archivo que no es audio que whisper.cpp pueda leer |
| `413` | La subida es mayor que **Largest audio upload**, también si se envía sin `Content-Length` |
| `422` | El `model` es un modelo de texto; o se envió un modelo de voz a una ruta de texto (chat, completions, embeddings, rerank, `/v1/messages`, `/api/chat` y `/api/generate` de Ollama) |

**Largest audio upload** está en **Settings → Node & limits**, para todos los nodos (25 MB por defecto). Solo se ajusta en Settings; no hay variable de entorno para él.

`/v1/models` lista los modelos de voz junto con los demás. La API de Ollama (`/api/tags`, `/api/ps`, `/api/show`) los deja fuera, porque los clientes de Ollama solo chatean. En un clúster, una petición para un modelo de otro nodo va allí con la subida tal como se envió.

<a id="request-log"></a>
## Registro de peticiones

Con la grabación de peticiones activada, una transcripción se graba como un turno de chat: los campos del formulario, el nombre, el tamaño y el `sha256` del audio, y la transcripción como respuesta. El audio en sí nunca se guarda. Tampoco se escribe nunca en disco: llamaMan lee el archivo subido en memoria, y whisper.cpp lo convierte en el `/tmp` de la instancia, una carpeta en memoria (`tmpfs`) que desaparece cuando la instancia se detiene. Cada grabación es su propia conversación, titulada con su nombre de archivo, y el mismo archivo enviado de nuevo se une a ella.

La tarjeta de la instancia cuenta las transcripciones como peticiones. Sus tokens por segundo y tiempo hasta el primer token quedan vacíos, ya que whisper.cpp no informa de tokens.

<a id="limits-and-behaviour"></a>
## Límites y comportamiento

- **Una petición cada vez** por instancia. Para más a la vez, ejecuta el modelo en más nodos dentro de un grupo de cola ([Grupos de cola](CLUSTERING.md#queue-groups)).
- **Sin streaming.** La respuesta llega cuando el archivo entero está listo.
- **La traducción es solo al inglés**, como en el propio Whisper.
- El límite de modelos cuenta las instancias whisper.cpp como cualquier otra. **Exclude from Max Models** deja fuera una pequeña.
- **Usa la API de modelos, no el puerto propio de una instancia.** Ese puerto es el propio whisper-server, y cualquiera que llegue a él puede llamar a su `/load`, que reemplaza o rompe el modelo cargado. llamaMan nunca lo llama.
