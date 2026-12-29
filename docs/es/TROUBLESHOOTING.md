# Solución de problemas

> **Nota:** esta es una traducción y puede ir por detrás de la [versión en inglés](../en/TROUBLESHOOTING.md), que es la de referencia.

La tabla completa síntoma → corrección. El [README](../../README.md#troubleshooting) conserva las nueve filas más comunes del primer arranque; todo lo demás está aquí.

| Síntoma | Corrección |
|---|---|
| Instancia atascada en **starting** | Revisa los registros con el botón Logs. Comunes: OOM, errata en la ruta del modelo, GGUF corrupto, imagen no descargada |
| **starting** con el log vacío justo después de lanzar | La imagen Docker del modelo aún se está descargando; el log se llena cuando arranca el contenedor. **Stop** cancela el lanzamiento |
| Las peticiones de embeddings o rerank reciben 429 o 504 | **Max Concurrent** de la instancia las limita igual que a las de chat. Súbelo o sube **Max Queue Depth**, o ponlo en `0` |
| _"Docker image not found"_ | Descarga la imagen correspondiente: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (o `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ al lanzar | Asegúrate de que `/var/run/docker.sock` está montado (por defecto en `docker-compose.yml`) |
| Sin GPU / error CUDA | Asegúrate de que NVIDIA Container Toolkit está instalado y que `docker run --gpus all` funciona en el host |
| Sin GPU / error ROCm | Asegúrate de que `/dev/kfd` y `/dev/dri` existen y tu usuario está en `video`/`render` |
| Sin GPU / error Intel Arc | Asegúrate de que `/dev/dri` es accesible y tu usuario está en `video`/`render` |
| La imagen Vulkan falla con _"Unable to find group render"_ | Define **GPU type** `vulkan` (Settings → Node & limits) para que llamaMan adjunte los GIDs render/video del host numéricamente (el group_add por nombre falla en imágenes cuyo /etc/group no incluye una entrada `render`) |
| Estadísticas de GPU no disponibles | NVIDIA: descomenta el bloque `deploy.resources.reservations`. AMD/Intel: asegúrate de que `/sys/class/drm:ro` está montado. Intel Arc muestra la VRAM como n/a: pasa también `/dev/dri` al contenedor de llamaMan como dispositivo (`devices:`, no como volumen) y añade la capability `PERFMON` para tarjetas de la serie A o kernels anteriores a 6.18 |
| Fabricante de GPU detectado incorrectamente | Define **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) para anular |
| Instancia atascada en **starting** ejecutándose en bare-metal | El container está healthy pero llamaman no puede alcanzarlo. Define `LLAMAMAN_IN_DOCKER=false`/`true` explícitamente si la autodetección es errónea para tu entorno |
| La instancia whisper.cpp se para justo después de arrancar, código de salida 127 | La imagen de GPU no encontró GPU (sin una falta `libcuda.so.1`). Activa **CPU only** en el formulario de lanzamiento o arregla la configuración de la GPU. Ver [Voz a texto](WHISPER.md#images) |
| `413` desde `/v1/audio/transcriptions` | El archivo es mayor que **Largest audio upload** (**Settings → Node & limits**, 25 MB por defecto). Súbelo o envía un archivo más corto |
| _"the file is not audio the model can read"_ (`400`) | ffmpeg en la imagen de whisper.cpp no puede leer la subida. Envía audio: mp3, wav, m4a, ogg, flac, webm |
| _"... is a speech-to-text model; send audio to /v1/audio/transcriptions"_ (`422`) | Se envió un modelo whisper.cpp a una ruta de chat u otra de texto. Los modelos de voz solo aceptan audio |
| Faltan los modelos whisper.cpp en la lista de un cliente Ollama | La API de Ollama (`/api/tags`) deja fuera los modelos de voz; `/v1/models` los lista. Ver [Voz a texto](WHISPER.md#api) |
| Strata: _"Docker image 'strata:latest' not found"_ | Descarga o construye una imagen Strata en Settings → Docker Images (o `docker build -t strata .` en un clon del repositorio Strata). Ver [Strata](STRATA.md) |
| Modelos Strata no listados | Define **Strata engine** (Settings → Node & limits); el node debe ser NVIDIA o AMD en modo ROCm (**GPU type** `cuda` / **GPU type** `rocm` si falla la detección; **GPU type** `vulkan` se rechaza). `GET /api/engines` muestra la razón |
| La opción de motor **Strata** aparece en gris | Hay seleccionado en la biblioteca un modelo que Strata no puede ejecutar. Strata solo ejecuta sus propios archivos de modelo (incluidos los archivos `.strata` y GGUF de Inkling-2-Mini), copias renombradas de ellos y fine-tunes de Qwen3.6-35B-A3B (ver [Strata](STRATA.md#qwen36-35b-a3b-y-fine-tunes)). Haz clic de nuevo en el modelo seleccionado para deseleccionarlo, luego elige Strata y abre su lista **Models** para descargar uno |
| Instancia Strata atascada en **starting** | Normal durante minutos en un primer arranque (descarga + pack). La tarjeta muestra la etapa; el registro muestra el setup de Strata. "setup failed" significa que su setup se detuvo - lee la línea `[X]` del registro |
| La tarjeta Strata indica _"this Strata image can't run ... yet: update it"_ | El motor de la imagen no cuenta con esa familia de modelos. Haz pull o construye una imagen Strata más reciente en Settings → Docker Images |
| Log de Strata: _"... is not the published file (SHA-256 ..."_ en un modelo Coder | Strata 0.2.17 fijó un nuevo shard 1 IQ1_M para el Coder. El archivo antiguo funciona, pero sirve los pesos antiguos. Para la nueva build, borra la carpeta del modelo en `MODELS_DIR/strata/`, descárgalo de nuevo en llamaMan y vuelve a lanzarlo |
| El modal de Stats está vacío | Activa **Settings → App Settings → Request recording** (ver [Registro de peticiones y estadísticas](CONFIGURATION.md#request-recording--stats)) |
| El lanzamiento falla con error GPU/CDI en un host sin passthrough de GPU | Define **GPU Layers** a `0` para solo CPU sin dispositivo GPU adjunto, o arregla el runtime de GPU |
| Conflicto de puerto | El formulario sugiere automáticamente un puerto libre; ajusta si es necesario |
| El modelo no aparece en OpenWebUI | Asegúrate de `OLLAMA_BASE_URL=http://llamaman:42069`. Verifica que `/api/tags` devuelve modelos |
| OpenWebUI recibe 401 | `require_auth` está activado (por defecto). Crea una clave API y define `OPENAI_API_KEYS` en OpenWebUI |
| Un cliente OpenAI o Anthropic recibe 503 cuando los modelos están llenos | Alcanzado el tope de **Max models loaded at once** (Settings → Node & limits) y las APIs OpenAI y Anthropic no pueden desalojar por defecto. Sube el tope o activa los interruptores de desalojo: [Desalojo de modelos](MODELS.md#model-eviction) |
| Containers sin limpiar tras el stop | llamaMan elimina containers al detener. Huérfanos tras un fallo: `docker ps --filter name=llamaman-`, o reinicia llamaMan (la adopción de huérfanos se ejecuta al arrancar) |
| Un cliente (Hermes / OpenWebUI / etc.) reporta la ventana de contexto entrenada en lugar del tope del preset | Actualiza a 1.1.2+. `/api/ps` ahora incluye `context_length` con el ctx runtime con el que se lanzó la instancia, y `model_info["<arch>.context_length"]` de `/api/show` se anula con el tope efectivo |
| Un cliente que pregunta por un nombre de queue-group recibe su ctx predeterminado (p. ej. 128k) en lugar del ctx real del despliegue | `/api/show` y `/v1/models` ahora responden por un queue group en cualquier node clusterizado — incluso uno sin miembro local — usando el ctx runtime del peer del estado compartido. Los grupos multi-miembro reportan el mínimo entre los miembros activos para que el valor anunciado sea seguro para cualquier destino de despacho. Ver [Clustering](CLUSTERING.md) |
| La petición al grupo de cola devuelve `group_full` o `group_unavailable` | Ningún node pudo aceptarla, y el mensaje nombra a cada node y el motivo. `group_full` puede funcionar con un reintento. Para el resto, revisa los nodes nombrados: [Cuando un grupo no se puede servir](CLUSTERING.md#when-a-group-cant-be-served) |
| Falta el nombre del grupo de cola en `/api/tags` y `/v1/models` | Los miembros detenidos y los miembros en nodes desconectados o de solo visualización no se listan. Comprueba que el miembro esté en ejecución y verifica `CLUSTER_ADVERTISE_URL` en su node: [Grupos de cola](CLUSTERING.md#queue-groups) |
| Un miembro dormido del grupo de cola arranca sin que le llegue ninguna petición | Comportamiento esperado cuando su grupo permanece saturado: [Despertar bajo carga](CLUSTERING.md#waking-under-load). Establece `eager_wake_enabled` a `false` en ese node para desactivarlo |
| _"unknown engine 'X' (this node's version is too old)"_ al iniciar, despertar o reiniciar | Los ajustes del modelo indican un motor que el llamaMan de este nodo no tiene, guardados por un nodo con una versión más nueva. Actualice este nodo o ejecute el modelo en un nodo que tenga ese motor |
