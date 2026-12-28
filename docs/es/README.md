<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Un único endpoint para todos tus modelos locales.</h3>

<p align="center">
  Lanza, duerme, despierta y desaloja contenedores de <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>, <a href="STRATA.md">Strata</a> y <a href="WHISPER.md">whisper.cpp</a> en una máquina o en todo un clúster,<br>detrás de una única API compatible con Ollama, OpenAI y Anthropic, gestionada desde una interfaz web.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-inicio-rápido"><b>Inicio rápido</b></a> ·
  <a href="#-documentación"><b>Docs</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Versiones</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../de/README.md">Deutsch</a> · <a href="../fr/README.md">Français</a> · <b>Español</b> · <a href="../pt-BR/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Nota:** esta es una traducción y puede ir por detrás de la [versión en inglés](../../README.md), que es la de referencia.

## 🦙 Qué es

llamaMan es un motor de orquestación para servidores de inferencia locales. Lanza, pone a dormir, despierta y desaloja containers de [llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](STRATA.md) y [whisper.cpp](WHISPER.md) en una o varias máquinas, y los pone todos detrás de un único endpoint compatible con Ollama y OpenAI — manejado desde una UI de navegador y una API REST. Una imagen Docker ya construida está publicada en Docker Hub: **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

No tiene código de inferencia ni dependencia de GPU propios: los motores corren como containers hermanos a través del socket de Docker, así que actualizar llama.cpp significa hacer pull de una imagen `server` más reciente. Las peticiones a un modelo que no está corriendo lo arrancan o lo despiertan bajo demanda, y cuando alcanzas tu límite de modelos cargados a la vez, se desaloja el que lleva más tiempo inactivo para hacer sitio. Con el clustering activado, los nodes comparten estado mediante una base de datos común y heartbeats, y una petición para un grupo de cola va al miembro despierto menos cargado de cualquier node — si su cola local se satura, pasa a un peer con capacidad libre.

> La semántica de flags de llama-server es la fuente de verdad del lado de llama.cpp: **[referencia CLI del servidor](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Características

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Imagen universal de GPU**<br>
un solo flujo para NVIDIA, AMD (ROCm), Intel Arc, CPU; fabricante autodetectado (Vulkan es opt-in vía **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Proxy Ollama, OpenAI + Anthropic en `:42069`**<br>
Open WebUI se conecta directamente; los modelos auto-arrancan a demanda y se desalojan por LRU una vez alcanzado **Max models loaded at once** (Settings → Node & limits)

</td>
</tr>
<tr>
<td valign="top">

**📚 Biblioteca de modelos + descargador**<br>
pulls de HuggingFace con límites de velocidad, reanudación, auto-reintento, detección de republicación con re-pull atómico

</td>
<td valign="top">

**🚀 Lanzamiento en un clic + presets**<br>
cada mando de llama.cpp (spec-decoding, MoE offload, KV quant, mmproj, PDF input…) es un campo de primera clase en la UI, con actualizaciones en vivo de preset para los campos que no requieren relanzar

</td>
</tr>
<tr>
<td valign="top">

**📈 Monitorización de instancias**<br>
VRAM por GPU, CPU/RAM de container, TTFT / throughput / latencia por instancia

</td>
<td valign="top">

**🖼️ Entrada de imagen, PDF y voz**<br>
modelos de visión con `--mmproj`; PDF rasterizados página por página; [voz a texto](WHISPER.md) con whisper.cpp, en GPU o CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Clustering multi-node** <sub>opt-in</sub><br>
nodes heterogéneos como un único cluster lógico; dashboard agregado; balanceo de carga de cola compartida

</td>
<td valign="top">

**🔐 Auth**<br>
cuentas de usuario, claves API (tokens bearer), interruptor de auth por endpoint

</td>
</tr>
<tr>
<td valign="top">

**⚡ Motor Strata** <sub>opt-in · NVIDIA o AMD</sub><br>
lanza instancias [Strata](https://github.com/Niko1221/Strata) junto a las de llama.cpp

</td>
<td valign="top">

**🧠 Base de conocimiento + servidor MCP** <sub>opt-in · backend MariaDB</sub><br>
almacena documentos como topics, búscalos por significado con tu propio modelo de embedding, y expón todo ello a cualquier cliente MCP — todo local

</td>
</tr>
</table>

## 📸 Capturas de pantalla

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: biblioteca, cuantizaciones, capacidades y descargas</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: elige un modelo y ajusta cada opción de llama.cpp</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: rendimiento, latencia, tokens y conversaciones</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: hardware y límites por nodo, tiempos de espera de todo el clúster</sub></p></td>
</tr>
</table>

## 📋 Requisitos

- Docker con acceso a `/var/run/docker.sock`
- **Uno** de:
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) para GPUs NVIDIA
  - Una configuración [compatible con ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) para GPUs AMD
  - Intel Arc con acceso a `/dev/dri`
  - Solo CPU

## 🚀 Inicio rápido

Edita `docker-compose.yml` primero:

- Define `HOST_MODELS_DIR` / `HOST_LOGS_DIR` a las **rutas reales del host** que respaldan tus montajes de volúmenes (llamaMan las pasa al daemon de Docker al spawnear containers hermanos).
- `LLAMAMAN_NODE_NAME` (`srv1` en el compose de ejemplo; **no hay valor por defecto integrado** - la app se niega a arrancar sin él) es **requerido para toda instalación** - es la clave de partición del estado almacenado de este despliegue. Elige una vez, consérvalo (cambiarlo después deja huérfano el estado almacenado).

Inícielo:

```bash
docker compose up --build
```

llamaMan detecta la GPU y elige la imagen de llama.cpp correspondiente (CUDA, ROCm, SYCL o CPU). Para fijar otra imagen, o usar Vulkan, configúrela en **Settings → Docker Images** y **Settings → Node & limits**, sin cambiar el compose.

Para la monitorización nativa de VRAM NVIDIA, descomenta también `deploy.resources.reservations` en `docker-compose.yml`.

- **UI de gestión**: <http://localhost:5000> (crea el admin en `/setup`)
- **API compatible con Ollama**: <http://localhost:42069>
- **Puertos de instancia llama-server**: 8000-8020 (con el compose de ejemplo, las instancias detrás del proxy de llamaMan se alcanzan en los puertos del host 18000-18020)

> **Nota de seguridad:** el `/var/run/docker.sock` montado da al container control total de Docker en el host. Se aplican las implicaciones estándar del acceso al socket de Docker.

¿Corriendo en bare-metal (dev, WSL)? Ver [Ejecución en bare-metal](CONFIGURATION.md#running-bare-metal).

## 🧩 Configuración mínima de compose

Se requieren tres variables; todo lo demás tiene un valor por defecto o se configura en la app:

| Variable | Descripción |
|---|---|
| `LLAMAMAN_NODE_NAME` | Nombre único y estable de este despliegue: elíjalo una vez y consérvelo |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Rutas reales del host detrás de los volúmenes de modelos y logs (el daemon de Docker las monta en los contenedores de llama-server) |

Opcional: `DATABASE_URL` (MariaDB en lugar de archivos JSON), `SECRET_KEY`, y `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` para el clúster. La red de Docker y el volumen de archivo se detectan desde el contenedor.

El límite de modelos, los timeouts, el tipo y los dispositivos de GPU, las imágenes por defecto y las opciones de Strata pasaron a **Settings → Node & limits** y **Settings → Docker Images**. Sus variables de entorno antiguas siguen aplicándose hasta que se guarde un valor en Settings, pero están obsoletas: la UI y el log de arranque listan las que siguen en uso. Referencia completa: [Variables de entorno](CONFIGURATION.md#environment-variables).

## 🏁 Tu primer modelo

1. **Consigue un modelo.** Suelta un `.gguf` en tu directorio de modelos, o abre la UI, elige un repositorio HuggingFace bajo **Models → Download**, y deja que llamaMan lo descargue.
2. **Lánzalo.** Haz clic en **Launch** en el panel, elige el modelo en la biblioteca y lánzalo. llamaMan spawnea un container llama-server y la instancia aparece con una insignia de estado. Los valores por defecto (4096 ctx, GPU layers auto) funcionan para la mayoría de modelos; **Save Preset** recuerda tus ajustes. Cada campo de lanzamiento está documentado en [Launch settings](LAUNCH-SETTINGS.md).
3. **Crea una clave API.** Bajo **API Keys**, crea una (`llm-xxxxxxxxxx`). Los endpoints de modelos exigen un token bearer por defecto.
4. **Apunta tu cliente a ella.** Cualquier cliente OpenAI, Ollama o Anthropic funciona contra `:42069` (el SDK de Anthropic envía a `/v1/messages`). Para Open WebUI:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI lista tus modelos vía `/api/tags` (por el nombre base del archivo GGUF salvo que definas un **Display Name**); elegir uno lo auto-arranca, espera a que esté healthy, y luego reenvía las peticiones. Define un **Display Name** por modelo para mostrar un nombre amigable en lugar del nombre de archivo de cuantización en bruto.

> **Advertencia de tope:** El límite de modelos es 1 por defecto (**Settings → Node & limits**). Con un tope definido, la conexión Ollama desaloja el modelo LRU cuando está llena, pero la conexión OpenAI (`OPENAI_API_BASE_URLS`), igual que un cliente Anthropic, devuelve **503** por defecto - elige uno de los dos caminos o sube el tope. Reglas: [Desalojo de modelos](MODELS.md#model-eviction).

Si algo va mal, [Solución de problemas](#-solución-de-problemas) abajo cubre los fallos comunes del primer arranque.

## 🔐 Autenticación

Dos tipos de credenciales:

- **Cookies de sesión** para la UI (creadas vía `/setup` en el primer lanzamiento)
- **Claves API** para clientes externos (`Authorization: Bearer llm-xxxxxxxxxx`), gestionadas bajo **API Keys** en la UI

El interruptor **"Require authentication for all endpoints"** (activado por defecto) controla si los endpoints de servicio de modelos exigen un token bearer. Detalles: [Authentication](CONFIGURATION.md#authentication-detail).

## 🏗️ Arquitectura

llamaMan es una pequeña app Python que nunca toca el código de llama.cpp directamente. Spawnea cada `llama-server` como un container hermano a través del socket de Docker, monitoriza la flota, y reparte una puerta de entrada OpenAI/Ollama.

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

La vista de un solo node (por defecto) es solo la mitad superior - un container llamaman, N hermanos `llama-server` en el daemon Docker local, sin peers de cluster, archivos JSON en lugar de la DB compartida. El clustering es opt-in y aditivo.

Cómo funciona en profundidad - flujo de peticiones, dispatch consciente de colas, comportamiento ante fallos, compromisos de diseño: [Architecture](ARCHITECTURE.md).

## 📖 Documentación

| Guía | Qué contiene |
|---|---|
| [Launch settings](LAUNCH-SETTINGS.md) | Cada campo del formulario de lanzamiento y su flag llama-server: ctx, caché KV, GPU layers, MoE offload, spec decoding, sampling overrides, concurrencia y encolado, actualizaciones en vivo de preset, [Image & PDF input](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), proxy por instancia, idle timeout |
| [Models](MODELS.md) | Display names, actualizaciones de modelos, [Modelos de decisión](MODELS.md#decision-models) (`/v1/systemone`), [Desalojo de modelos](MODELS.md#model-eviction), ajustes de descarga, gestión de imágenes Docker, archivo de modelos, backup & restore, limpieza |
| [Configuration & storage](CONFIGURATION.md) | Instalaciones bare-metal, detalle de auth, stats de GPU, registro de peticiones, backends JSON vs MariaDB, [sobrevivir a una caída de la DB](CONFIGURATION.md#surviving-a-database-outage-local-mirror), y la referencia completa de [Variables de entorno](CONFIGURATION.md#environment-variables) |
| [Clustering](CLUSTERING.md) | Configuración multi-node: DB compartida, heartbeats, balanceo de carga de cola compartida, despertar bajo carga, errores de enrutamiento |
| [Knowledge Base & MCP](KNOWLEDGE-BASE.md) | Topics, embeddings, endpoint MCP, modos de acceso |
| [Strata](STRATA.md) | El segundo motor de inferencia: setup, catálogo, límites, notas de diseño |
| [Voz a texto](WHISPER.md) | whisper.cpp: modelos, ajustes de lanzamiento, imágenes, `/v1/audio/transcriptions` y `/v1/audio/translations`, el registro de peticiones |
| [REST API](API.md) | Endpoints núcleo: instancias, descargas, presets, ajustes, request log, rarezas del cuerpo de lanzamiento |
| [Troubleshooting](TROUBLESHOOTING.md) | La tabla completa síntoma → corrección |

## 🩺 Solución de problemas

| Síntoma | Corrección |
|---|---|
| Instancia atascada en **starting** | Revisa los registros con el botón Logs. Comunes: OOM, errata en la ruta del modelo, GGUF corrupto, imagen no descargada |
| _"Docker image not found"_ | Descarga la imagen correspondiente: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (o `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ al lanzar | Asegúrate de que `/var/run/docker.sock` está montado (por defecto en `docker-compose.yml`) |
| Sin GPU / error CUDA | Asegúrate de que NVIDIA Container Toolkit está instalado y que `docker run --gpus all` funciona en el host |
| Estadísticas de GPU no disponibles | NVIDIA: descomenta el bloque `deploy.resources.reservations`. AMD/Intel: asegúrate de que `/sys/class/drm:ro` está montado. Intel Arc muestra la VRAM como n/a: pasa también `/dev/dri` al contenedor de llamaMan como dispositivo (`devices:`, no como volumen) y añade la capability `PERFMON` para tarjetas de la serie A o kernels anteriores a 6.18 |
| El modelo no aparece en OpenWebUI | Asegúrate de `OLLAMA_BASE_URL=http://llamaman:42069`. Verifica que `/api/tags` devuelve modelos |
| OpenWebUI recibe 401 | `require_auth` está activado (por defecto). Crea una clave API y define `OPENAI_API_KEYS` en OpenWebUI |
| Un cliente OpenAI o Anthropic recibe 503 cuando los modelos están llenos | Alcanzado el tope de **Max models loaded at once** (Settings → Node & limits) y las APIs OpenAI y Anthropic no pueden desalojar por defecto. Sube el tope o activa los interruptores de desalojo: [Desalojo de modelos](MODELS.md#model-eviction) |
| Conflicto de puerto | El formulario sugiere automáticamente un puerto libre; ajusta si es necesario |

Tabla completa: [Troubleshooting](TROUBLESHOOTING.md).

## 🙏 Créditos

Este trabajo no habría sido posible sin [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) y [Strata](https://github.com/Niko1221/Strata).

## 📄 Licencia

llamaMan está licenciado bajo la [Elastic License 2.0](../../LICENSE). Puedes usar, copiar, distribuir y modificar el software, con sujeción a:

- No proporcionar el software a terceros como un servicio alojado / gestionado donde el servicio dé a los usuarios acceso a un conjunto sustancial de sus características o funcionalidad.
- No eliminar u oscurecer avisos de licencia, de derechos de autor u otros avisos del licenciante.

### Licencias de terceros

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** de Fonticons, Inc. - iconos (CC BY 4.0), fuentes (SIL OFL 1.1), y código (MIT). El texto completo de la licencia se incluye en [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
