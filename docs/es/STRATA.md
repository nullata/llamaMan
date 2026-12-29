# Motor Strata

> **Nota:** esta es una traducción y puede ir por detrás de la [versión en inglés](../en/STRATA.md), que es la de referencia.

*(opt-in, NVIDIA o AMD)* [Strata](https://github.com/Niko1221/Strata) ejecuta la familia mixture-of-experts Qwen3.8-Flash-Next (y sus variantes Coder, Swift 1.5 y Unsloth), Qwen3.6-35B-A3B e Inkling-2-Mini en GPUs NVIDIA o AMD (ROCm) de consumo más RAM del sistema. llamaMan puede lanzar, monitorizar, hacer de proxy, dormir/despertar y detener instancias Strata junto a las de llama.cpp. El comportamiento de llama.cpp no cambia: la capa de motor (`core/engines/`) mantiene el lanzamiento de llama.cpp idéntico byte a byte (probado con snapshots).

## Contenido

- [Primeros pasos](#getting-started) · [Qwen3.6-35B-A3B y fine-tunes](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash y Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Límites y comportamiento](#limits-and-behaviour) · [Notas de diseño y verificación](#design-notes-and-verification)

<a id="getting-started"></a>
## Primeros pasos

**1. Consigue una imagen.** Para AMD, mira [AMD (ROCm)](#amd-rocm) más abajo. Para NVIDIA (el host necesita driver NVIDIA **580+**, es decir CUDA 13, y el NVIDIA Container Toolkit). Tras habilitar Strata (paso 2), o bien haz pull de una de confianza por nombre en **Settings → Docker Images** (motor *Strata* en la fila de pull), o usa **Pull repo & build latest**, que descarga el repositorio a `STRATA_SRC_DIR` y construye **Built image name** a través del socket de Docker para las generaciones GPU del node (leídas del driver; todas las soportadas si eso falla), o constrúyela a mano:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

Upstream publica una imagen ROCm por familia de GPU. Haz pull de la de tu tarjeta en **Settings → Docker Images** (motor *Strata*), o ponla como **Default Strata image**:

| Tarjeta | Imagen |
|---|---|
| Serie RX 9000, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| Serie RX 7000 (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- El node debe funcionar en modo ROCm: detectado por una tarjeta AMD, o **GPU type** `rocm` (Settings → Node & limits). Con **GPU type** `vulkan` Strata se rechaza, porque el modo Vulkan no pasa `/dev/kfd`. Pon también **GPU type** `rocm` cuando hay una iGPU Intel junto a la tarjeta AMD.
- *Pull repo & build latest* está oculto en nodes AMD: el Dockerfile del repositorio solo compila el motor CUDA.
- Una imagen contiene una familia de GPU, así que un node con tarjetas de dos familias (p. ej. RX 7900 XTX + RX 9070) necesita **GPU Devices** fijado a una sola familia.
- RX 6000 (RDNA 2) y la 780M no tienen imagen publicada y no están soportadas.
- Aún no verificado en hardware AMD; por favor, informa de lo que funciona.

**2. Actívelo** en el nodo de llamaMan: encienda **Strata engine** en **Settings → Node & limits**. Settings → Docker Images muestra entonces la tarjeta de Strata: las imágenes de Strata descargadas, la construida (commits descargado y construido, el botón de build) y su actualización automática. El formulario de lanzamiento ofrece Strata cuando una de ellas está en el nodo.

**3. Lanza.** La biblioteca de modelos gana una entrada virtual por familia × tamaño: `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(experimental)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Cada una es su propia instancia y container, así que cambiar de modelos funciona como en llama.cpp: lanza o despierta otra instancia, con las reglas habituales de [desalojo](MODELS.md#model-eviction) (una instancia Strata es un modelo de chat). Las entradas también aparecen en `/api/tags` y `/v1/models`, y las peticiones pueden usar el id (`strata/qwen-IQ2_XS`, sin distinguir mayúsculas/minúsculas, `:tag` ignorado) o el nombre servido por Strata (`qwen3.8-flash-next-iq2_xs`).

El formulario de lanzamiento oculta los campos solo-llama.cpp (GPU layers, MoE, threads, parallel, KV types, flash attention, spec decoding, mmproj, DRY, extra args) y muestra **Image Input** (no / GPU / CPU), **KV Cache** (int8 por defecto de Strata, `int8`, `q4_0`, `k8v4`) y **Low-RAM Mode** (auto / on / off). La API rechaza los campos solo-llama.cpp definidos para un modelo Strata.

El desplegable **Inference Engine** ofrece Strata para un archivo que Strata puede ejecutar (uno de sus archivos de modelo o un fine-tune de Qwen3.6-35B-A3B, marcado *Strata* en la biblioteca) en un node que puede ejecutarlo y tiene su imagen. Sin modelo seleccionado se ofrece libremente, y el botón **Models** a su lado abre el catálogo listo para descargar. Strata aparece en gris mientras esté seleccionado un modelo que no puede ejecutar - haz clic de nuevo en ese modelo para deseleccionarlo (el formulario de lanzamiento vuelve a su estado sin modelo) y la opción queda libre. Un archivo `.strata` de Inkling-2-Mini también aparece en la biblioteca, y Strata es su único motor: al seleccionarlo se elige Strata y llama.cpp queda en gris.

**Primer arranque.** En las familias Flash-Next, Strata descarga ~58-111 GB, prepara su "pack" y obtiene su capa MTP antes de que el servidor abra su puerto ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) es más pequeño y omite la capa MTP); los arranques posteriores van directo a la carga (1-3 minutos). La tarjeta de instancia muestra *setting up → downloading (con %) → preparing pack → loading* parseado del log del container, y el botón Logs transmite el log. Dos formas de descargar:

- **Deja que Strata descargue** en su volumen `/data` (por defecto).
- **Pre-descarga con llamaMan** (botón en la sección Strata, o `POST /api/engines/strata/download`): una entrada ordinaria en la pestaña Downloads (progreso, pausa/reanudar, reintento, tokens HF, límites de velocidad) que obtiene los shards de la revisión de Hugging Face fijada por Strata en `MODELS_DIR/strata/<tag>/`. Una vez completos se montan en el container mediante bind mount y el setup de Strata los usa en lugar de descargar. Un lanzamiento se rechaza mientras esa descarga sigue en curso. La capa MTP (~5 GB) y el pack los sigue preparando Strata en el primer arranque.

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B y fine-tunes

Qwen3.6-35B-A3B tiene su propia ruta de motor en Strata y es un archivo GGUF único, sin pack ni capa MTP separada.

| Tamaño | Descarga | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Los fine-tunes funcionan.** Cualquier GGUF único en la biblioteca de modelos puede ejecutarse en Strata si su nombre termina en uno de esos tamaños y bien su nombre contiene `35B-A3B` o la arquitectura del archivo es `qwen35moe`. llamaMan lo monta bajo el nombre publicado, y Strata avisa de una build diferente pero no lo rechaza. Los clientes se dirigen a él como `strata/qwen36-<size>`, como `qwen3.6-35b-a3b-<size>`, o a través de un nombre de grupo de cola, no por el propio nombre del fine-tune.

- **Peticiones a la vez.** El campo **Requests at Once** del formulario de lanzamiento (`strata_parallel`, 1 a 8, por defecto 1) establece cuántas peticiones se ejecutan juntas, y Max Concurrent lo sigue. Cada slot adicional resta aproximadamente 1.5 GB de VRAM a 32K de contexto a los expertos, y en tarjetas de 12 o 16 GB en modo híbrido más slots hacen que cada petición sea más lenta. Cambiarlo no requiere un setup nuevo.
- **El contexto** está limitado a 262144 tokens, la longitud entrenada del modelo.
- **Las imágenes están desactivadas por ahora.** Su codificador de imágenes aún no se descarga ni se monta.
- **Una GPU.** Strata usa únicamente la primera GPU en esta ruta. KV Cache, Low-RAM Mode y Layer Split no aplican y están ocultos.
- **Cambiar de archivo vuelve a hacer setup.** Dos archivos del mismo tamaño comparten un id de modelo, una config de ejecución y un tokenizador en el volumen. Lanzar un archivo diferente ejecuta el setup y reconstruye el tokenizador, y no pueden ejecutarse uno al lado del otro en un mismo node.
- **Imágenes antiguas.** Si el motor de la imagen no dispone de esta familia, el setup se detiene y la tarjeta de la instancia indica que se actualice la imagen.

## Inkling-2-Mini

Strata ejecuta Inkling-2-Mini de Thinking Machines (26.4B-A3.4B) con un motor propio (`strata-inkling`, en `shapes/inkling2` de la imagen). Cada tamaño es un archivo, montado con su nombre publicado como Qwen3.6-35B-A3B. llamaMan lista los tamaños que lista el `setup.py` de la imagen (`INKLING_FAMILIES`):

| Tamaños | Origen | Descarga |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Las builds `.strata` propias de Strata (`strata-engine/Inkling-2-Mini-Strata`), con el drafter DSpark incluido | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Los GGUF de Unsloth (`unsloth/Inkling-2-Mini-GGUF`, en el commit que Strata fija) | 7.8-22.9 GB |

Descarga un tamaño desde el catálogo **Models** y lánzalo desde la biblioteca de modelos. Los archivos `.strata` aparecen allí con una insignia *STRATA* y solo se ejecutan en Strata. Los clientes lo direccionan como `strata/inkling-2-mini-<size>` o `inkling-2-mini-<size>`.

- **Peticiones a la vez:** de 1 a 64. El setup coloca los expertos con espacio para esa cantidad de slots, así que cambiarlo vuelve a ejecutar el setup.
- **Contexto:** hasta 1M tokens (menú del setup: 8K-256K).
- **Imágenes:** el setup descarga el lector `Inkling-2-Mini-Vision.strata` (0.64 GB) al volumen de datos la primera vez que las imágenes están activadas. Los archivos `mmproj` de Unsloth son proyectores de llama.cpp, que el motor de Strata no puede leer.
- **El drafting en los tamaños GGUF está desactivado.** llamaMan descarga solo el archivo del modelo, y el setup solo hace drafting cuando hay un archivo de drafter DSpark junto a él. Las builds `.strata` llevan su drafter dentro del archivo.
- KV Cache, Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

## Qwen4-35B-A3B

Strata ejecuta Qwen4-35B-A3B de Qwen en un motor propio (`strata-q4-lite`, desde Strata 0.2.26). llamaMan lista las builds que lista el `setup.py` de la imagen (`QWEN4_FAMILIES`):

| Build | Para | Descarga | RAM |
|---|---|---|---|
| `Compact` | una tarjeta de 12-16 GB | 23.5 GB | 24 GB |
| `Balanced` | una tarjeta de 24 GB | 34.7 GB | 35 GB |
| `Ultra` | una tarjeta de 32 GB o más | 40.1 GB | 40 GB |

Cada build es un archivo `.strata`, y el setup lee también los archivos que tiene al lado: la tabla PLE (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11,5 GB), el sidecar MTP, el archivo Loop y el tokenizer. Descargar una build desde el catálogo **Models** los trae todos a `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` en una sola descarga (los tamaños de arriba los incluyen), y llamaMan monta esa carpeta. La tabla PLE no aparece en la biblioteca de modelos. Un archivo de build cuya carpeta no tenga alguno de ellos se rechaza al lanzar. Los clientes lo llaman `strata/qwen4-35b-a3b-<build>` o `qwen4-35b-a3b-<build>`.

- **KV Cache** (`strata_kv`): int8 (por defecto), k8v4 (un 23% más pequeño) o q4_0 (un 45% más pequeño). Un formato más pequeño también reduce cada conversación en el Conversation Cache, a cambio de respuestas algo menos exactas.
- **Drafting** (`strata_mtp`): auto (el motor decide según la tarjeta), on u off.
- **Loop** (`strata_loop`): desactivado por defecto. El modelo pasa por cada palabra dos veces: más lento, pero mejores respuestas con mucho menos razonamiento. MTP está apagado mientras Loop esté activo.
- Cambiar cualquiera de los tres vuelve a ejecutar el setup. Cada uno tiene también **Image default**, el valor por defecto del formulario: llamaMan no pasa ningún flag y elige el setup de la imagen (los valores por defecto indicados aquí).
- **Thinking** (`thinking_override`, el ajuste de llamaMan para cualquier modelo) ofrece los niveles de este modelo: off / low / high / x-high. Un cambio se aplica desde la siguiente petición, sin setup. Un Thinking Effort (`strata_effort`) guardado por una versión anterior se conserva como nivel de Thinking.
- **Una petición a la vez.** **Contexto:** hasta 512K tokens.
- **Las imágenes están desactivadas.** El motor aún no lee imágenes con las builds `.strata`.
- **Las builds GGUF de Unsloth** (`UD-Q4_K_XL` 36,2 GB, `UD-IQ4_XS` 32,0 GB, `UD-IQ3_XXS` 28,7 GB, los dos shards de cada una) se descargan desde el catálogo o se lanzan desde la biblioteca. En el primer lanzamiento el setup las prepara para el motor y escribe unos 20-27 GB (una vista trunk, un pack y el drafter MTP, que trae del repo de Qwen) en `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, así que los lanzamientos siguientes los reutilizan. Tus archivos solo se comprueban, nunca se modifican. Contexto hasta 1M tokens; sin Loop (su archivo no está en el repo de Unsloth).
- **Builds de otros repos** (23, de 23,1 a 60,0 GB): los archivos GSQ-RCO de ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), los abliterated de `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` y `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, los Swift de ukisai (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) y los Uncensored de AtomicChat (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). Una descarga trae el primer archivo del build de su repo, en el commit que fija Strata, y su tabla de palabras del repo de Unsloth. La tabla se guarda junto al primer archivo como `<file>-00002-of-00002.gguf`, así la biblioteca muestra un solo modelo, y llamaMan la monta con el nombre propio de la tabla para el setup. Cada build guarda su propia copia de la tabla (11,5 a 21,8 GB). El setup los prepara como los de Unsloth.
- **Aún no aparecen:** la tabla PLE Q8_0. El log de llamaMan nombra las familias que una imagen lista y llamaMan no soporta.
- Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash y Ling-3.2-Air

Strata ejecuta Hy4.1-Flash de Tencent y Ling-3.2-Air de inclusionAI (104B-A7.4B) en motores propios. llamaMan lista las builds que lista el `setup.py` de la imagen (`HY4_FAMILIES`, `LING32_FAMILIES`):

| Modelo | Build | Descarga |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172,8 a 197,1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127,8 a 170,0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93,6 a 124,3 GB |
| Ling-3.2-Air | `SQ-96` | 88,7 GB |

Cada familia guarda sus builds en una carpeta, `MODELS_DIR/strata/hy4-flash/` o `MODELS_DIR/strata/ling-3.2-air/`, y llamaMan monta esa carpeta. Los clientes las llaman `strata/hy4-flash-<build>` y `strata/ling-3.2-air-SQ-96`.

- **Hy4.1-Flash** (Strata 0.2.44 y posteriores): una descarga por build trae cada uno de sus archivos de su propio repo: el archivo del modelo (en dos partes en las builds de AngelSlim y Xylolabs) de `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` o `Xylolabs/Hy4.1-flash-GGUF`, el drafter DFly2.1 de `strata-engine/Hy4.1-Flash-Strata` (el de una build GSQ-RCO, del repo de ISTA-DASLab) y el lector de imágenes del repo de ISTA-DASLab. Una build GSQ-RCO lee además desde el SSD, mientras responde, el archivo Engram de 126,7 GB (`Hy4.1-flash-Engram-BF16.gguf`); las builds GSQ-RCO lo comparten, así que una posterior lo conserva. Las builds de AngelSlim tienen la misma segunda parte (63,4 GB), y las de Xylolabs también (35,6 GB), pero cada build descarga su propia copia: setup solo lee de la carpeta los archivos de esa build. Contexto hasta 1M tokens. Las imágenes funcionan (`strata_vision`). **Drafting** (`strata_mtp`): auto u off.
- **Las builds de Hy4.0** (`SQ-64`, `SQ-96`, `SQ-128`, archivos `.strata`) son ahora los `legacy_models` de la tabla. Setup aún las ejecuta, así que un nodo que ya tiene una la sigue viendo en la lista, con su archivo Engram (`Hy4-Flash-Engram-Q8.strata`); ya no se ofrecen para descargar. Contexto hasta 128K tokens; imágenes desactivadas.
- El archivo del modelo de **Ling-3.2-Air** está en Hugging Face en dos partes. La descarga trae una parte cada vez, la añade al archivo y la borra, así que el disco necesita unos 130 GB en el pico. El sidecar MTP y el archivo Vision vienen con él. Contexto hasta 256K tokens; las imágenes funcionan (`strata_vision`).
  - **Thinking** (`strata_thinking`): desactivado por defecto. Una petición puede pedir lo contrario igualmente.
  - **Drafting** (`strata_mtp`): auto (decide el motor), on u off.
  - **Memory Tier** (`strata_tier`): auto, A (todo en la memoria de vídeo, una tarjeta de unos 88 GB), B (los expertos más usados en la memoria de vídeo, el resto en RAM) o C (una parte en RAM, el resto leído del SSD, lento).
  - Cambiar cualquiera de los tres vuelve a ejecutar el setup. Cada uno tiene también **Image default**, el valor por defecto del formulario: llamaMan no pasa ningún flag y elige el setup de la imagen (los valores por defecto indicados aquí).
- **Una petición a la vez.** Los archivos Engram, MTP y Vision no aparecen en la biblioteca de modelos, y una build cuya carpeta no tenga alguno se rechaza al lanzar.
- KV Cache, Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata ejecuta Muse-Glimmer 1.5 30B de Meta, un modelo denso que también lee imágenes, con un motor propio (`strata-glimmer`, Strata 0.2.44 y posteriores). llamaMan lista cada build que lista el `setup.py` de la imagen (`GLIMMER_FAMILIES`), incluidos los extendidos. Cada build es un GGUF de uno de estos repos, en el commit que fija Strata:

| Builds | Repo |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | los repos CHiPS-Abliterated de Kujirachan |

- **Una descarga por build** trae el archivo del modelo, el drafter DFlash-2 (unos 1,6 GB) y el lector de imágenes (unos 2 GB), cada uno de su propio repo (el drafter de un build de Unsloth viene del repo de ISTA-DASLab). Con los tres, un build ocupa entre unos 14 y 59 GB.
- Todos los builds están en `MODELS_DIR/strata/glimmer/`, que llamaMan monta; un segundo build conserva el drafter y el lector de imágenes que ya están ahí. Los clientes los llaman `strata/glimmer-<build>`.
- Contexto de hasta 1M tokens. Las imágenes funcionan (`strata_vision`).
- **Requests at Once** (`strata_parallel`): de 1 a 64. Setup planifica la memoria para ellas, así que un número nuevo vuelve a ejecutar setup.
- **Drafting** (`strata_mtp`): auto (decide el motor), on u off.
- **Thinking** ofrece los niveles de Glimmer: low, medium, high y xhigh (el predeterminado de Strata). No hay off: Strata lo toma como low.
- KV Cache, Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata ejecuta NemoChonk-Nano-95B-A7B de Mistral AI (Mistral 5 Nano), que también lee imágenes, con un motor propio (`strata-nemochonk`, Strata 0.2.44 y posteriores). llamaMan lista los builds que lista el `setup.py` de la imagen (`NEMOCHONK_FAMILIES`):

| Builds | Repo | Descarga |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31,0 a 42,8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53,6 GB, 41,0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53,6 GB, 41,0 GB |

- **Una descarga por build** trae el archivo del modelo de su repo y, de `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`, el lector de imágenes (unos 1,7 GB), el drafter DMTP5 (unos 1,1 GB) y los archivos del tokenizador, que van a `tokenizer/` en la carpeta, como en el repo. El repo de un build CHiPS guarda su archivo con el nombre del build oficial; llamaMan lo guarda con su propio nombre, así que nunca sustituye al build oficial.
- Todos los builds están en `MODELS_DIR/strata/nemochonk/`, que llamaMan monta; un segundo build conserva los archivos que ya están ahí. Los clientes los llaman `strata/nemochonk-<build>`.
- El repo oficial se sigue en `main`; los repos GSQ-RCO y CHiPS están en los commits que fija Strata.
- Contexto de hasta 1M tokens. Las imágenes funcionan (`strata_vision`). Una petición a la vez.
- **Drafting** (`strata_mtp`): auto (decide el motor), on u off.
- **Thinking** ofrece low, high y xhigh; Strata lee xhigh como el max de NemoChonk.
- Los GGUF de la comunidad que la tabla también lista no se ofrecen.
- KV Cache, Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata ejecuta DeepSeek-V4.1-Flash-1214, que también lee imágenes, con un motor propio (`strata-dsv41`, Strata 0.2.44 y posteriores). llamaMan lista los builds que lista el `setup.py` de la imagen (`DSV41_FAMILIES`):

| Builds | Repo | Descarga |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223,5 a 258,4 GB con el Engram IQ4_NL |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315,9 a 350,9 GB con el Engram MXFP8 |

- **Una descarga por build** trae sus cinco partes, el drafter DSpark-3 (unos 8,5 GB) y el lector de imágenes de `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, más la tabla Engram en el formato elegido junto al botón Download: IQ4_NL (un GGUF de unos 111 GB, el predeterminado) o MXFP8 (los dos últimos safetensors de `deepseek-ai/DeepSeek-V4.1-Flash-1214`, unos 203 GB). Setup usa el que esté en la carpeta; basta con uno para arrancar.
- Todos los builds están en `MODELS_DIR/strata/deepseek41/`, que llamaMan monta; un segundo build conserva los archivos que ya están ahí, el Engram también. Los clientes los llaman `strata/deepseek41-<build>`; Strata los sirve como `deepseek-v4.1-flash-<build>`.
- Los dos repos se siguen en `main`.
- Contexto de hasta 1M tokens. Las imágenes funcionan (`strata_vision`). Hasta 8 peticiones a la vez (`strata_parallel`); setup planifica su memoria para ellas, así que un número nuevo vuelve a configurar.
- **Drafting** (`strata_mtp`): auto (decide el motor) u off.
- **Thinking** ofrece low, medium, high y xhigh; Strata lee xhigh como el max de DeepSeek.
- KV Cache, Low-RAM Mode, Layer Split y Skip Rarely Used Experts no aplican y están ocultos.

<a id="limits-and-behaviour"></a>
## Límites y comportamiento

- **Una petición a la vez** (excepto [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) y [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent se fuerza a 1; las peticiones siguientes se encolan en el gate de llamaMan (Max Queue Depth, y luego 429).
- **RAM.** Strata carga 32-62 GB en RAM (`--ulimit memlock=-1` se define siempre). Un **System Memory Limit** fuerza Low-RAM mode activado (el setup de 0.2.x ve el límite del container, pero las imágenes anteriores solo leen la RAM del host); la UI avisa por debajo de ~64 GB. Desde 0.2.17, el setup deja 17 GB libres en lugar de 24 para el presupuesto de RAM de Unsloth UD-Q4_K_XL / UD-IQ4_XS, y llamaMan mueve una vez, en el siguiente arranque, los presupuestos configurados con 0.2.16 a la nueva regla.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) está desactivado por defecto desde Strata 0.2.17. Elegir un rango (7 es el «On» de Strata) decodifica más rápido, pero las respuestas difieren ligeramente del modelo completo. Se escribe en la run config del modelo en cada arranque, así que cambiarlo no requiere setup. No se ofrece para Qwen3.6-35B-A3B.
- **Conversation Cache** (`--conversation-cache-mib`) y **Conversations Kept** (`--conversation-cache-slots`). Cuando llega otra solicitud entre los turnos de una conversación, Strata aparta la conversación en la RAM para que su siguiente turno continúe en lugar de volver a leer todo el prompt. Strata calcula esa RAM por su cuenta (el 40 % de la que queda libre tras cargar, como máximo 8 GB), y una conversación que no cabe se descarta: una conversación de Qwen4-35B-A3B de 54K tokens necesita unos 1,1 GB. Vacío deja la elección a Strata (4 conversaciones); un Conversation Cache de 0 lo desactiva. Ambos se escriben en los `user_args` de la run config en cada arranque, así que cambiarlos no requiere setup. Un motor que no tiene la opción arranca sin ella, y el log de arranque lo indica.
- **Nuevo pin del Coder (0.2.17).** Strata fija ahora un nuevo shard 1 IQ1_M para el modelo Coder, del mismo tamaño que el anterior. Un Coder descargado antes por llamaMan sigue funcionando, pero setup lo reporta como «not the published file» y sirve los pesos antiguos. Para pasar a la nueva build, borra la carpeta del modelo en `MODELS_DIR/strata/`, descárgalo de nuevo y vuelve a lanzarlo.
- **Los ajustes quedan fijados en el setup de Strata.** Context / image input / KV / Low-RAM / GPU pinning se registran por modelo en el volumen de datos. llamaMan recuerda los ajustes con los que cada modelo quedó healthy por última vez y pasa `REINSTALL=1` solo cuando cambian (los archivos se reutilizan).
- **Idle timeout** funciona (sleep detiene el container; la siguiente petición lo despierta), pero un cold start tarda minutos y la petición que despierta espera por él (**Strata load timeout**, Settings → Node & limits).
- **Una instancia por modelo Strata por node** (las instancias de un modelo comparten su setup en el volumen).
- **Solo NVIDIA o AMD (ROCm).** La opción no está disponible, con la razón, en nodes Intel / Vulkan / CPU y cuando **Strata engine** (Settings → Node & limits) está off. En un cluster cada node anuncia sus motores, así que solo los nodes capaces ofrecen modelos Strata.
- llamaMan en bare-metal alcanza Strata igual que llama-server (puerto publicado en `LLAMA_HOST_ADDR`).

---

<a id="design-notes-and-verification"></a>
# Notas de diseño y verificación

Esta página cubre cómo funciona la integración, en qué depende de upstream, sus límites, y cómo verificarla en un host NVIDIA
real.

Las referencias a upstream apuntan al commit `99f3dbd` de Strata (2026-10-03).

<a id="how-it-fits"></a>
## Cómo encaja

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- El motor de una instancia es `config["engine"]`. Un valor ausente significa llama.cpp, así que cada fila de instancia
  existente, preset y etiqueta de container sigue significando lo mismo. Las configs de llama.cpp nunca se estampan con
  la clave, porque cambiaría la etiqueta `llamaman.config` del container. `tests/fixtures/llamacpp_container_spec.json`
  guarda los kwargs de `containers.run` pre-refactor para 9 configs × 5 fabricantes GPU, y `tests/test_engines.py`
  verifica que no han cambiado.
- No hace falta migración de almacenamiento. Presets e instancias son blobs JSON en ambos backends (`presets.json` /
  `state.json`, y las columnas TEXT `data` de MariaDB), así que `engine` y `strata_*` son claves aditivas.
- Cada modelo Strata es una entrada virtual, `/strata/<family>-<SIZE>` (id `strata/<family>-<SIZE>`), y es su propia
  instancia y container. Cambiar de modelos, desalojo, sueño y despertar funcionan como con los archivos GGUF.
- `_run_container` toma el `container_spec()` del motor y añade los dispositivos GPU que el motor pide. Un container
  Strata obtiene:

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images) (si no la construida, y si no una imagen Strata descargada) |
  | command | ninguna (el entrypoint solo lee variables de entorno) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (familias Flash-Next; se escribe en el `env` de la run config como `STRATA_ROUTE_TAIL_SKIP`), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept; `CONV_CACHE_SCRIPT` los escribe en los `user_args` de la run config), `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`? (solo familias con ruta propia; peticiones a la vez; el setup de Inkling-2-Mini también lo recibe como `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`, o en AMD `/dev/kfd` + `/dev/dri`, los GID render/video del host y `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)) |
  | mounts | volumen de datos → `/data`; logs; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>` (`<family>-<SIZE>` para los no-qwen; la carpeta de shards sensible a mayúsculas de setup.py) (rw), cuando llamaMan tiene shards completos, y también lo es un modelo de un solo archivo lanzado desde la biblioteca, cualquiera que sea su nombre |
  | mem_limit | de System Memory Limit (fuerza `LOW_RAM=on`) |
  | network / ports / labels | como para llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

<a id="answers-to-the-open-questions"></a>
## Respuestas a las preguntas abiertas

1. **Readiness.** `/health` responde `{"status": "ok", ..., "service": "strata"}` antes de la gate de clave API
   (`serve/server.py:2172`). El puerto HTTP solo se abre después de que el modelo se haya cargado: `serve()` corre en
   `server.py:3008`, tras arrancar el motor en `:2925`. Mientras Strata descarga o carga, las conexiones se rechazan,
   así que el health check existente de llamaMan (`status == "ok"`) no necesita caso especial. `/v1/models` devuelve una
   lista vacía mientras el modelo está descargado en modo perezoso (`server.py:2190`), así que no es buena señal de
   readiness. `/v1/status` necesita la clave API cuando hay una definida.
2. **Ajustes.** Todo se pasa como variable de entorno leída por `docker-entrypoint.sh`: `HOST`, `PORT`, `API_KEY`,
   `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION` (`:14-24`). Los argumentos de comando se ignoran,
   porque el entrypoint reconstruye `$@` (`:42`, `:65`). El GPU pinning usa numeración de container: el runtime NVIDIA (o `ROCR_VISIBLE_DEVICES` en AMD)
   renumera las GPUs del host que llamaMan adjunta, así que host `1,3` se convierte en `GPUS=0,1`. llamaMan no define
   `API_KEY`, lo cual coincide con cómo ejecuta llama-server (sin clave); su propio proxy y auth están delante.
3. **Reutilizar GGUFs en disco.** `setup.py` tiene `--gguf-dir` (`setup.py:2954`), pero el entrypoint nunca lo reenvía.
   Setup, eso sí, acepta shards completos que ya están en `/data/models/<fam tag><SIZE>/<original name>` (p. ej. `IQ3_S`, `coder-IQ1_M`; sensible a mayúsculas): los comprueba
   contra su propio directorio de tensores y los marca hechos (`setup.py:3389-3405`, "#173"). llamaMan por tanto monta
   bind su copia ahí (lectura-escritura, para las marcas `.done`), y solo cuando su propia descarga de esos shards ha
   completado. Los shards se obtienen de las revisiones de Hugging Face que Strata fija (`setup.py:65-70`, replicadas en
   `core/engines/strata.py`). La capa MTP (~5 GB) y el pack se siguen preparando dentro del container.
4. **Límite de memoria / memlock.** El setup de 0.2.x toma el menor entre `/proc/meminfo` y el límite cgroup del container
   (`setup.py` `ram_gb`). Las imágenes anteriores solo leen `/proc/meminfo`, que es el total del host, así que ahí un container
   limitado debe pedir `LOW_RAM=on` (comentario del Dockerfile en `:31`, `docs/INSTALL.md:116-118`). Sin él, setup elige
   el modo en-RAM y es probable que el container sea OOM-killed. llamaMan fuerza `LOW_RAM=on` siempre que hay un límite
   de memoria definido, y la UI avisa por debajo de 64 GB. `memlock=-1` importa porque el motor bloquea en memoria (page-lock) parte de su
   arena para DMA de GPU, y los expertos que no puede fijar pasan por copias de host más lentas (`src/prefill/prefill.cpp:110`, `:207-214`). Según el
   código fuente, un límite de memlock ausente parece una ralentización más que un fallo, pero **no pude verificarlo sin
   una GPU**. llamaMan siempre lo define.

También del código fuente: en la ruta Flash-Next, Strata sirve una petición a la vez (`server.py:1323`). El Dockerfile define `STRATA_EXECV=1`,
así que el servidor es PID 1 y `docker stop` lo alcanza. Un container detenido a mitad de descarga se reanuda desde sus
archivos `.part` en el siguiente arranque.

<a id="design-decisions"></a>
## Decisiones de diseño

- **La concurrencia se fuerza a 1** (a `strata_parallel` en una familia con ruta propia) en el lanzamiento, en la fusión de preset, en ediciones en vivo y en los presets
  guardados. El gate fuerza el proxy sidecar, así que el encolado ocurre en llamaMan (`RequestGate`), no dentro de Strata.
- **`REINSTALL` por huella digital.** Context, vision, KV, Low-RAM y GPU pinning se registran en la config por modelo de
  Strata en el volumen. `DATA_DIR/strata_setups.json` recuerda los ajustes con los que cada modelo se puso healthy por
  última vez, indexado por volumen de datos y setup tag, y `REINSTALL=1` se envía solo cuando difieren. Una huella
  desconocida (primer lanzamiento vía llamaMan, o un volumen montado a mano) también reinstala. Cuesta una pasada de setup que reutiliza los archivos.
  La huella de una familia con ruta propia también contiene la ruta, el tamaño y la hora de modificación del archivo de origen, y su setup
  reconstruye el tokenizador, para que un fine-tune diferente del mismo tamaño no se sirva con el del anterior.
- **Inkling-2-Mini también guarda `strata_parallel` en su huella**, porque su setup coloca los expertos con espacio para cada slot.
- **Una instancia viva por modelo Strata por node.** Dos instancias de un modelo ejecutarían setup sobre los mismos archivos.
- **Un lanzamiento se rechaza mientras llamaMan sigue descargando ese modelo**, para que el container no lo descargue una
  segunda vez en su volumen.
- **Los shards pre-descargados se saltan la procedencia de comprobación de actualización.** Un archivo fijo no debe "actualizarse" al `main` del repo.
- **Los modelos virtuales se listan solo donde pueden correr** (**Strata engine**, Settings → Node & limits más una GPU NVIDIA o ROCm): en `/api/models`,
  `/api/tags`, `/v1/models` y la resolución de nombres. Los escaneos de actualización y el snapshot de modelos del
  cluster siguen basándose solo en archivos. Los peers aprenden la disponibilidad de motores de `snapshot.system.engines` (anidado bajo `system`, así que peers más antiguos lo ignoran).
- **La etapa de carga** sale de los últimos 64 KB del log del container: las cabeceras `=== Step N ===` de setup, la
  línea de progreso `\r` de la descarga, y el "loading the model" del servidor. Es best-effort: si falla, simplemente no se muestra línea de etapa.
- **vLLM (#53)** sería otro `Engine`: su propia imagen, comando, puerto (`internal_port`), semántica de salud y campos
  de lanzamiento. Los sitios que asumen que ambos motores usan el puerto 8080 (los llamantes de `resolve_llama_endpoint`)
  son los que parametrizar entonces.

<a id="not-verified-without-a-gpu"></a>
## No verificado sin GPU

- Un lanzamiento Strata real, descarga del primer arranque, construcción del pack, carga y chat. Todo lo anterior se
  comprobó contra el código fuente de upstream y con tests unitarios que mockean Docker; ningún container Strata ha corrido.
- El formato exacto del log en un primer arranque real. El parser de etapas sigue la salida `step()` / `download()` de
  `setup.py` y los prints de arranque del servidor.
- El comportamiento sin `memlock=-1`, y la RAM realmente usada con `LOW_RAM=on` con un límite de container.
- El bind mount anidado (`/data/models/<tag>` sobre un volumen nombrado en `/data`) en las versiones de Docker en uso.
  Docker soporta montajes anidados, pero esto no se ha ejecutado aquí.

<a id="known-limitations"></a>
## Limitaciones conocidas

- AMD: la imagen se elige a mano (aún no se detecta la arquitectura gfx), nada comprueba antes del setup que coincida con la tarjeta, y no se detecta una run config creada por una imagen de otra variante en un volumen de datos compartido.
- El encoder de visión (mmproj) siempre lo descarga Strata mismo, al volumen.
- La propia UI web de Strata (`/`, `/settings`, `/load`, `/unload`) es alcanzable por el puerto de la instancia, pero
  llamaMan no la usa ni la gestiona. Su función de idle-unload está sin usar; el sleep de llamaMan detiene el container.
- Cambiar un ajuste registrado en el setup vuelve a ejecutar la pasada de setup de Strata en el siguiente arranque (los archivos se reutilizan).
- Un primer arranque puede tardar más que el timeout propio de un cliente HTTP (Open WebUI y otros). llamaMan sigue
  esperando hasta **Strata load timeout** (Settings → Node & limits), pero el cliente puede rendirse antes. Pre-descarga, o lanza una vez desde la UI antes de ponerlo en servicio.
- El catálogo (familias, tamaños, revisiones fijas, nombres de archivo) es un espejo del `setup.py` de Strata. Una
  familia o tamaño nuevo de upstream necesita una edición coincidente en `core/engines/strata.py`.

<a id="manual-verification-checklist-nvidia-host"></a>
## Lista de verificación manual (host NVIDIA)

Requisitos previos: un driver NVIDIA 580+, un `docker run --gpus all` funcional, 64 GB de RAM recomendados, y unos 150 GB
de disco libre.

1. **Build:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Opcionalmente
   añade `--build-arg CUDA_ARCHITECTURES=<your arch>`. O, tras el paso 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** Construye solo para las generaciones GPU de este node.
2. **Activar:** encienda **Strata engine** en **Settings → Node & limits** (no hace falta reiniciar).
   - `GET /api/engines` muestra strata `available: true`, con sus modelos (12 en la lista integrada).
   - Settings → Docker Images → *Manage Strata images* muestra `strata:latest` como **local**.
3. **Gating:** en un node sin GPU NVIDIA ni ROCm (o con **GPU type** `intel` / `vulkan` (Settings → Node & limits)), los modelos Strata no se
   listan, y `POST /api/instances` para `/strata/qwen-IQ2_XS` devuelve 400 con la razón.
4. **Lanzar desde la UI:** selecciona `strata/qwen-IQ2_XS`.
   - Los campos solo-llama.cpp están ocultos, la sección Strata se muestra, y Max Concurrent queda fijado en 1.
   - Define un límite de memoria de 32g y comprueba que aparece el aviso de por debajo de 64 GB; límpialo otra vez.
   - Lanza.
5. **Primera ejecución (descarga del container):**
   - La tarjeta de instancia muestra *setting up → downloading NN% → preparing pack → loading*.
   - El botón Logs transmite la salida del setup de Strata.
   - La tarjeta pasa a **healthy**, y `docker inspect` muestra `Ulimits: memlock -1`, las variables de entorno y el
     volumen `/data`.
6. **Chat:**
   - Por el proxy Ollama: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Por `/v1/chat/completions` en `:42069`, y directamente en el puerto de la instancia.
   - Prueba también `model: "qwen3.8-flash-next-iq2_xs"`.
   - Envía dos peticiones a la vez: la segunda se encola (la tarjeta muestra 1/1 active · 1 queued).
7. **Sleep y despertar por idle:**
   - Define Idle Timeout a 1 min (aparece el aviso de cold-start). Tras un minuto la instancia está **sleeping** y su
     container ha desaparecido.
   - La siguiente petición lo despierta (minutos) y es respondida.
   - Sin pasada de setup en el log (sin líneas `=== Step`; `REINSTALL` ausente de `docker inspect`).
8. **Cambio de ajustes:**
   - Cambia el contexto a 65536 y reinicia.
   - `docker inspect` muestra `REINSTALL=1`, y el log muestra una pasada de setup sin descarga.
   - En el siguiente reinicio, `REINSTALL` vuelve a estar ausente.
9. **Ruta de pre-descarga:**
   - Elige otro modelo (p. ej. `strata/qwen-Q2_0`) y haz clic en *Pre-download with llamaMan*.
   - La pestaña Downloads muestra la descarga de la revisión fija.
   - Lanzar durante la descarga se rechaza.
   - Tras completarse, lanza: `docker inspect` muestra `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`, y el
     log no muestra descarga de shards (solo la capa MTP y el pack).
10. **Stop / remove:** detén la instancia. El container se elimina, y Remove limpia la tarjeta.
11. **Reinicia llamaMan con una instancia Strata corriendo:**
    - Se readjunta (restore de estado), o se adopta si el estado se perdió: bórrala de `state.json` y reinicia.
    - La tarjeta muestra la insignia Strata y `strata/qwen-IQ2_XS`.
    - Las peticiones siguen funcionando.
12. **Modo bare-metal:**
    - Ejecuta llamaMan con `python app.py` (`LLAMAMAN_IN_DOCKER=false`) y repite 4-6.
    - llamaMan alcanza el puerto publicado en `LLAMA_HOST_ADDR`.
13. **Cluster:**
    - Añade un peer que no pueda ejecutar Strata (sin GPU NVIDIA ni ROCm). Los modelos Strata aparecen para el node
      capaz solo cuando es el Target node.
    - Lanzar en el peer capaz desde la UI del otro node funciona.
14. **llama.cpp sin afectar:** lanza un modelo GGUF como siempre.
    - La línea de comando (Args de `docker inspect`) coincide con una de antes de la actualización.
    - Los presets guardados antes de la actualización se cargan y lanzan sin cambios.
