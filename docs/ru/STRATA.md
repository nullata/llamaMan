# Движок Strata

> **Примечание:** это перевод, он может отставать от [английской версии](../en/STRATA.md), которая является основной.

*(opt-in, NVIDIA или AMD)* [Strata](https://github.com/Niko1221/Strata) гоняет семейство mixture-of-experts Qwen3.8-Flash-Next (и его варианты Coder, Swift 1.5 и Unsloth), Qwen3.6-35B-A3B и Inkling-2-Mini на потребительских NVIDIA или AMD (ROCm) GPU плюс системной RAM. llamaMan умеет запускать, мониторить, проксировать, укладывать в сон/будить и останавливать Strata-инстансы рядом с llama.cpp. Поведение llama.cpp не меняется: слой движков (`core/engines/`) сохраняет запуск llama.cpp побайтово идентичным (snapshot-тесты).

## Содержание

- [Начало работы](#getting-started) · [Qwen3.6-35B-A3B и файнтюны](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash и Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Ограничения и поведение](#limits-and-behaviour) · [Заметки по дизайну и проверка](#design-notes-and-verification)

<a id="getting-started"></a>
## Начало работы

**1. Достаньте образ.** Для AMD см. [AMD (ROCm)](#amd-rocm) ниже. Для NVIDIA (хосту нужен NVIDIA драйвер **580+**, т.е. CUDA 13, и NVIDIA Container Toolkit). После включения Strata (шаг 2) либо подтяните доверенный по имени в **Settings → Docker Images** (движок *Strata* в строке pull), либо воспользуйтесь **Pull repo & build latest**, что скачивает репозиторий в `STRATA_SRC_DIR` и собирает **Built image name** через Docker-сокет для GPU-поколений узла (считываются из драйвера; всех поддерживаемых, если это не удаётся), либо соберите вручную:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

Upstream публикует по одному ROCm-образу на семейство GPU. Подтяните образ для своей карты в **Settings → Docker Images** (движок *Strata*) или задайте его как **Default Strata image**:

| Карта | Образ |
|---|---|
| Серия RX 9000, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| Серия RX 7000 (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- Узел должен работать в режиме ROCm: определён по AMD-карте или **GPU type** `rocm` (Settings → Node & limits). С **GPU type** `vulkan` Strata отклоняется, потому что режим Vulkan не пробрасывает `/dev/kfd`. Задайте **GPU type** `rocm` и тогда, когда рядом с AMD-картой стоит Intel iGPU.
- *Pull repo & build latest* скрыт на AMD-узлах: Dockerfile репозитория собирает только CUDA-движок.
- Один образ содержит одно семейство GPU, поэтому узлу с картами двух семейств (например, RX 7900 XTX + RX 9070) нужно закрепить **GPU Devices** за одним семейством.
- У RX 6000 (RDNA 2) и 780M нет опубликованного образа, они не поддерживаются.
- Пока не проверено на AMD-железе; пожалуйста, сообщайте, что работает.

**2. Включите** на узле llamaMan: включите **Strata engine** в **Settings → Node & limits**. Затем Settings → Docker Images показывает карточку Strata: загруженные образы Strata, собранный (скачанный и собранный коммиты, кнопка сборки) и их автообновление. Форма запуска предлагает Strata, как только один из них есть на узле.

**3. Запуск.** Библиотека моделей получает по одной виртуальной записи на семейство × размер: `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(experimental)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Каждая — отдельный инстанс и контейнер, поэтому переключение моделей работает как у llama.cpp: запустите или разбудите другой инстанс, с обычными правилами [вытеснения](MODELS.md#model-eviction) (Strata-инстанс — одна chat-модель). Записи также появляются в `/api/tags` и `/v1/models`, и запросы могут использовать id (`strata/qwen-IQ2_XS`, любой регистр, `:tag` игнорируется) или собственное обслуживаемое имя Strata (`qwen3.8-flash-next-iq2_xs`).

Форма запуска скрывает поля только для llama.cpp (GPU layers, MoE, threads, parallel, KV types, flash attention, spec decoding, mmproj, DRY, extra args) и показывает **Image Input** (no / GPU / CPU), **KV Cache** (дефолт Strata int8, `int8`, `q4_0`, `k8v4`) и **Low-RAM Mode** (auto / on / off). API отвергает поля только для llama.cpp, заданные для Strata-модели.

Выпадающий список **Inference Engine** предлагает Strata для файла, который Strata может запустить (один из её файлов моделей или файнтюн Qwen3.6-35B-A3B, помеченный в библиотеке значком *Strata*), на узле, который может запускать Strata и имеет её образ. Когда модель не выбрана, Strata доступна свободно, а кнопка **Models** рядом открывает каталог, готовый к загрузке. Strata неактивна (серая), пока выбрана модель, которую она не может запустить, - кликните по этой модели ещё раз, чтобы снять выбор (форма запуска вернётся в состояние без модели), и опция освободится. Файл `.strata` от Inkling-2-Mini тоже показывается в библиотеке, и Strata — его единственный движок: при его выборе выбирается Strata, а llama.cpp становится серым.

**Первый старт.** Для семейств Flash-Next Strata скачивает ~58-111 ГБ, готовит свой "pack" и тянет свой MTP-слой до того, как сервер откроет порт ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) меньше и обходится без MTP-слоя); последующие старты сразу идут в загрузку (1-3 минуты). Карточка инстанса показывает *setting up → downloading (с %) → preparing pack → loading*, разобранные из лога контейнера, а кнопка Logs стримит лог. Два способа скачать:

- **Пусть скачает Strata** в свой том `/data` (по умолчанию).
- **Предварительно скачать через llamaMan** (кнопка в секции Strata, или `POST /api/engines/strata/download`): обычная запись во вкладке Downloads (прогресс, пауза/продолжение, ретраи, HF-токены, лимиты скорости), которая тянет шарды из ревизии Hugging Face, закрепленной Strata, в `MODELS_DIR/strata/<tag>/`. По завершении они bind-монтируются в контейнер, и setup Strata использует их вместо скачивания. Запуск отвергается, пока та загрузка ещё идёт. MTP-слой (~5 ГБ) и pack по-прежнему готовит Strata при первом старте.

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B и файнтюны

У Qwen3.6-35B-A3B собственный путь движка в Strata, и это один файл GGUF, без pack и отдельного MTP-слоя.

| Размер | Загрузка | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Файнтюны работают.** Любой одиночный GGUF в библиотеке моделей может работать на Strata, если его имя заканчивается одним из этих размеров и при этом имя содержит `35B-A3B` либо архитектура файла — `qwen35moe`. llamaMan монтирует его под опубликованным именем, а Strata предупреждает о другой сборке, но не отказывает. Клиенты обращаются к нему как `strata/qwen36-<size>`, как `qwen3.6-35b-a3b-<size>` или через имя группы очереди, но не по собственному имени файнтюна.

- **Запросы одновременно.** Поле **Requests at Once** в форме запуска (`strata_parallel`, от 1 до 8, по умолчанию 1) задаёт, сколько запросов выполняется вместе, и Max Concurrent следует за ним. Каждый дополнительный слот отнимает у экспертов около 1.5 ГБ VRAM при контексте 32K, а на картах 12 или 16 ГБ в гибридном режиме больше слотов замедляет каждый запрос. Изменение не требует нового setup.
- **Контекст** ограничен 262144 токенами — обученной длиной модели.
- **Изображения пока отключены.** Его кодировщик изображений ещё не скачивается и не монтируется.
- **Один GPU.** На этом пути Strata использует только первый GPU. KV Cache, Low-RAM Mode и Layer Split не применяются и скрыты.
- **Смена файла запускает setup заново.** Два файла одного размера делят один id модели, один конфиг запуска и один токенизатор на томе. Запуск другого файла выполняет setup и пересобирает токенизатор, и они не могут работать бок о бок на одном узле.
- **Старые образы.** Если в движке образа нет этого семейства, setup останавливается, а карточка инстанса предлагает обновить образ.

## Inkling-2-Mini

Strata запускает Inkling-2-Mini от Thinking Machines (26.4B-A3.4B) на собственном движке (`strata-inkling`, в `shapes/inkling2` образа). Каждый размер — один файл, смонтированный под опубликованным именем, как у Qwen3.6-35B-A3B. llamaMan показывает размеры, которые перечисляет `setup.py` образа (`INKLING_FAMILIES`):

| Размеры | Источник | Загрузка |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Собственные сборки `.strata` от Strata (`strata-engine/Inkling-2-Mini-Strata`), со встроенным DSpark drafter | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | GGUF от Unsloth (`unsloth/Inkling-2-Mini-GGUF`, на коммите, который закрепляет Strata) | 7.8-22.9 GB |

Скачайте размер из каталога **Models**, затем запустите его из библиотеки моделей. Файлы `.strata` показываются там с бейджем *STRATA* и запускаются только на Strata. Клиенты обращаются к нему как `strata/inkling-2-mini-<size>` или `inkling-2-mini-<size>`.

- **Запросы одновременно:** от 1 до 64. Setup размещает экспертов с местом под столько слотов, поэтому изменение значения снова запускает setup.
- **Контекст:** до 1M токенов (меню setup: 8K-256K).
- **Изображения:** setup скачивает читатель `Inkling-2-Mini-Vision.strata` (0.64 ГБ) в том данных при первом включении изображений. Файлы `mmproj` от Unsloth — проекторы llama.cpp, которые движок Strata прочитать не может.
- **Drafting для размеров GGUF выключен.** llamaMan скачивает только файл модели, а setup делает drafting только когда рядом лежит файл DSpark drafter. Сборки `.strata` несут drafter внутри файла.
- KV Cache, Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

## Qwen4-35B-A3B

Strata запускает Qwen4-35B-A3B от Qwen на собственном движке (`strata-q4-lite`, Strata 0.2.26 и новее). llamaMan показывает сборки, которые перечисляет `setup.py` образа (`QWEN4_FAMILIES`):

| Сборка | Для | Загрузка | RAM |
|---|---|---|---|
| `Compact` | карты на 12-16 ГБ | 23.5 GB | 24 GB |
| `Balanced` | карты на 24 ГБ | 34.7 GB | 35 GB |
| `Ultra` | карты от 32 ГБ | 40.1 GB | 40 GB |

Каждая сборка — один файл `.strata`, и setup читает также файлы рядом с ним: таблицу PLE (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11,5 ГБ), MTP-сайдкар, файл Loop и токенизатор. Загрузка сборки из каталога **Models** скачивает их все в `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` одной загрузкой (размеры выше их включают), и llamaMan монтирует эту папку. Таблица PLE не показывается в библиотеке моделей. Файл сборки, в папке которого нет одного из них, при запуске отклоняется. Клиенты обращаются к модели как `strata/qwen4-35b-a3b-<build>` или `qwen4-35b-a3b-<build>`.

- **KV Cache** (`strata_kv`): int8 (по умолчанию), k8v4 (примерно на 23% меньше) или q4_0 (примерно на 45% меньше). Меньший формат уменьшает и каждый разговор в Conversation Cache ценой чуть менее точных ответов.
- **Drafting** (`strata_mtp`): auto (движок решает по карте), on или off.
- **Loop** (`strata_loop`): по умолчанию выключен. Модель проходит каждое слово дважды: медленнее, но ответы лучше и с гораздо меньшим размышлением. Пока Loop включён, MTP выключен.
- Изменение любой из трёх настроек заново запускает setup. У каждой есть и **Image default**, значение формы по умолчанию: llamaMan не передаёт флаг, и выбирает setup образа (указанные здесь значения по умолчанию).
- **Thinking** (`thinking_override`, настройка llamaMan для любой модели) предлагает уровни этой модели: off / low / high / x-high. Изменение действует со следующего запроса, без setup. Thinking Effort (`strata_effort`), сохранённый старой версией, остаётся уровнем Thinking.
- **Один запрос за раз.** **Контекст:** до 512K токенов.
- **Изображения выключены.** Движок пока не читает изображения со сборками `.strata`.
- **GGUF-сборки Unsloth** (`UD-Q4_K_XL` 36,2 ГБ, `UD-IQ4_XS` 32,0 ГБ, `UD-IQ3_XXS` 28,7 ГБ, оба шарда каждой) загружаются из каталога или запускаются из библиотеки. При первом запуске setup готовит их для движка и записывает около 20-27 ГБ (trunk-представление, pack и MTP-драфтер, который он скачивает из репозитория Qwen) в `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, так что следующие запуски их переиспользуют. Ваши файлы только проверяются и никогда не изменяются. Контекст до 1M токенов; без Loop (его файла нет в репозитории Unsloth).
- **Сборки из других репозиториев** (23, от 23,1 до 60,0 ГБ): файлы GSQ-RCO от ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), abliterated-версии `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` и `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, Swift-версии ukisai (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) и Uncensored-версии AtomicChat (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). Загрузка берёт первый файл сборки из её репозитория, на коммите, который фиксирует Strata, а таблицу слов — из репозитория Unsloth. Таблица сохраняется рядом с первым файлом как `<file>-00002-of-00002.gguf`, поэтому библиотека показывает одну модель, а llamaMan монтирует её для setup под собственным именем таблицы. Каждая сборка хранит свою копию таблицы (11,5 до 21,8 ГБ). Setup готовит их так же, как сборки Unsloth.
- **Пока не показываются:** таблица PLE Q8_0. Лог llamaMan называет семейства, которые есть в образе, но не поддерживаются llamaMan.
- Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash и Ling-3.2-Air

Strata запускает Hy4.1-Flash от Tencent и Ling-3.2-Air от inclusionAI (104B-A7.4B) на собственных движках. llamaMan показывает сборки, которые перечисляет `setup.py` образа (`HY4_FAMILIES`, `LING32_FAMILIES`):

| Модель | Сборка | Загрузка |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172,8 до 197,1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127,8 до 170,0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93,6 до 124,3 GB |
| Ling-3.2-Air | `SQ-96` | 88,7 GB |

Каждое семейство хранит свои сборки в одной папке, `MODELS_DIR/strata/hy4-flash/` или `MODELS_DIR/strata/ling-3.2-air/`, и llamaMan монтирует эту папку. Клиенты обращаются к ним как `strata/hy4-flash-<build>` и `strata/ling-3.2-air-SQ-96`.

- **Hy4.1-Flash** (Strata 0.2.44 и новее): одна загрузка на сборку скачивает каждый её файл из своего репозитория: файл модели (у сборок AngelSlim и Xylolabs из двух частей) из `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` или `Xylolabs/Hy4.1-flash-GGUF`, драфтер DFly2.1 из `strata-engine/Hy4.1-Flash-Strata` (у сборки GSQ-RCO — из репозитория ISTA-DASLab) и модуль чтения изображений из репозитория ISTA-DASLab. Сборка GSQ-RCO во время ответа также читает с SSD файл Engram размером 126,7 ГБ (`Hy4.1-flash-Engram-BF16.gguf`); сборки GSQ-RCO делят его, поэтому следующая его сохраняет. У сборок AngelSlim одна и та же вторая часть (63,4 ГБ), у сборок Xylolabs тоже (35,6 ГБ), но каждая сборка скачивает свою копию: setup читает из папки только собственные файлы сборки. Контекст до 1M токенов. Изображения работают (`strata_vision`). **Drafting** (`strata_mtp`): auto или off.
- **Сборки Hy4.0** (`SQ-64`, `SQ-96`, `SQ-128`, файлы `.strata`) теперь в `legacy_models` таблицы. Setup по-прежнему их запускает, поэтому узел, где такая сборка уже есть, видит её в списке вместе с её файлом Engram (`Hy4-Flash-Engram-Q8.strata`); для загрузки они больше не предлагаются. Контекст до 128K токенов; изображения выключены.
- Файл модели **Ling-3.2-Air** хранится на Hugging Face в двух частях. Загрузка скачивает по одной части, дописывает её в файл и удаляет, поэтому на пике диску нужно около 130 ГБ. MTP-сайдкар и файл Vision загружаются вместе с ним. Контекст до 256K токенов; изображения работают (`strata_vision`).
  - **Thinking** (`strata_thinking`): по умолчанию выключено. Запрос всё равно может попросить обратное.
  - **Drafting** (`strata_mtp`): auto (решает движок), on или off.
  - **Memory Tier** (`strata_tier`): auto, A (всё в видеопамяти, карта примерно на 88 ГБ), B (самые используемые эксперты в видеопамяти, остальное в RAM) или C (часть в RAM, остальное читается с SSD, медленно).
  - Изменение любого из трёх запускает setup заново. У каждой есть и **Image default**, значение формы по умолчанию: llamaMan не передаёт флаг, и выбирает setup образа (указанные здесь значения по умолчанию).
- **Один запрос за раз.** Файлы Engram, MTP и Vision не показываются в библиотеке моделей, а сборка, в папке которой нет одного из них, отклоняется при запуске.
- KV Cache, Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata запускает Muse-Glimmer 1.5 30B от Meta, плотную модель, которая читает и изображения, на собственном движке (`strata-glimmer`, Strata 0.2.44 и новее). llamaMan показывает каждую сборку, которую перечисляет `setup.py` образа (`GLIMMER_FAMILIES`), включая расширенные. Каждая сборка — один GGUF из одного из этих репозиториев, на коммите, который закрепляет Strata:

| Сборки | Репозиторий |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | репозитории CHiPS-Abliterated от Kujirachan |

- **Одна загрузка на сборку** скачивает файл модели, драфтер DFlash-2 (около 1,6 ГБ) и модуль чтения изображений (около 2 ГБ), каждый из своего репозитория (драфтер сборки Unsloth берётся из репозитория ISTA-DASLab). Вместе со всеми тремя сборка занимает примерно от 14 до 59 ГБ.
- Все сборки лежат в `MODELS_DIR/strata/glimmer/`, которую llamaMan монтирует; вторая сборка оставляет драфтер и модуль чтения изображений, которые уже там. Клиенты обращаются к ним как `strata/glimmer-<build>`.
- Контекст до 1M токенов. Изображения работают (`strata_vision`).
- **Requests at Once** (`strata_parallel`): от 1 до 64. Setup планирует под них память, поэтому новое число запускает setup заново.
- **Drafting** (`strata_mtp`): auto (решает движок), on или off.
- **Thinking** предлагает уровни Glimmer: low, medium, high и xhigh (по умолчанию в Strata). Варианта off нет: Strata считает его low.
- KV Cache, Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata запускает NemoChonk-Nano-95B-A7B от Mistral AI (Mistral 5 Nano), который читает и изображения, на собственном движке (`strata-nemochonk`, Strata 0.2.44 и новее). llamaMan показывает сборки, которые перечисляет `setup.py` образа (`NEMOCHONK_FAMILIES`):

| Сборки | Репозиторий | Загрузка |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31,0 до 42,8 ГБ |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53,6 ГБ, 41,0 ГБ |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53,6 ГБ, 41,0 ГБ |

- **Одна загрузка на сборку** скачивает файл модели из её репозитория, а из `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` — модуль чтения изображений (около 1,7 ГБ), драфтер DMTP5 (около 1,1 ГБ) и файлы токенизатора, которые, как и в репозитории, кладутся в `tokenizer/` в папке. Репозиторий сборки CHiPS хранит её файл под именем официальной сборки; llamaMan сохраняет его под собственным именем, поэтому он никогда не заменяет официальную сборку.
- Все сборки лежат в `MODELS_DIR/strata/nemochonk/`, которую llamaMan монтирует; вторая сборка оставляет файлы, которые уже там. Клиенты обращаются к ним как `strata/nemochonk-<build>`.
- Официальный репозиторий берётся с `main`; репозитории GSQ-RCO и CHiPS — на коммитах, которые закрепляет Strata.
- Контекст до 1M токенов. Изображения работают (`strata_vision`). По одному запросу за раз.
- **Drafting** (`strata_mtp`): auto (решает движок), on или off.
- **Thinking** предлагает low, high и xhigh; Strata читает xhigh как max у NemoChonk.
- GGUF от сообщества, которые таблица тоже перечисляет, не предлагаются.
- KV Cache, Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata запускает DeepSeek-V4.1-Flash-1214, который читает и изображения, на собственном движке (`strata-dsv41`, Strata 0.2.44 и новее). llamaMan показывает сборки, которые перечисляет `setup.py` образа (`DSV41_FAMILIES`):

| Сборки | Репозиторий | Загрузка |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223,5 до 258,4 ГБ с Engram IQ4_NL |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315,9 до 350,9 ГБ с Engram MXFP8 |

- **Одна загрузка на сборку** скачивает её пять частей, драфтер DSpark-3 (около 8,5 ГБ) и модуль чтения изображений из `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, а также таблицу Engram в формате, выбранном рядом с кнопкой Download: IQ4_NL (один GGUF около 111 ГБ, по умолчанию) или MXFP8 (два последних safetensors из `deepseek-ai/DeepSeek-V4.1-Flash-1214`, около 203 ГБ). Setup берёт тот, что лежит в папке; для запуска хватает одного.
- Все сборки лежат в `MODELS_DIR/strata/deepseek41/`, которую llamaMan монтирует; вторая сборка оставляет файлы, которые уже там, и Engram тоже. Клиенты обращаются к ним как `strata/deepseek41-<build>`; Strata отдаёт их как `deepseek-v4.1-flash-<build>`.
- Оба репозитория отслеживаются на `main`.
- Контекст до 1M токенов. Изображения работают (`strata_vision`). До 8 запросов одновременно (`strata_parallel`); setup планирует под них память, поэтому новое число заново запускает setup.
- **Drafting** (`strata_mtp`): auto (решает движок) или off.
- **Thinking** предлагает low, medium, high и xhigh; Strata читает xhigh как max DeepSeek.
- KV Cache, Low-RAM Mode, Layer Split и Skip Rarely Used Experts не применяются и скрыты.

<a id="limits-and-behaviour"></a>
## Ограничения и поведение

- **Один запрос за раз** (кроме [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) и [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent принудительно 1; дальнейшие запросы встают в гейт llamaMan (Max Queue Depth, затем 429).
- **RAM.** Strata загружает 32-62 ГБ в RAM (`--ulimit memlock=-1` ставится всегда). **System Memory Limit** принудительно включает Low-RAM режим (setup 0.2.x видит лимит контейнера, но более старые образы читают только RAM хоста); UI предупреждает ниже ~64 ГБ. Начиная с 0.2.17, setup оставляет свободными 17 ГБ вместо 24 для RAM-бюджета Unsloth UD-Q4_K_XL / UD-IQ4_XS, и llamaMan один раз, при следующем запуске, переводит бюджеты, настроенные под 0.2.16, на новое правило.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) выключен по умолчанию начиная со Strata 0.2.17. Выбранный ранг (7 — это «On» в Strata) ускоряет декодирование, но ответы немного отличаются от полной модели. Значение записывается в run config модели при каждом запуске, поэтому его изменение не требует нового setup. Для Qwen3.6-35B-A3B не предлагается.
- **Conversation Cache** (`--conversation-cache-mib`) и **Conversations Kept** (`--conversation-cache-slots`). Когда между ходами разговора приходит другой запрос, Strata откладывает разговор в RAM, чтобы его следующий ход продолжился, а не читал весь prompt заново. Strata сама определяет объём этой RAM (40% свободной после загрузки, не более 8 GB), а разговор, который не помещается, отбрасывается: разговору Qwen4-35B-A3B на 54K токенов нужно около 1,1 GB. Пустое значение оставляет выбор за Strata (4 разговора); Conversation Cache 0 выключает его. Оба значения записываются в `user_args` run config при каждом запуске, поэтому их изменение не требует setup. Движок без этой опции запускается без неё, и лог запуска об этом сообщает.
- **Новый пин Coder (0.2.17).** Strata теперь закрепляет для модели Coder новый шард 1 IQ1_M того же размера, что и старый. Скачанный ранее через llamaMan Coder продолжает работать, но setup сообщает «not the published file» и использует старые веса. Чтобы перейти на новую сборку, удалите папку модели в `MODELS_DIR/strata/`, скачайте её заново и перезапустите.
- **Настройки запекаются в setup Strata.** Context / image input / KV / Low-RAM / закрепление GPU записываются по моделям на томе данных. llamaMan помнит настройки, с которыми каждая модель последний раз стала healthy, и передаёт `REINSTALL=1` только при их изменении (файлы переиспользуются).
- **Idle timeout** работает (сон останавливает контейнер; следующий запрос будит), но холодный старт занимает минуты, и будящий запрос ждёт (**Strata load timeout**, Settings → Node & limits).
- **Один инстанс на Strata-модель на узел** (инстансы одной модели делят её setup на томе).
- **Только NVIDIA или AMD (ROCm).** Опция недоступна, с указанием причины, на Intel / Vulkan / CPU узлах и когда **Strata engine** (Settings → Node & limits) выкл. В кластере каждый узел рекламирует свои движки, поэтому Strata-модели предлагают только способные узлы.
- llamaMan в bare-metal режиме обращается к Strata так же, как к llama-server (опубликованный порт на `LLAMA_HOST_ADDR`).

---

<a id="design-notes-and-verification"></a>
# Заметки по дизайну и проверка

Эта страница описывает, как устроена интеграция, на что она опирается в upstream, её ограничения и как проверить её на настоящем NVIDIA
хосте.

Ссылки на upstream указывают на коммит Strata `99f3dbd` (2026-10-03).

<a id="how-it-fits"></a>
## Как это устроено

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- Движок инстанса — это `config["engine"]`. Отсутствие значения означает llama.cpp, поэтому каждая существующая строка инстанса,
  пресет и метка (label) контейнера значат по-прежнему то же, что значили. Конфигурации llama.cpp никогда не помечаются этим ключом, потому что это
  изменило бы метку `llamaman.config` контейнера. `tests/fixtures/llamacpp_container_spec.json` хранит
  kwargs `containers.run` до рефакторинга для 9 конфигураций × 5 вендоров GPU, и `tests/test_engines.py` проверяет, что они
  не изменились.
- Миграция хранилища не нужна. Пресеты и инстансы — JSON-блобы в обоих бэкендах (`presets.json` /
  `state.json`, и TEXT-колонки `data` MariaDB), поэтому `engine` и `strata_*` — аддитивные ключи.
- Каждая Strata-модель — виртуальная запись, `/strata/<family>-<SIZE>` (id `strata/<family>-<SIZE>`), и это отдельный
  инстанс и контейнер. Переключение моделей, вытеснение, сон и пробуждение работают так же, как для GGUF-файлов.
- `_run_container` берёт `container_spec()` движка и добавляет GPU-устройства, которые движок запрашивает. Strata-
  контейнер получает:

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images) (иначе собранный, затем подтянутый Strata-образ) |
  | command | нет (entrypoint читает только переменные окружения) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (семейства Flash-Next; записывается в `env` run config как `STRATA_ROUTE_TAIL_SKIP`), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept; `CONV_CACHE_SCRIPT` записывает их в `user_args` run config), `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`? (только семейства с собственным путём; запросы одновременно; setup Inkling-2-Mini также получает его как `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`, а на AMD `/dev/kfd` + `/dev/dri`, render/video GID хоста и `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)) |
  | mounts | том данных → `/data`; логи; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>` (`<family>-<SIZE>` для не-qwen; чувствительная к регистру папка шардов setup.py) (rw), когда llamaMan держит полные шарды, а также однофайловая модель, запущенная из библиотеки, как бы она ни называлась |
  | mem_limit | из System Memory Limit (принудительно `LOW_RAM=on`) |
  | network / ports / labels | как для llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

<a id="answers-to-the-open-questions"></a>
## Ответы на открытые вопросы

1. **Готовность.** `/health` отвечает `{"status": "ok", ..., "service": "strata"}` до гейта API-ключа
   (`serve/server.py:2172`). HTTP-порт открывается только после загрузки модели: `serve()` выполняется на
   `server.py:3008`, после старта движка на `:2925`. Пока Strata скачивает или загружает, соединения отклоняются, поэтому
   существующая health-проверка llamaMan (`status == "ok"`) не требует специального случая. `/v1/models` возвращает пустой
   список, пока модель не загружена в lazy-режиме (`server.py:2190`), поэтому это не хороший сигнал готовности.
   `/v1/status` требует API-ключ, когда тот задан.
2. **Настройки.** Всё передаётся переменными окружения, которые читает `docker-entrypoint.sh`: `HOST`, `PORT`, `API_KEY`,
   `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION` (`:14-24`). Аргументы команды игнорируются,
   потому что entrypoint пересобирает `$@` (`:42`, `:65`). Закрепление GPU использует контейнерную нумерацию: NVIDIA runtime (или `ROCR_VISIBLE_DEVICES` на AMD)
   перенумеровывает хост-GPU, которые подключает llamaMan, поэтому хостовые `1,3` становятся `GPUS=0,1`. llamaMan не задаёт `API_KEY`, что
   совпадает с тем, как он гоняет llama-server (без ключа); его собственный прокси и auth стоят спереди.
3. **Переиспользование GGUF на диске.** У `setup.py` есть `--gguf-dir` (`setup.py:2954`), но entrypoint его никогда не передаёт.
   Setup, впрочем, принимает целые шарды, уже лежащие в `/data/models/<fam tag><SIZE>/<original name>` (например `IQ3_S`, `coder-IQ1_M`; чувствительно к регистру): он проверяет каждый
   против своего каталога тензоров и помечает готовым (`setup.py:3389-3405`, "#173"). Поэтому llamaMan bind-монтирует
   свою копию туда (чтение-запись, ради меток `.done`), и только когда собственное скачивание тех шардов завершено.
   Шарды тянутся из ревизий Hugging Face, закрепленных Strata (`setup.py:65-70`, продублировано в
   `core/engines/strata.py`). MTP-слой (~5 ГБ) и pack по-прежнему готовятся внутри контейнера.
4. **Лимит памяти / memlock.** Setup 0.2.x берёт меньшее из `/proc/meminfo` и cgroup-лимита контейнера
   (`setup.py` `ram_gb`). Более старые образы читают только `/proc/meminfo`, а это полный объём хоста, поэтому там контейнеру с лимитом
   нужно просить `LOW_RAM=on` (комментарий в Dockerfile на `:31`, `docs/INSTALL.md:116-118`). Без этого setup выбирает
   in-RAM режим, и контейнер, скорее всего, убьёт OOM. llamaMan принудительно ставит `LOW_RAM=on`, когда задан лимит памяти,
   и UI предупреждает ниже 64 ГБ. `memlock=-1` важен, потому что движок page-lock'ит часть своей арены для GPU DMA,
   а эксперты, которые не удаётся закрепить, идут через более медленные копии по хосту (`src/prefill/prefill.cpp:110`, `:207-214`). По
   исходнику, отсутствующий лимит memlock выглядит как замедление, а не отказ, но **без GPU
   я это проверить не смог**. llamaMan ставит его всегда.

Также из исходника: на пути Flash-Next Strata обслуживает один запрос за раз (`server.py:1323`). Dockerfile задаёт `STRATA_EXECV=1`,
так что сервер — PID 1, и `docker stop` доходит до него. Контейнер, остановленный посреди скачивания, продолжает со своих `.part`
файлов при следующем старте.

<a id="design-decisions"></a>
## Проектные решения

- **Параллелизм принудительно 1** (`strata_parallel` у семейства с собственным путём) при запуске, при слиянии пресета, при живых правках пресета и в сохранённых пресетах. Гейт
  принуждает sidecar-прокси, поэтому очередь происходит в llamaMan (`RequestGate`), а не внутри Strata.
- **`REINSTALL` по отпечатку.** Context, vision, KV, Low-RAM и закрепление GPU записываются в по-модельный конфиг Strata
  на томе. `DATA_DIR/strata_setups.json` помнит настройки, с которыми каждая модель последний раз стала healthy,
  с ключом по тому данных и тегу setup, и `REINSTALL=1` отправляется только при расхождении. Неизвестный отпечаток (первый
  запуск через llamaMan, или том, настроенный руками) тоже переустанавливает. Это стоит один проход setup, переиспользующий файлы.
  Отпечаток семейства с собственным путём также содержит путь, размер и время изменения исходного файла, а его setup
  пересобирает токенизатор, чтобы другой файнтюн того же размера не обслуживался с токенизатором предыдущего.
- **Отпечаток Inkling-2-Mini также хранит `strata_parallel`**, потому что его setup размещает экспертов с местом под каждый слот.
- **Один живой инстанс на Strata-модель на узел.** Два инстанса одной модели гоняли бы setup по одним и тем же файлам.
- **Запуск отвергается, пока llamaMan ещё скачивает эту модель**, чтобы контейнер не скачал её второй раз в свой
  том.
- **Предварительно скачанные шарды пропускают provenance проверки обновлений.** Закреплённый файл нельзя "обновить" до `main` репозитория.
- **Виртуальные модели перечисляются только там, где могут работать** (**Strata engine**, Settings → Node & limits плюс NVIDIA или ROCm GPU): в `/api/models`,
  `/api/tags`, `/v1/models` и разрешении имён. Сканы обновлений и кластерный снимок моделей остаются только по файлам. Пиры
  узнают доступность движков из `snapshot.system.engines` (вложены в `system`, поэтому старые пиры их игнорируют).
- **Стадия загрузки** берётся из последних 64 КБ лога контейнера: заголовки setup `=== Step N ===`, строка прогресса
  скачивания с `\r` и "loading the model" сервера. Это best-effort: при неудаче строка стадии просто не показывается.
- **vLLM (#53)** был бы ещё одним `Engine`: свой образ, команда, порт (`internal_port`), семантика здоровья и
  поля запуска. Места, предполагающие, что оба движка используют порт 8080 (вызывающие `resolve_llama_endpoint`), — именно их
  тогда нужно будет параметризовать.

<a id="not-verified-without-a-gpu"></a>
## Не проверено без GPU

- Настоящий запуск Strata, скачивание при первом запуске, сборка pack, загрузка и chat. Всё выше сверялось с исходником
  upstream и юнит-тестами, мокающими Docker; ни один Strata-контейнер не запускался.
- Точный формат лога при настоящем первом старте. Парсер стадий следует выводу `step()` / `download()` из `setup.py`
  и startup-печатям сервера.
- Поведение без `memlock=-1` и RAM, реально используемая при `LOW_RAM=on` с контейнерным лимитом.
- Вложенное bind-монтирование (`/data/models/<tag>` поверх именованного тома в `/data`) на используемых версиях Docker. Docker
  вложенные монтирования поддерживает, но здесь это не прогонялось.

<a id="known-limitations"></a>
## Известные ограничения

- AMD: образ выбирается вручную (определения gfx-архитектуры пока нет), ничто не проверяет перед setup, подходит ли он к карте, а run config, созданный образом другого варианта на общем томе данных, не распознаётся.
- Vision-энкодер (mmproj) всегда скачивает сам Strata, в том.
- Собственный веб-UI Strata (`/`, `/settings`, `/load`, `/unload`) достижим через порт инстанса, но llamaMan его
  не использует и не управляет им. Его idle-unload функция не используется; сон llamaMan вместо этого останавливает контейнер.
- Смена настройки, записываемой в setup, перезапускает проход setup Strata при следующем старте (файлы переиспользуются).
- Первый старт может длиться дольше таймаута самого HTTP-клиента (Open WebUI и другие). llamaMan продолжает ждать до
  **Strata load timeout** (Settings → Node & limits), но клиент может сдаться первым. Предварительно скачайте, или запустите один раз из UI, прежде чем открывать его клиентам.
- Каталог (семейства, размеры, закрепленные ревизии, имена файлов) — зеркало `setup.py` Strata. Новое upstream-семейство
  или размер требует парной правки в `core/engines/strata.py`.

<a id="manual-verification-checklist-nvidia-host"></a>
## Чек-лист ручной проверки (хост NVIDIA)

Предпосылки: NVIDIA драйвер 580+, работающий `docker run --gpus all`, рекомендовано 64 ГБ RAM и около 150 ГБ
свободного диска.

1. **Сборка:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Опционально
   добавьте `--build-arg CUDA_ARCHITECTURES=<your arch>`. Или, после шага 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** Собирает только для GPU-поколений этого узла.
2. **Включение:** включите **Strata engine** в **Settings → Node & limits** (перезапуск не нужен).
   - `GET /api/engines` показывает strata `available: true`, с его моделями (12 во встроенном списке).
   - Settings → Docker Images → *Manage Strata images* показывает `strata:latest` как **local**.
3. **Гейтинг:** на узле без NVIDIA и без ROCm GPU (или с **GPU type** `intel` / `vulkan` (Settings → Node & limits)) Strata-модели не
   перечисляются, а `POST /api/instances` для `/strata/qwen-IQ2_XS` возвращает 400 с причиной.
4. **Запуск из UI:** выберите `strata/qwen-IQ2_XS`.
   - Поля только для llama.cpp скрыты, секция Strata показана, и Max Concurrent зафиксирован на 1.
   - Задайте лимит памяти 32g и проверьте, что предупреждение ниже 64 ГБ появилось; снова снимите.
   - Запустите.
5. **Первый прогон (скачивание контейнером):**
   - Карточка инстанса показывает *setting up → downloading NN% → preparing pack → loading*.
   - Кнопка Logs стримит вывод setup Strata.
   - Карточка становится **healthy**, и `docker inspect` показывает `Ulimits: memlock -1`, переменные окружения и
     том `/data`.
6. **Chat:**
   - Через Ollama-прокси: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Через `/v1/chat/completions` на `:42069` и напрямую на порту инстанса.
   - Попробуйте также `model: "qwen3.8-flash-next-iq2_xs"`.
   - Отправьте два запроса разом: второй встанет в очередь (карточка покажет 1/1 active · 1 queued).
7. **Idle сон и пробуждение:**
   - Поставьте Idle Timeout 1 мин (предупреждение о холодном старте покажется). Через минуту инстанс **sleeping**, и его
     контейнер исчез.
   - Следующий запрос будит его (минуты) и получает ответ.
   - В логе нет прохода setup (нет строк `=== Step`; `REINSTALL` отсутствует в `docker inspect`).
8. **Смена настроек:**
   - Поменяйте context на 65536 и перезапустите.
   - `docker inspect` показывает `REINSTALL=1`, и лог показывает проход setup без скачивания.
   - При следующем перезапуске `REINSTALL` снова отсутствует.
9. **Путь предварительного скачивания:**
   - Выберите другую модель (например `strata/qwen-Q2_0`) и нажмите *Pre-download with llamaMan*.
   - Вкладка Downloads показывает скачивание закреплённой ревизии.
   - Запуск во время скачивания отвергается.
   - После завершения запустите: `docker inspect` показывает `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`, и
     лог не показывает скачивания шардов (только MTP-слой и pack).
10. **Остановка / удаление:** остановите инстанс. Контейнер удалён, и Remove убирает карточку.
11. **Перезапустите llamaMan с работающим Strata-инстансом:**
    - Он переприсоединяется (восстановление состояния), или усыновляется, если состояние потеряно: удалите его из `state.json` и перезапустите.
    - Карточка показывает бейдж Strata и `strata/qwen-IQ2_XS`.
    - Запросы по-прежнему работают.
12. **Режим bare-metal:**
    - Запустите llamaMan через `python app.py` (`LLAMAMAN_IN_DOCKER=false`) и повторите 4-6.
    - llamaMan обращается к опубликованному порту на `LLAMA_HOST_ADDR`.
13. **Кластер:**
    - Добавьте пир, который не может запускать Strata (без NVIDIA или ROCm GPU). Strata-модели появляются для
      способного узла только когда он — Target node.
    - Запуск на способном пире из UI другого узла работает.
14. **llama.cpp не затронут:** запустите GGUF-модель как раньше.
    - Командная строка (Args в `docker inspect`) совпадает с прежней, до апгрейда.
    - Пресеты, сохранённые до апгрейда, загружаются и запускаются без изменений.
