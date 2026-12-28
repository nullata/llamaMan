<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Одна точка входа для всех ваших локальных моделей.</h3>

<p align="center">
  Запускает, усыпляет, будит и вытесняет контейнеры <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>, <a href="STRATA.md">Strata</a> и <a href="WHISPER.md">whisper.cpp</a> на одной машине или во всём кластере,<br>за единым Ollama-, OpenAI- и Anthropic-совместимым API, с управлением из браузера.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-быстрый-старт"><b>Быстрый старт</b></a> ·
  <a href="#-документация"><b>Документация</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Релизы</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../de/README.md">Deutsch</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt-BR/README.md">Português</a> · <b>Русский</b> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Примечание:** это перевод, он может отставать от [английской версии](../../README.md), которая является основной.

## 🦙 Что это

llamaMan — движок оркестрации для локальных серверов инференса. Он запускает, усыпляет, будит и вытесняет контейнеры [llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](STRATA.md) и [whisper.cpp](WHISPER.md) на одной или нескольких машинах и ставит их все за единый эндпоинт, совместимый с Ollama и OpenAI, — управление через браузерный UI и REST API. Готовый Docker-образ опубликован на Docker Hub: **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

Собственного кода инференса и зависимости от GPU у него нет: движки работают как соседние контейнеры через Docker-сокет, поэтому обновление llama.cpp — это просто pull более свежего образа `server`. Запрос к незапущенной модели запускает или будит её по требованию, а когда достигнут лимит одновременно загруженных моделей, дольше всех простаивающая вытесняется, чтобы освободить место. При включённой кластеризации узлы делят состояние через общую базу данных и heartbeat-сигналы, а запрос к группе очереди уходит наименее загруженному бодрствующему участнику на любом узле — если его локальная очередь переполняется, запрос переходит к пиру со свободной ёмкостью.

> Семантика флагов llama-server — источник истины на стороне llama.cpp: **[CLI-справка сервера](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Возможности

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Универсальный GPU-образ**<br>
один путь для NVIDIA, AMD (ROCm), Intel Arc, CPU; вендор определяется автоматически (Vulkan включается opt-in через **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Ollama, OpenAI + Anthropic прокси на `:42069`**<br>
Open WebUI подключается напрямую; модели стартуют по требованию и вытесняются по LRU при достижении **Max models loaded at once** (Settings → Node & limits)

</td>
</tr>
<tr>
<td valign="top">

**📚 Библиотека моделей + загрузчик**<br>
скачивание с HuggingFace с лимитами скорости, возобновлением, автоповтором и обнаружением перевыкладки с атомарным повторным скачиванием

</td>
<td valign="top">

**🚀 Запуск в один клик + пресеты**<br>
каждый параметр llama.cpp (spec-decoding, MoE offload, квантование KV, mmproj, ввод PDF…) — полноправное поле UI, с живыми правками пресета для полей, не требующих перезапуска

</td>
</tr>
<tr>
<td valign="top">

**📈 Мониторинг инстансов**<br>
VRAM по GPU, CPU/RAM контейнера, по-инстансные TTFT / throughput / latency

</td>
<td valign="top">

**🖼️ Ввод изображений, PDF и речи**<br>
vision-модели с `--mmproj`; PDF растеризуются постранично; [речь в текст](WHISPER.md) с whisper.cpp, на GPU или CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Многоузловый кластер** <sub>opt-in</sub><br>
разнородные узлы как один логический кластер; сводный дашборд; балансировка общей очереди

</td>
<td valign="top">

**🔐 Auth**<br>
учётные записи пользователей, API-ключи (bearer-токены), переключатель авторизации по эндпоинтам

</td>
</tr>
<tr>
<td valign="top">

**⚡ Движок Strata** <sub>opt-in · NVIDIA или AMD</sub><br>
запускайте инстансы [Strata](https://github.com/Niko1221/Strata) рядом с llama.cpp

</td>
<td valign="top">

**🧠 База знаний + MCP-сервер** <sub>opt-in · бэкенд MariaDB</sub><br>
храните документы как темы, ищите по смыслу своей эмбеддинг-моделью и отдавайте всё это любому MCP-клиенту — всё локально

</td>
</tr>
</table>

## 📸 Скриншоты

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: библиотека, кванты, возможности и загрузки</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: выбор модели и любые параметры llama.cpp</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: пропускная способность, задержка, токены и диалоги</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: железо и лимиты каждого узла, таймауты всего кластера</sub></p></td>
</tr>
</table>

## 📋 Требования

- Docker с доступом к `/var/run/docker.sock`
- **Одно** из:
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) для GPU NVIDIA
  - [Совместимая с ROCm сборка](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) для GPU AMD
  - Intel Arc с доступом к `/dev/dri`
  - Только CPU

## 🚀 Быстрый старт

Сначала отредактируйте `docker-compose.yml`:

- Задайте `HOST_MODELS_DIR` / `HOST_LOGS_DIR` как **реальные хостовые пути**, стоящие за монтированиями томов (llamaMan передаёт их Docker-демону при порождении соседних контейнеров).
- `LLAMAMAN_NODE_NAME` (`srv1` в примерном compose; **встроенного дефолта нет** - приложение без него не запустится) **обязателен для каждой установки** - это ключ партиции сохранённого состояния данного развёртывания. Выберите один раз и не меняйте (поздняя смена осиротит сохранённое состояние).

Запустите:

```bash
docker compose up --build
```

llamaMan определяет GPU и выбирает подходящий образ llama.cpp (CUDA, ROCm, SYCL или CPU). Чтобы закрепить другой образ или использовать Vulkan, задайте его в **Settings → Docker Images** и **Settings → Node & limits** - без изменений в compose.

Для нативного мониторинга VRAM NVIDIA также раскомментируйте `deploy.resources.reservations` в `docker-compose.yml`.

- **UI управления**: <http://localhost:5000> (создайте админа на `/setup`)
- **API, совместимый с Ollama**: <http://localhost:42069>
- **Порты инстансов llama-server**: 8000-8020 (с примерным compose инстансы за прокси llamaMan доступны на портах хоста 18000-18020)

> **Замечание по безопасности:** смонтированный `/var/run/docker.sock` даёт контейнеру полный контроль над Docker на хосте. Стандартные следствия доступа к Docker-сокету применимы.

Запуск на bare-metal (разработка, WSL)? См. [Запуск на bare-metal](CONFIGURATION.md#running-bare-metal).

## 🧩 Минимальная конфигурация compose

Обязательны три переменные; у всего остального есть значение по умолчанию или оно задаётся в приложении:

| Переменная | Описание |
|---|---|
| `LLAMAMAN_NODE_NAME` | Уникальное постоянное имя этого развёртывания - выберите один раз и не меняйте |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Реальные пути на хосте за томами моделей и логов (Docker daemon монтирует их в контейнеры llama-server) |

Необязательно: `DATABASE_URL` (MariaDB вместо JSON-файлов), `SECRET_KEY`, а также `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` для кластера. Сеть Docker и том архива определяются по контейнеру.

Лимит моделей, таймауты, тип и устройства GPU, образы по умолчанию и параметры Strata перенесены в **Settings → Node & limits** и **Settings → Docker Images**. Старые переменные окружения для них действуют, пока значение не сохранено в Settings, но устарели - интерфейс и стартовый лог перечисляют те, что ещё используются. Полный справочник: [Переменные окружения](CONFIGURATION.md#environment-variables).

## 🏁 Ваша первая модель

1. **Достаньте модель.** Либо положите `.gguf` в каталог моделей, либо откройте UI, выберите репозиторий HuggingFace во вкладке **Models → Download** и дайте llamaMan скачать его.
2. **Запустите её.** Нажмите **Launch** на дашборде, выберите модель в библиотеке и запустите. llamaMan породит контейнер llama-server, и инстанс появится со статус-бейджем. Дефолты (ctx 4096, авто GPU layers) подходят для большинства моделей; **Save Preset** запомнит ваши настройки. Каждое поле запуска задокументировано в [Настройки запуска](LAUNCH-SETTINGS.md).
3. **Создайте API-ключ.** В разделе **API Keys** создайте ключ (`llm-xxxxxxxxxx`). Модельные эндпоинты по умолчанию требуют bearer-токен.
4. **Направьте на него клиент.** Любой клиент OpenAI, Ollama или Anthropic работает против `:42069` (SDK Anthropic отправляет запросы на `/v1/messages`). Для Open WebUI:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI перечисляет ваши модели через `/api/tags` (по основе имени GGUF-файла, если вы не задали **Display Name**); выбор модели запускает её автоматически, ждёт healthy-статуса, затем проксирует. Задайте **Display Name** по модели, чтобы показывать удобное имя вместо сырого имени файла кванта.

> **Оговорка про лимит:** Лимит моделей по умолчанию равен 1 (**Settings → Node & limits**). При заданном лимите Ollama-подключение вытесняет LRU-модель при заполнении, но OpenAI-подключение (`OPENAI_API_BASE_URLS`), как и клиент Anthropic, по умолчанию возвращает **503** - выберите один путь или поднимите лимит. Правила: [Вытеснение моделей](MODELS.md#model-eviction).

Если что-то пошло не так, раздел [Устранение неполадок](#-устранение-неполадок) ниже покрывает частые сбои первого запуска.

## 🔐 Аутентификация

Два типа учётных данных:

- **Сессионные cookies** для UI (создаются через `/setup` при первом запуске)
- **API-ключи** для внешних клиентов (`Authorization: Bearer llm-xxxxxxxxxx`), управляются в разделе **API Keys** в UI

Переключатель **"Require authentication for all endpoints"** (включён по умолчанию) определяет, требуют ли модельные эндпоинты bearer-токен. Подробности: [Аутентификация](CONFIGURATION.md#authentication-detail).

## 🏗️ Архитектура

llamaMan — маленькое Python-приложение, которое никогда не трогает код llama.cpp напрямую. Оно порождает каждый `llama-server` как соседний контейнер через Docker-сокет, мониторит парк и предоставляет единую входную точку OpenAI/Ollama.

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

Картина одного узла (по умолчанию) — это только верхняя половина - один контейнер llamaman, N соседних `llama-server` на локальном Docker-демоне, без кластерных пиров, JSON-файлы вместо общей БД. Кластеризация opt-in и аддитивна.

Как это работает подробно - поток запроса, dispatch с учётом очередей, поведение при отказах, компромиссы дизайна: [Архитектура](ARCHITECTURE.md).

## 📖 Документация

| Руководство | Что в нём |
|---|---|
| [Настройки запуска](LAUNCH-SETTINGS.md) | Каждое поле формы запуска и его флаг llama-server: ctx, KV-кэш, GPU layers, MoE offload, spec decoding, переопределения сэмплирования, параллелизм и очереди, живые правки пресета, [ввод изображений и PDF](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), по-инстансный прокси, idle timeout |
| [Модели](MODELS.md) | Отображаемые имена, обновления моделей, [Decision-модели](MODELS.md#decision-models) (`/v1/systemone`), [вытеснение моделей](MODELS.md#model-eviction), настройки загрузок, управление Docker-образами, архив моделей, бэкап и восстановление, очистка |
| [Конфигурация и хранение](CONFIGURATION.md) | Bare-metal установки, детали auth, GPU-статистика, запись запросов, бэкенды JSON vs MariaDB, [жизнь при недоступности БД](CONFIGURATION.md#surviving-a-database-outage-local-mirror) и полная справка [Переменные окружения](CONFIGURATION.md#environment-variables) |
| [Кластер](CLUSTERING.md) | Многоузловая настройка: общая БД, heartbeat, балансировка общей очереди, пробуждение под нагрузкой, ошибки маршрутизации |
| [База знаний и MCP](KNOWLEDGE-BASE.md) | Темы, эмбеддинги, MCP-эндпоинт, режимы доступа |
| [Strata](STRATA.md) | Второй движок инференса: настройка, каталог, ограничения, заметки по дизайну |
| [Речь в текст](WHISPER.md) | whisper.cpp: модели, параметры запуска, образы, `/v1/audio/transcriptions` и `/v1/audio/translations`, журнал запросов |
| [REST API](API.md) | Основные эндпоинты: инстансы, загрузки, пресеты, настройки, журнал запросов, особенности тела запуска |
| [Устранение неполадок](TROUBLESHOOTING.md) | Полная таблица симптом → решение |

## 🩺 Устранение неполадок

| Симптом | Решение |
|---|---|
| Инстанс завис на **starting** | Проверьте логи кнопкой Logs. Частое: OOM, опечатка в пути модели, битый GGUF, образ не подтянут |
| _"Docker image not found"_ | Подтяните подходящий образ: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (или `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ при запуске | Убедитесь, что `/var/run/docker.sock` смонтирован (по умолчанию в `docker-compose.yml`) |
| Нет GPU / ошибка CUDA | Убедитесь, что NVIDIA Container Toolkit установлен и `docker run --gpus all` работает на хосте |
| GPU-статистика недоступна | NVIDIA: раскомментируйте блок `deploy.resources.reservations`. AMD/Intel: убедитесь, что `/sys/class/drm:ro` смонтирован. Intel Arc показывает VRAM как n/a: также передайте `/dev/dri` в контейнер llamaMan как устройство (`devices:`, а не как том) и добавьте capability `PERFMON` для карт серии A или ядер до 6.18 |
| Модель не видна в OpenWebUI | Убедитесь, что `OLLAMA_BASE_URL=http://llamaman:42069`. Проверьте, что `/api/tags` возвращает модели |
| OpenWebUI получает 401 | `require_auth` включён (дефолт). Создайте API-ключ и задайте `OPENAI_API_KEYS` в OpenWebUI |
| OpenAI- или Anthropic-клиент получает 503 при заполненных моделях | Достигнут лимит **Max models loaded at once** (Settings → Node & limits), и OpenAI и Anthropic API по умолчанию не могут вытеснять. Поднимите лимит или включите переключатели вытеснения: [Вытеснение моделей](MODELS.md#model-eviction) |
| Конфликт портов | Форма сама предлагает неиспользуемый порт; подправьте при необходимости |

Полная таблица: [Устранение неполадок](TROUBLESHOOTING.md).

## 🙏 Благодарности

Эта работа была бы невозможна без [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) и [Strata](https://github.com/Niko1221/Strata).

## 📄 Лицензия

llamaMan лицензирован по [Elastic License 2.0](../../LICENSE). Вы можете использовать, копировать, распространять и модифицировать ПО при условии:

- Запрета предоставлять ПО третьим сторонам как hosted / managed-сервис, где сервис даёт пользователям доступ к существенному набору его возможностей или функциональности.
- Запрета удалять или скрывать лицензии, копирайты и другие уведомления лицензиара.

### Сторонние лицензии

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** от Fonticons, Inc. - иконки (CC BY 4.0), шрифты (SIL OFL 1.1) и код (MIT). Полный текст лицензии поставляется в [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
