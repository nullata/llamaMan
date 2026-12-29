<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Една крайна точка за всичките ви локални модели.</h3>

<p align="center">
  Стартира, приспива, събужда и изключва контейнери на <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>, <a href="STRATA.md">Strata</a> и <a href="WHISPER.md">whisper.cpp</a> на една машина или в цял клъстер,<br>зад един-единствен Ollama-, OpenAI- и Anthropic-съвместим API, управляван от браузърен интерфейс.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-бърз-старт"><b>Бърз старт</b></a> ·
  <a href="#-документация"><b>Документация</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Издания</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../de/README.md">Deutsch</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt-BR/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <b>Български</b></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Забележка:** това е превод и може да изостава от [английската версия](../../README.md), която е водеща.

## 🦙 Какво представлява

llamaMan е двигател за оркестрация на локални сървъри за инференция. Той стартира, приспива, събужда и измества контейнери на [llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](STRATA.md) и [whisper.cpp](WHISPER.md) на една или няколко машини и ги поставя всички зад една обща крайна точка, съвместима с Ollama и OpenAI — управлявана от браузърен UI и REST API. Готов Docker образ е публикуван в Docker Hub: **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

Самият той няма код за инференция и няма зависимост от GPU: двигателите работят като съседни контейнери през Docker сокета, така че обновяването на llama.cpp означава просто изтегляне на по-нов образ `server`. Заявка към модел, който не работи, го стартира или събужда при нужда, а когато достигнете лимита си за едновременно заредени модели, най-дълго неактивният се измества, за да освободи място. При включен клъстер възлите споделят състояние чрез обща база данни и heartbeat сигнали, а заявка към група с обща опашка отива към най-слабо натоварения буден член на който и да е възел — ако локалната му опашка се задръсти, заявката се премества към друг възел със свободен капацитет.

> Семантиката на флаговете на llama-server се определя от страната на llama.cpp: **[CLI справочник на сървъра](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Възможности

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Универсален GPU образ**<br>
един и същ поток за NVIDIA, AMD (ROCm), Intel Arc, CPU; производителят се разпознава автоматично (Vulkan е по избор чрез **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Ollama, OpenAI + Anthropic прокси на `:42069`**<br>
Open WebUI се включва директно; моделите стартират автоматично при поискване и се изместват по LRU, щом се достигне **Max models loaded at once** (Settings → Node & limits)

</td>
</tr>
<tr>
<td valign="top">

**📚 Библиотека с модели + изтегляне**<br>
изтегляне от HuggingFace с лимити на скоростта, продължаване, автоматичен повторен опит, засичане на повторно публикуване с атомарно повторно изтегляне

</td>
<td valign="top">

**🚀 Стартиране с едно щракване + пресети**<br>
всяка настройка на llama.cpp (spec-decoding, MoE offload, KV квантуване, mmproj, вход с PDF…) е пълноценно поле в UI, с обновяване на пресетите на живо за полетата, които не изискват рестарт

</td>
</tr>
<tr>
<td valign="top">

**📈 Наблюдение на инстанциите**<br>
VRAM по GPU, CPU/RAM на контейнера, TTFT / пропускателна способност / латентност по инстанция

</td>
<td valign="top">

**🖼️ Вход с изображения, PDF и реч**<br>
vision модели с `--mmproj`; PDF файловете се растеризират страница по страница; [реч в текст](WHISPER.md) с whisper.cpp, на GPU или CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Клъстер от няколко възела** <sub>по избор</sub><br>
разнородни възли като един логически клъстер; обединено табло; балансиране на натоварването чрез обща опашка

</td>
<td valign="top">

**🔐 Удостоверяване**<br>
потребителски акаунти, API ключове (bearer токени), превключвател за удостоверяване по ендпойнти

</td>
</tr>
<tr>
<td valign="top">

**⚡ Двигател Strata** <sub>по избор · NVIDIA или AMD</sub><br>
стартирайте инстанции на [Strata](https://github.com/Niko1221/Strata) до llama.cpp инстанциите

</td>
<td valign="top">

**🧠 База знания + MCP сървър** <sub>по избор · бекенд MariaDB</sub><br>
съхранявайте документи като теми, търсете в тях по смисъл със собствен ембединг модел и предоставете всичко на всеки MCP клиент — изцяло локално

</td>
</tr>
</table>

## 📸 Екранни снимки

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: библиотека, квантизации, възможности и изтегляния</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: избор на модел и всяка опция на llama.cpp</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: пропускателна способност, латентност, токени и разговори</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: хардуер и лимити за всеки възел, таймаути за целия клъстер</sub></p></td>
</tr>
</table>

## 📋 Изисквания

- Docker с достъп до `/var/run/docker.sock`
- **Едно** от:
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) за NVIDIA GPU
  - [Съвместима с ROCm среда](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) за AMD GPU
  - Intel Arc с достъп до `/dev/dri`
  - Само CPU

## 🚀 Бърз старт

Първо редактирайте `docker-compose.yml`:

- Задайте `HOST_MODELS_DIR` / `HOST_LOGS_DIR` на **реалните пътища на хоста**, които стоят зад монтираните томове (llamaMan ги подава на Docker демона, когато стартира съседни контейнери).
- `LLAMAMAN_NODE_NAME` (`srv1` в примерния compose; **няма вградена стойност по подразбиране** - приложението отказва да стартира без нея) е **задължителна за всяка инсталация** - това е ключът за разделяне на съхраненото състояние на това внедряване. Изберете веднъж и не я сменяйте (по-късна смяна осиротява съхраненото състояние).

Стартирайте:

```bash
docker compose up --build
```

llamaMan разпознава GPU-то и избира съответния llama.cpp образ (CUDA, ROCm, SYCL или CPU). За да фиксирате друг образ или да ползвате Vulkan, задайте го в **Settings → Docker Images** и **Settings → Node & limits** - без промяна в compose файла.

За нативно наблюдение на VRAM при NVIDIA разкоментирайте и `deploy.resources.reservations` в `docker-compose.yml`.

- **UI за управление**: <http://localhost:5000> (създайте администратор на `/setup`)
- **Ollama-съвместим API**: <http://localhost:42069>
- **Портове на инстанциите на llama-server**: 8000-8020 (с примерния compose инстанциите зад проксито на llamaMan са достъпни на хост портове 18000-18020)

> **Бележка за сигурността:** монтираният `/var/run/docker.sock` дава на контейнера пълен контрол над Docker на хоста. Важат обичайните последици от достъпа до Docker сокета.

Работите директно на хоста (разработка, WSL)? Вижте [Работа директно на хоста](CONFIGURATION.md#running-bare-metal).

## 🧩 Минимална compose конфигурация

Задължителни са три променливи; всичко останало има стойност по подразбиране или се задава в приложението:

| Променлива | Описание |
|---|---|
| `LLAMAMAN_NODE_NAME` | Уникално, постоянно име на това разгръщане - изберете веднъж и го запазете |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Реалните пътища на хоста зад томовете за модели и логове (Docker daemon ги монтира в llama-server контейнерите) |

По избор: `DATABASE_URL` (MariaDB вместо JSON файлове), `SECRET_KEY` и `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` за клъстер. Docker мрежата и архивният том се разпознават от контейнера.

Лимитът на моделите, таймаутите, типът и устройствата на GPU, образите по подразбиране и опциите на Strata са преместени в **Settings → Node & limits** и **Settings → Docker Images**. Старите им променливи на средата важат, докато стойността не бъде запазена в Settings, но са остарели - интерфейсът и стартовият лог изброяват онези, които още се ползват. Пълен справочник: [Променливи на средата](CONFIGURATION.md#environment-variables).

## 🏁 Вашият първи модел

1. **Сдобийте се с модел.** Или поставете `.gguf` в директорията с модели, или отворете UI, изберете HuggingFace хранилище в **Models → Download** и оставете llamaMan да го изтегли.
2. **Стартирайте го.** Натиснете **Launch** в таблото, изберете модела от библиотеката и го стартирайте. llamaMan стартира контейнер с llama-server и инстанцията се появява със значка за статус. Стойностите по подразбиране (ctx 4096, автоматични GPU слоеве) работят за повечето модели; **Save Preset** запомня настройките ви. Всяко поле за стартиране е описано в [Настройки при стартиране](LAUNCH-SETTINGS.md).
3. **Създайте API ключ.** В **API Keys** създайте ключ (`llm-xxxxxxxxxx`). По подразбиране ендпойнтите за модели изискват bearer токен.
4. **Насочете клиента си към него.** Всеки OpenAI, Ollama или Anthropic клиент работи с `:42069` (SDK-то на Anthropic изпраща към `/v1/messages`). За Open WebUI:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI изброява моделите ви чрез `/api/tags` (по основата на името на GGUF файла, освен ако не зададете **Display Name**); изборът на модел го стартира автоматично, изчаква да стане здрав и след това проксира. Задайте **Display Name** за всеки модел, за да се показва удобно име вместо суровото име на файла с квантуването.

> **Уговорка за лимита:** Лимитът на моделите по подразбиране е 1 (**Settings → Node & limits**). При зададен лимит Ollama връзката измества LRU модела, когато е пълно, но OpenAI връзката (`OPENAI_API_BASE_URLS`), както и Anthropic клиент, по подразбиране връща **503** - изберете един от двата пътя или вдигнете лимита. Правила: [Изместване на модели](MODELS.md#model-eviction).

Ако нещо се обърка, [Отстраняване на проблеми](#-отстраняване-на-проблеми) по-долу покрива честите неуспехи при първо стартиране.

## 🔐 Удостоверяване

Два вида идентификационни данни:

- **Сесийни бисквитки** за UI (създават се през `/setup` при първо стартиране)
- **API ключове** за външни клиенти (`Authorization: Bearer llm-xxxxxxxxxx`), управлявани в **API Keys** в UI

Превключвателят **"Require authentication for all endpoints"** (включен по подразбиране) определя дали ендпойнтите, обслужващи модели, изискват bearer токен. Подробности: [Удостоверяване](CONFIGURATION.md#authentication-detail).

## 🏗️ Архитектура

llamaMan е малко Python приложение, което никога не докосва директно кода на llama.cpp. То стартира всеки `llama-server` като съседен контейнер през Docker сокета, наблюдава всички тях и предоставя входна врата, съвместима с OpenAI/Ollama.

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
Картината с един възел (по подразбиране) е само горната половина - един контейнер llamaman, N съседни `llama-server` на локалния Docker демон, без пиъри в клъстер, JSON файлове вместо общата БД. Клъстерирането е по избор и само добавя функционалност.

Как работи в дълбочина - поток на заявките, разпределение според опашките, поведение при откази, проектни компромиси: [Архитектура](ARCHITECTURE.md).

## 📖 Документация

| Ръководство | Съдържание |
|---|---|
| [Настройки при стартиране](LAUNCH-SETTINGS.md) | Всяко поле от формата за стартиране и неговия флаг на llama-server: ctx, KV кеш, GPU слоеве, MoE offload, спекулативно декодиране, пренастройки на семплирането, паралелизъм и опашки, обновяване на пресетите на живо, [вход с изображения и PDF](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), прокси за всяка инстанция, idle timeout |
| [Модели](MODELS.md) | Показвани имена, обновяване на модели, [Decision модели](MODELS.md#decision-models) (`/v1/systemone`), [изместване на модели](MODELS.md#model-eviction), настройки за изтегляне, управление на Docker образи, архив на модели, резервно копие и възстановяване, почистване |
| [Конфигурация и съхранение](CONFIGURATION.md) | Инсталации директно на хоста, подробно за удостоверяването, статистика за GPU, записване на заявки, бекенди JSON срещу MariaDB, [оцеляване при срив на БД](CONFIGURATION.md#surviving-a-database-outage-local-mirror) и пълният справочник на [променливите на средата](CONFIGURATION.md#environment-variables) |
| [Клъстериране](CLUSTERING.md) | Настройка с няколко възела: обща БД, heartbeat-и, балансиране на натоварването чрез обща опашка, събуждане при натоварване, грешки при маршрутизиране |
| [База знания и MCP](KNOWLEDGE-BASE.md) | Теми, ембединги, MCP ендпойнт, режими на достъп |
| [Strata](STRATA.md) | Вторият inference двигател: настройка, каталог, ограничения, бележки по дизайна |
| [Реч в текст](WHISPER.md) | whisper.cpp: модели, настройки при стартиране, образи, `/v1/audio/transcriptions` и `/v1/audio/translations`, журналът на заявките |
| [REST API](API.md) | Основни ендпойнти: инстанции, изтегляния, пресети, настройки, журнал на заявките, особености на тялото на стартирането |
| [Отстраняване на проблеми](TROUBLESHOOTING.md) | Пълната таблица симптом → решение |

## 🩺 Отстраняване на проблеми

| Симптом | Решение |
|---|---|
| Инстанцията е заседнала на **starting** | Проверете логовете с бутона Logs. Чести причини: OOM, грешка в пътя на модела, повреден GGUF, неизтеглен образ |
| _"Docker image not found"_ | Изтеглете съответния образ: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (или `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ при стартиране | Уверете се, че `/var/run/docker.sock` е монтиран (по подразбиране в `docker-compose.yml`) |
| Няма GPU / CUDA грешка | Уверете се, че NVIDIA Container Toolkit е инсталиран и `docker run --gpus all` работи на хоста |
| Няма статистика за GPU | NVIDIA: разкоментирайте блока `deploy.resources.reservations`. AMD/Intel: уверете се, че `/sys/class/drm:ro` е монтиран. Intel Arc показва VRAM като n/a: подайте и `/dev/dri` на контейнера на llamaMan като устройство (`devices:`, не като том) и добавете възможността `PERFMON` за карти от серия A или ядра преди 6.18 |
| Моделът не се показва в OpenWebUI | Уверете се, че `OLLAMA_BASE_URL=http://llamaman:42069`. Проверете дали `/api/tags` връща модели |
| OpenWebUI получава 401 | `require_auth` е включено (по подразбиране). Създайте API ключ и задайте `OPENAI_API_KEYS` в OpenWebUI |
| OpenAI или Anthropic клиент получава 503, когато моделите са пълни | Достигнат е лимитът **Max models loaded at once** (Settings → Node & limits), а OpenAI и Anthropic API по подразбиране не могат да изместват. Вдигнете лимита или включете превключвателите за изместване: [Изместване на модели](MODELS.md#model-eviction) |
| Конфликт на портове | Формата сама предлага свободен порт; коригирайте при нужда |

Пълна таблица: [Отстраняване на проблеми](TROUBLESHOOTING.md).

## 🙏 Благодарности

Тази работа не би била възможна без [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) и [Strata](https://github.com/Niko1221/Strata).

## 📄 Лиценз

llamaMan е лицензиран под [Elastic License 2.0](../../LICENSE). Можете да използвате, копирате, разпространявате и променяте софтуера при следните условия:

- Забранено е предоставянето на софтуера на трети страни като хостнат / управляван сервиз, при който сервизът дава на потребителите достъп до съществена част от неговите функции или функционалност.
- Забранено е премахването или скриването на лицензионни, авторски или други известия на лицензодателя.

### Лицензи на трети страни

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** от Fonticons, Inc. - икони (CC BY 4.0), шрифтове (SIL OFL 1.1) и код (MIT). Пълният текст на лиценза е в [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
