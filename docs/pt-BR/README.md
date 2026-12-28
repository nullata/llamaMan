<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Um único endpoint para todos os seus modelos locais.</h3>

<p align="center">
  Inicia, suspende, desperta e despeja contêineres <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>, <a href="STRATA.md">Strata</a> e <a href="WHISPER.md">whisper.cpp</a> em uma máquina ou em um cluster inteiro,<br>por trás de uma única API compatível com Ollama, OpenAI e Anthropic, controlada por uma interface no navegador.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-início-rápido"><b>Início rápido</b></a> ·
  <a href="#-documentação"><b>Docs</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Versões</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../de/README.md">Deutsch</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <b>Português</b> · <a href="../ru/README.md">Русский</a> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../../README.md), que é a referência.

## 🦙 O que é

O llamaMan é um motor de orquestração para servidores de inferência locais. Ele lança, põe para dormir, acorda e desaloja containers de [llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](STRATA.md) e [whisper.cpp](WHISPER.md) numa ou em várias máquinas, e coloca todos atrás de um único endpoint compatível com Ollama e OpenAI — controlado por uma UI de navegador e uma API REST. Uma imagem Docker pronta está publicada no Docker Hub: **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

Ele não tem código de inferência nem dependência de GPU próprios: os motores rodam como containers irmãos pelo socket Docker, então atualizar o llama.cpp significa puxar uma imagem `server` mais nova. Requisições para um modelo que não está rodando o iniciam ou o acordam sob demanda, e quando você atinge seu limite de modelos carregados ao mesmo tempo, o que está ocioso há mais tempo é desalojado para abrir espaço. Com o clustering ativado, os nodes compartilham estado por meio de um banco de dados comum e heartbeats, e uma requisição para um grupo de fila vai para o membro acordado menos carregado em qualquer node — se a fila local dele encher, ela passa para um peer com capacidade livre.

> A semântica das flags do llama-server é a fonte da verdade no lado do llama.cpp: **[referência CLI do server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Recursos

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Imagem GPU universal**<br>
um fluxo para NVIDIA, AMD (ROCm), Intel Arc, CPU; fabricante autodetectado (Vulkan é opt-in via **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Proxy Ollama, OpenAI + Anthropic em `:42069`**<br>
o Open WebUI se conecta diretamente; os modelos auto-iniciam sob demanda e são desalojados por LRU ao atingir **Max models loaded at once** (Settings → Node & limits)

</td>
</tr>
<tr>
<td valign="top">

**📚 Biblioteca de modelos + baixador**<br>
pulls do HuggingFace com limites de velocidade, retomada, auto-retry, detecção de republicação com re-pull atômico

</td>
<td valign="top">

**🚀 Lançamento em um clique + presets**<br>
cada ajuste do llama.cpp (spec-decoding, MoE offload, KV quant, mmproj, PDF input…) é um campo de primeira classe na UI, com atualizações ao vivo de preset para campos que não exigem relançamento

</td>
</tr>
<tr>
<td valign="top">

**📈 Monitoramento de instâncias**<br>
VRAM por GPU, CPU/RAM de container, TTFT / throughput / latência por instância

</td>
<td valign="top">

**🖼️ Entrada de imagem, PDF & fala**<br>
modelos de visão com `--mmproj`; PDFs rasterizados página por página; [fala para texto](WHISPER.md) com whisper.cpp, em GPU ou CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Clustering multi-node** <sub>opt-in</sub><br>
nodes heterogêneos como um cluster lógico único; dashboard agregado; balanceamento de fila compartilhada

</td>
<td valign="top">

**🔐 Auth**<br>
contas de usuário, chaves de API (tokens bearer), toggle de auth por endpoint

</td>
</tr>
<tr>
<td valign="top">

**⚡ Motor Strata** <sub>opt-in · NVIDIA ou AMD</sub><br>
lance instâncias [Strata](https://github.com/Niko1221/Strata) ao lado das de llama.cpp

</td>
<td valign="top">

**🧠 Base de conhecimento + servidor MCP** <sub>opt-in · backend MariaDB</sub><br>
armazene documentos como tópicos, busque-os por significado com seu próprio modelo de embedding, e exponha tudo isso a qualquer cliente MCP — tudo local

</td>
</tr>
</table>

## 📸 Capturas de tela

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: biblioteca, quantizações, recursos e downloads</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: escolha um modelo e ajuste cada opção do llama.cpp</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: throughput, latência, tokens e conversas</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: hardware e limites por nó, timeouts de todo o cluster</sub></p></td>
</tr>
</table>

## 📋 Requisitos

- Docker com acesso a `/var/run/docker.sock`
- **Um** de:
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) para GPUs NVIDIA
  - [Configuração compatível com ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) para GPUs AMD
  - Intel Arc com acesso a `/dev/dri`
  - Só CPU

## 🚀 Início rápido

Edite o `docker-compose.yml` primeiro:

- Defina `HOST_MODELS_DIR` / `HOST_LOGS_DIR` para os **caminhos reais do host** que embasam seus mounts de volume (o llamaMan os passa ao daemon Docker ao spawnar containers irmãos).
- O `LLAMAMAN_NODE_NAME` (`srv1` no compose de exemplo; **não há padrão embutido** - a app recusa iniciar sem ele) é **obrigatório em toda instalação** - é a chave de partição do estado armazenado desta implantação. Escolha uma vez, mantenha (mudá-lo depois deixa o estado armazenado órfão).

Inicie:

```bash
docker compose up --build
```

O llamaMan detecta a GPU e escolhe a imagem llama.cpp correspondente (CUDA, ROCm, SYCL ou CPU). Para fixar outra imagem, ou usar Vulkan, configure em **Settings → Docker Images** e **Settings → Node & limits**, sem mudar o compose.

Para monitoramento nativa de VRAM NVIDIA, descomente também `deploy.resources.reservations` no `docker-compose.yml`.

- **UI de gerenciamento**: <http://localhost:5000> (crie o admin em `/setup`)
- **API compatível com Ollama**: <http://localhost:42069>
- **Portas de instância llama-server**: 8000-8020 (com o compose de exemplo, instâncias atrás do proxy do llamaMan são acessadas nas portas do host 18000-18020)

> **Nota de segurança:** o `/var/run/docker.sock` montado dá ao container controle total do Docker no host. Aplicam-se as implicações padrão de acesso ao socket Docker.

Rodando bare-metal (dev, WSL)? Veja [Execução bare-metal](CONFIGURATION.md#running-bare-metal).

## 🧩 Configuração mínima do compose

Três variáveis são obrigatórias; todo o resto tem um padrão ou é configurado no app:

| Variável | Descrição |
|---|---|
| `LLAMAMAN_NODE_NAME` | Nome único e estável deste deployment - escolha uma vez e mantenha |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Caminhos reais no host por trás dos volumes de modelos e logs (o daemon do Docker os monta nos contêineres llama-server) |

Opcional: `DATABASE_URL` (MariaDB em vez de arquivos JSON), `SECRET_KEY`, e `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` para cluster. A rede Docker e o volume de arquivo são detectados a partir do contêiner.

O limite de modelos, os timeouts, o tipo e os dispositivos de GPU, as imagens padrão e as opções do Strata foram para **Settings → Node & limits** e **Settings → Docker Images**. As variáveis de ambiente antigas continuam valendo até que um valor seja salvo em Settings, mas estão obsoletas - a UI e o log de inicialização listam as que ainda estão em uso. Referência completa: [Variáveis de ambiente](CONFIGURATION.md#environment-variables).

## 🏁 Seu primeiro modelo

1. **Consiga um modelo.** Ou solte um `.gguf` no seu diretório de modelos, ou abra a UI, escolha um repositório HuggingFace sob **Models → Download**, e deixe o llamaMan puxá-lo.
2. **Lance-o.** Clique em **Launch** no painel, escolha o modelo na biblioteca e inicie. O llamaMan spawna um container llama-server e a instância aparece com um badge de status. Os padrões (ctx 4096, GPU layers auto) funcionam para a maioria dos modelos; **Save Preset** lembra suas configurações. Cada campo de lançamento está documentado em [Launch settings](LAUNCH-SETTINGS.md).
3. **Crie uma chave de API.** Sob **API Keys**, crie uma (`llm-xxxxxxxxxx`). Os endpoints de modelos exigem um token bearer por padrão.
4. **Aponte seu cliente para ele.** Qualquer cliente OpenAI, Ollama ou Anthropic funciona contra a `:42069` (o SDK da Anthropic envia para `/v1/messages`). Para o Open WebUI:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

O Open WebUI lista seus modelos via `/api/tags` (pelo radical do nome de arquivo GGUF a menos que você defina um **Display Name**); escolher um o auto-inicia, espera ficar healthy e então faz o proxy das requisições. Defina um **Display Name** por modelo para mostrar um nome amigável em vez do nome de arquivo de quant bruto.

> **Ressalva do teto:** O limite de modelos é 1 por padrão (**Settings → Node & limits**). Com um teto definido, a conexão Ollama desaloja o modelo LRU quando cheio, mas a conexão OpenAI (`OPENAI_API_BASE_URLS`), assim como um cliente Anthropic, retorna **503** por padrão - escolha um caminho ou aumente o teto. Regras: [Desalojo de modelos](MODELS.md#model-eviction).

Se algo der errado, [Solução de problemas](#-solução-de-problemas) abaixo cobre as falhas comuns da primeira inicialização.

## 🔐 Autenticação

Dois tipos de credencial:

- **Cookies de sessão** para a UI (criados via `/setup` na primeira inicialização)
- **Chaves de API** para clientes externos (`Authorization: Bearer llm-xxxxxxxxxx`), gerenciadas sob **API Keys** na UI

O toggle **"Require authentication for all endpoints"** (ligado por padrão) controla se os endpoints de serviço de modelos exigem um token bearer. Detalhes: [Authentication](CONFIGURATION.md#authentication-detail).

## 🏗️ Arquitetura

O llamaMan é uma pequena app Python que nunca toca no código llama.cpp diretamente. Ele spawna cada `llama-server` como um container irmão pelo socket Docker, monitora a frota, e entrega uma porta da frente OpenAI/Ollama.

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

O cenário de node único (padrão) é só a metade de cima - um container llamaman, N irmãos `llama-server` no daemon Docker local, sem peers de cluster, arquivos JSON em vez do banco compartilhado. O clustering é opt-in e aditivo.

Como funciona em profundidade - fluxo de requisição, despacho consciente de fila, comportamento de falha, escolhas de design: [Architecture](ARCHITECTURE.md).

## 📖 Documentação

| Guia | O que há nele |
|---|---|
| [Launch settings](LAUNCH-SETTINGS.md) | Cada campo do formulário de lançamento e sua flag llama-server: ctx, cache KV, GPU layers, MoE offload, spec decoding, sampling overrides, concorrência & enfileiramento, atualizações ao vivo de preset, [Entrada de imagem e PDF](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), proxy por instância, idle timeout |
| [Models](MODELS.md) | Display names, atualizações de modelo, [Modelos de decisão](MODELS.md#decision-models) (`/v1/systemone`), [Desalojo de modelos](MODELS.md#model-eviction), configurações de download, gerenciamento de imagens Docker, arquivamento de modelos, backup & restore, limpeza |
| [Configuration & storage](CONFIGURATION.md) | Instalações bare-metal, detalhe de auth, estatísticas GPU, gravação de requisições, backends JSON vs MariaDB, [sobreviver a uma queda do banco](CONFIGURATION.md#surviving-a-database-outage-local-mirror), e a referência completa de [Variáveis de ambiente](CONFIGURATION.md#environment-variables) |
| [Clustering](CLUSTERING.md) | Configuração multi-node: banco compartilhado, heartbeats, balanceamento de fila compartilhada, acordar sob carga, erros de roteamento |
| [Knowledge Base & MCP](KNOWLEDGE-BASE.md) | Tópicos, embeddings, endpoint MCP, modos de acesso |
| [Strata](STRATA.md) | O segundo motor de inferência: configuração, catálogo, limites, notas de design |
| [Fala para texto](WHISPER.md) | whisper.cpp: modelos, configurações de lançamento, imagens, `/v1/audio/transcriptions` e `/v1/audio/translations`, o log de requisições |
| [REST API](API.md) | Endpoints centrais: instâncias, downloads, presets, configurações, request log, esquisitices do corpo de lançamento |
| [Troubleshooting](TROUBLESHOOTING.md) | A tabela completa sintoma → correção |

## 🩺 Solução de problemas

| Sintoma | Correção |
|---|---|
| Instância presa em **starting** | Confira os logs pelo botão Logs. Comum: OOM, erro de digitação no caminho do modelo, GGUF corrompido, imagem não puxada |
| _"Docker image not found"_ | Puxe a imagem correspondente: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (ou `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ no lançamento | Garanta que `/var/run/docker.sock` está montado (padrão no `docker-compose.yml`) |
| Sem GPU / erro CUDA | Garanta que o NVIDIA Container Toolkit está instalado e que `docker run --gpus all` funciona no host |
| Estatísticas GPU indisponíveis | NVIDIA: descomente o bloco `deploy.resources.reservations`. AMD/Intel: garanta que `/sys/class/drm:ro` está montado. Intel Arc mostra a VRAM como n/a: passe também `/dev/dri` ao contêiner do llamaMan como dispositivo (`devices:`, não como volume) e adicione a capacidade `PERFMON` para placas da série A ou kernels anteriores ao 6.18 |
| Modelo não aparece no OpenWebUI | Garanta `OLLAMA_BASE_URL=http://llamaman:42069`. Confira que `/api/tags` retorna modelos |
| OpenWebUI recebe 401 | `require_auth` está ligado (padrão). Crie uma chave de API e defina `OPENAI_API_KEYS` no OpenWebUI |
| Cliente OpenAI ou Anthropic recebe 503 com modelos cheios | Teto **Max models loaded at once** (Settings → Node & limits) atingido e as APIs OpenAI e Anthropic não podem desalojar por padrão. Aumente o teto ou habilite os toggles de desalojo: [Desalojo de modelos](MODELS.md#model-eviction) |
| Conflito de porta | O formulário auto-sugere uma porta livre; ajuste se preciso |

Tabela completa: [Troubleshooting](TROUBLESHOOTING.md).

## 🙏 Créditos

Este trabalho não seria possível sem [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) e [Strata](https://github.com/Niko1221/Strata).

## 📄 Licença

O llamaMan é licenciado sob a [Elastic License 2.0](../../LICENSE). Você pode usar, copiar, distribuir e modificar o software, sujeito a:

- Não fornecer o software a terceiros como serviço hospedado / gerenciado em que o serviço dá aos usuários acesso a um conjunto substancial de seus recursos ou funcionalidades.
- Não remover ou obscurecer licenciamento, direitos autorais ou outros avisos do licenciante.

### Licenças de terceiros

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** por Fonticons, Inc. - ícones (CC BY 4.0), fontes (SIL OFL 1.1), e código (MIT). O texto de licença completo vem em [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
