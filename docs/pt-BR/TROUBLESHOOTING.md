# Solução de problemas

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/TROUBLESHOOTING.md), que é a referência.

A tabela completa sintoma → correção. O [README](../../README.md#troubleshooting) mantém as nove linhas mais comuns do primeiro uso; todo o resto está aqui.

| Sintoma | Correção |
|---|---|
| Instância presa em **starting** | Consulte os logs pelo botão Logs. Comuns: OOM, erro de digitação no caminho do modelo, GGUF corrompido, imagem não baixada |
| **starting** com o log vazio logo após iniciar | A imagem Docker do modelo ainda está sendo baixada; o log é preenchido quando o container inicia. **Stop** cancela a inicialização |
| Requisições de embeddings ou rerank recebem 429 ou 504 | O **Max Concurrent** da instância as limita como as de chat. Aumente-o ou o **Max Queue Depth**, ou defina-o como `0` |
| _"Docker image not found"_ | Baixe a imagem correspondente: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (ou `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ no lançamento | Garanta que `/var/run/docker.sock` está montado (padrão no `docker-compose.yml`) |
| Sem GPU / erro CUDA | Garanta que o NVIDIA Container Toolkit está instalado e que `docker run --gpus all` funciona no host |
| Sem GPU / erro ROCm | Garanta que `/dev/kfd` e `/dev/dri` existem e que seu usuário está em `video`/`render` |
| Sem GPU / erro Intel Arc | Garanta que `/dev/dri` é acessível e que seu usuário está em `video`/`render` |
| A imagem Vulkan falha com _"Unable to find group render"_ | Defina **GPU type** `vulkan` (Settings → Node & limits) para que o llamaMan anexe os GIDs render/video do host numericamente (o group_add por nome falha em imagens cujo /etc/group não traz uma entrada `render`) |
| Estatísticas de GPU indisponíveis | NVIDIA: descomente o bloco `deploy.resources.reservations`. AMD/Intel: garanta que `/sys/class/drm:ro` está montado. Intel Arc mostra a VRAM como n/a: passe também `/dev/dri` ao contêiner do llamaMan como dispositivo (`devices:`, não como volume) e adicione a capacidade `PERFMON` para placas da série A ou kernels anteriores ao 6.18 |
| Fabricante de GPU errado detectado | Defina **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) para sobrescrever |
| Instância presa em **starting** rodando bare-metal | O container está healthy, mas o llamaman não o alcança. Defina `LLAMAMAN_IN_DOCKER=false`/`true` explicitamente se a autodetecção estiver errada para o seu ambiente |
| A instância whisper.cpp para logo depois de iniciar, código de saída 127 | A imagem de GPU não encontrou GPU (sem uma, falta `libcuda.so.1`). Ligue **CPU only** no formulário de lançamento, ou corrija a configuração da GPU. Veja [Fala para texto](WHISPER.md#images) |
| `413` de `/v1/audio/transcriptions` | O arquivo é maior que **Largest audio upload** (**Settings → Node & limits**, padrão 25 MB). Aumente-o, ou envie um arquivo mais curto |
| _"the file is not audio the model can read"_ (`400`) | O ffmpeg na imagem do whisper.cpp não consegue ler o upload. Envie áudio: mp3, wav, m4a, ogg, flac, webm |
| _"... is a speech-to-text model; send audio to /v1/audio/transcriptions"_ (`422`) | Um modelo whisper.cpp foi enviado a uma rota de chat ou outra rota de texto. Modelos de fala só aceitam áudio |
| Modelos whisper.cpp faltando na lista de um cliente Ollama | A API do Ollama (`/api/tags`) deixa os modelos de fala de fora; `/v1/models` os lista. Veja [Fala para texto](WHISPER.md#api) |
| Strata: _"Docker image 'strata:latest' not found"_ | Baixe ou construa uma imagem Strata em Settings → Docker Images (ou `docker build -t strata .` num clone do repositório Strata). Veja [Strata](STRATA.md) |
| Modelos Strata não listados | Defina **Strata engine** (Settings → Node & limits); o node precisa ser NVIDIA ou AMD em modo ROCm (**GPU type** `cuda` / **GPU type** `rocm` se a detecção falhar; **GPU type** `vulkan` é recusado). `GET /api/engines` mostra o motivo |
| A opção de motor **Strata** está acinzentada | Um modelo que o Strata não consegue rodar está selecionado na biblioteca. O Strata roda só os próprios arquivos de modelo (incluindo os arquivos `.strata` e GGUF do Inkling-2-Mini), cópias renomeadas deles e fine-tunes do Qwen3.6-35B-A3B (veja [Strata](STRATA.md#qwen36-35b-a3b-e-fine-tunes)). Clique de novo no modelo selecionado para desmarcá-lo, depois escolha o Strata e abra a lista **Models** dele para baixar um |
| Instância Strata presa em **starting** | Normal por minutos na primeira inicialização (download + pack). O card mostra a etapa; o log mostra o setup do Strata. "setup failed" significa que o setup dele parou - leia a linha `[X]` do log |
| O card do Strata diz _"this Strata image can't run ... yet: update it"_ | O motor da imagem não tem essa família de modelos. Baixe ou construa uma imagem Strata mais nova em Settings → Docker Images |
| Log do Strata: _"... is not the published file (SHA-256 ..."_ em um modelo Coder | O Strata 0.2.17 fixou um novo shard 1 IQ1_M para o Coder. O arquivo antigo funciona, mas serve os pesos antigos. Para o novo build, apague a pasta do modelo em `MODELS_DIR/strata/`, baixe-o de novo no llamaMan e reinicie |
| O modal de estatísticas está vazio | Ative **Settings → App Settings → Request recording** (veja [Gravação de requisições e estatísticas](CONFIGURATION.md#request-recording--stats)) |
| O lançamento falha com erro de GPU/CDI num host sem passthrough de GPU | Defina **GPU Layers** como `0` para CPU-only sem dispositivo GPU anexado, ou corrija o runtime de GPU |
| Conflito de porta | O formulário sugere automaticamente uma porta livre; ajuste se necessário |
| Modelo não aparece no OpenWebUI | Garanta `OLLAMA_BASE_URL=http://llamaman:42069`. Verifique se `/api/tags` retorna modelos |
| OpenWebUI recebe 401 | `require_auth` está ativado (padrão). Crie uma chave API e defina `OPENAI_API_KEYS` no OpenWebUI |
| Cliente OpenAI ou Anthropic recebe 503 quando os modelos estão cheios | O teto **Max models loaded at once** (Settings → Node & limits) foi atingido e as APIs OpenAI e Anthropic não podem desalojar por padrão. Aumente o teto ou ative os interruptores de desalojo: [Desalojo de modelos](MODELS.md#model-eviction) |
| Containers não limpos após um stop | O llamaMan remove containers no stop. Órfãos após um crash: `docker ps --filter name=llamaman-`, ou reinicie o llamaMan (a adoção de órfãos roda na inicialização) |
| O cliente (Hermes / OpenWebUI / etc.) reporta a janela de contexto treinada em vez do teto do preset | Atualize para a 1.1.2+. O `/api/ps` agora inclui `context_length` definido ao ctx runtime com o qual a instância foi lançada, e o `model_info["<arch>.context_length"]` do `/api/show` é sobrescrito com o teto efetivo |
| Um cliente que consulta um nome de queue-group recebe o próprio ctx padrão (p. ex. 128k) em vez do ctx real do deployment | O `/api/show` e o `/v1/models` agora respondem por um queue-group em qualquer node em cluster — mesmo um sem membro local — usando o ctx runtime do peer do estado compartilhado. Grupos com vários membros reportam o mínimo entre os membros ativos para que o valor anunciado seja seguro para qualquer alvo de dispatch. Veja [Clustering](CLUSTERING.md) |
| Requisição de grupo de fila retorna `group_full` ou `group_unavailable` | Nenhum node pôde aceitá-la, e a mensagem nomeia cada node e o motivo. `group_full` pode funcionar ao tentar de novo. Nos demais casos, verifique os nodes nomeados: [Quando um grupo não pode ser atendido](CLUSTERING.md#when-a-group-cant-be-served) |
| Nome do grupo de fila ausente de `/api/tags` e `/v1/models` | Membros parados e membros em nodes offline ou somente visualização não são listados. Verifique se o membro está rodando e confira o `CLUSTER_ADVERTISE_URL` do seu node: [Grupos de fila](CLUSTERING.md#queue-groups) |
| Membro dormindo de um grupo de fila inicia sem nenhuma requisição chegar até ele | Esperado quando seu grupo continua saturado: [Acordar sob carga](CLUSTERING.md#waking-under-load). Defina `eager_wake_enabled` como `false` nesse node para desligar |
| _"unknown engine 'X' (this node's version is too old)"_ ao iniciar, acordar ou reiniciar | As configurações do modelo indicam um motor que o llamaMan deste nó não tem, salvas por um nó com uma versão mais nova. Atualize este nó ou rode o modelo em um nó que tenha esse motor |
