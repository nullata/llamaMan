# API REST

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/API.md), que é a referência.

Todos os endpoints retornam / aceitam JSON. Os endpoints de gestão precisam de um cookie de sessão (login no navegador) ou `Authorization: Bearer <key>`. Os endpoints de serviço de modelos também exigem uma API key quando `require_auth` está ativado (padrão): `Authorization: Bearer <key>`, ou `x-api-key: <key>` como os clientes Anthropic a enviam. Detalhes de auth: [Authentication](CONFIGURATION.md#authentication-detail).

## Índice

- [Autenticação e chaves](#auth--keys) · [Instâncias](#instances) · [Downloads, modelos, presets](#downloads-models-presets) · [Erros de modelo nas rotas de inferência](#model-errors-on-inference-routes) · [Configurações, sistema, log de requisições](#settings-system-request-log) · [Compatibilidade com Ollama, OpenAI e Anthropic](#ollama--openai-compat)

<a id="auth--keys"></a>
## Autenticação e chaves

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` / `POST` | `/login` | Página de login / autenticar |
| `GET` / `POST` | `/setup` | Configuração do primeiro uso |
| `GET` | `/logout` | Encerrar sessão |
| `GET` / `POST` | `/api/api-keys` | Listar / criar chaves API |
| `DELETE` | `/api/api-keys/<id>` | Revogar |

**Lista de chaves** (`GET /api/api-keys`): de cada chave, `id`, `name`, `prefix`, `created_at` e `last_used_on`, a data UTC (`YYYY-MM-DD`) em que a chave foi aceita pela última vez em qualquer lugar (API de modelos, a porta de uma instância, API de gerenciamento, endpoint MCP da base de conhecimento), ou `null` se nunca foi usada. É gravada no máximo uma vez por dia por chave, então é um dia, não um horário. A chave em si e o hash dela nunca são retornados.

<a id="instances"></a>
## Instâncias

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Listar / lançar |
| `GET` / `DELETE` | `/api/instances/<id>` | Obter / parar e remover |
| `POST` | `/api/instances/<id>/restart` | Reiniciar uma instância parada/dormindo |
| `DELETE` | `/api/instances/<id>/remove` | Remover o registro de uma instância parada |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Tail / stream SSE dos logs |
| `GET` | `/api/next-port` | Obter a próxima porta disponível do pool |
| `POST` | `/api/preview-command` | Renderizar o comando `llama-server ...` equivalente para um corpo de lançamento (usado pela ferramenta "Copy llama.cpp command" da UI; não lança nada) |

**Corpo de lançamento** (`POST /api/instances`): os campos do formulário de lançamento, serializados como JSON. Veja a [Referência das configurações de lançamento](LAUNCH-SETTINGS.md#launch-settings-reference) para cada campo e seu padrão; campos com valor enum (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) aceitam apenas os valores listados lá e usam por padrão o padrão da referência. Campos numéricos deixados como `null` ou omitidos usam o padrão da referência; campos desconhecidos são ignorados. Uma inicialização ou reinício recusado pelo estado atual do node (porta em uso, limite de modelos atingido, uma instância por modelo, uma inicialização já em andamento) retorna `409`.

Casos-limite que vale a pena registrar:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp estima a VRAM), `-2` = **all** (força cada camada), `0` = só CPU (nenhum dispositivo GPU anexado ao container), N positivo = exatamente N camadas.
- `n_cpu_moe_layers`: `0` (padrão) omite ambas as flags MoE. `-1` emite `--cpu-moe` (todos os experts roteados na CPU). N positivo emite `--n-cpu-moe N` (experts das primeiras N camadas na CPU). Inerte em modelos densos.
- `threads`: quando definido, aplica `--threads N` ao llama-server **e** define a cota de CPU do container para N núcleos.
- `threads_batch`: null / omitido → a flag não é emitida e o llama-server recorre ao `--threads`.
- `flash_attn`: valores legados `true` / `false` de configs pré-tri-state são convertidos na leitura (`true` → `"on"`, `false` → `"off"`), então nenhuma migração de armazenamento é necessária.
- Valores quantizados de `cache_type_v` exigem `flash_attn: "on"` - `"auto"` não é uma garantia; o llama-server se recusa a iniciar caso contrário.
- `spec_draft_model` é obrigatório quando `spec_enabled: true` e `spec_type` é qualquer coisa diferente de `"draft-mtp"` - uma requisição sem ele é rejeitada com 400.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / omitido omite a flag. `0` é um valor real distinto de null e é repassado.

<a id="downloads-models-presets"></a>
## Downloads, modelos, presets

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Listar / iniciar |
| `GET` / `DELETE` | `/api/downloads/<id>` | Obter / cancelar |
| `DELETE` | `/api/downloads/<id>/remove` | Remover uma entrada concluída/falha |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Tail / stream SSE |
| `GET` | `/api/models` | Modelos descobertos (inclui `repo_id` quando conhecido; modelos arquivados sinalizados `archived` com `restore_path`) |
| `POST` | `/api/models/delete` | Excluir do disco (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Ler a contagem de camadas dos metadados GGUF |
| `GET` | `/api/disk-space` | Espaço livre/usado no volume de modelos |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Obter / salvar / excluir um preset (`GET /api/presets` lista todos) |
| `GET` | `/api/engines` | Motores de inferência deste node: disponibilidade (com motivo), capacidades, campos de lançamento, catálogo de modelos do Strata, os modelos recomendados do whisper.cpp (cada um com seu estado de download neste nó) e seus idiomas |
| `GET` | `/api/archive` | Status do archive (`enabled`, `available`, `reason`, `free_bytes`) e jobs de movimentação |
| `POST` | `/api/archive` | Arquivar um modelo: `{"path": "/models/..."}` (move a pasta inteira). 409 quando em uso |
| `POST` | `/api/archive/restore` | Restaurar um modelo arquivado: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Cancelar uma movimentação na fila/em execução (origem mantida), ou remover uma concluída |
| `POST` | `/api/engines/strata/download` | Pré-baixar os shards de um modelo Strata (`{"model": "strata/qwen-IQ2_XS"}`, `hf_token_id` / `speed_limit_mbps` opcionais) |
| `POST` | `/api/engines/whisper/download` | Baixar um dos modelos recomendados do whisper.cpp (`{"model": "ggml-base.bin"}`, `hf_token_id` / `speed_limit_mbps` opcionais). 409 quando já está baixado ou tem um download inacabado |

Corpo de download: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. `filename` em branco baixa o repositório inteiro.

Instâncias e presets aceitam um `engine` opcional (`llamacpp` padrão, ou `strata`; inferido de um caminho de modelo `/strata/...`) mais, para Strata, `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (vazio = auto, ou a camada em que cada GPU seguinte começa, p. ex. `18` ou `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (segundos inteiros; vazio = padrão do Strata, `0` = desligado), `strata_conv_cache_mib` (MB; vazio = escolha do Strata, `0` = desligado), `strata_conv_cache_slots` (`1`-`64`; vazio = padrão do Strata, 4) e `strata_route_tail_skip` (`0` = desligado, padrão, ou `1`-`9`; não para o Qwen3.6-35B-A3B nem o Inkling-2-Mini). O Qwen3.6-35B-A3B também aceita `strata_parallel` (`1` a `8`, padrão `1`) e o Inkling-2-Mini de `1` a `64`; qualquer outra família Strata o recusa acima de `1`. Um lançamento a partir de um arquivo `.strata` do Inkling-2-Mini usa `strata` por padrão, e `llamacpp` é recusado para ele. O Qwen4-35B-A3B aceita `strata_kv` (`int8`/`q4_0`/`k8v4`, padrão `int8`), `strata_mtp` (`auto`/`on`/`off`, padrão `auto`) e `strata_loop` (`off`/`on`, padrão `off`); um lançamento a partir do seu arquivo `.strata` também usa `strata` por padrão. Seu `thinking_override` aceita `off`/`low`/`high`/`xhigh`; um `strata_effort` antigo é lido como ele. O Ling-3.2-Air aceita `strata_thinking` (`off`/`on`, padrão `off`), `strata_mtp` (`auto`/`on`/`off`, padrão `auto`) e `strata_tier` (`auto`/`A`/`B`/`C`, padrão `auto`). Cada um também aceita `""`, o padrão: sem flag, então o setup da imagem escolhe (os padrões citados são os da imagem). Os caminhos de modelos Strata são virtuais: `/strata/<family>-<SIZE>`, p. ex. `PUT /api/presets/strata/qwen-IQ2_XS`. Veja [Strata](STRATA.md).

O motor `whisper` (whisper.cpp) aceita `whisper_cpu_only` (`true`/`false`), `whisper_threads` (um número inteiro; `0`, o padrão, é metade dos núcleos do nó) e `whisper_language` (`auto`, o padrão, ou um código de idioma que o whisper.cpp conhece, como `en`). Ele não precisa de `ctx_size`, e `max_concurrent` é sempre `1`. Um arquivo de modelo do whisper.cpp (`ggml-*.bin`) usa `whisper` por padrão, e os outros motores o recusam. Veja [Fala para texto](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Erros de modelo nas rotas de inferência

Quando um modelo não pode ser servido, as rotas Ollama retornam `{"error": "<message>"}` e as rotas OpenAI retornam `{"error": {"message": "<message>", "code": "<code>"}}`. As rotas Anthropic retornam `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, com o tipo conforme o status: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) e `timeout_error` (504).

| Status | Código | Significado |
|---|---|---|
| `429` | `group_full` | Outros nodes hospedam o grupo e a fila de pelo menos um peer está cheia. Tentar de novo pode funcionar. |
| `503` | `group_unavailable` | Outros nodes hospedam o grupo, mas nenhum consegue aceitar a requisição. A mensagem nomeia cada node e o motivo. |
| `503` | `group_stopped` | Todos os membros do grupo neste node estão parados |
| `503` | `model_stopping` | O membro está sendo encerrado |
| `503` | `wake_failed` | O modelo não conseguiu acordar |
| `503` | `wake_timeout` | O modelo não ficou healthy a tempo |
| `503` | `model_limit` | **Max models loaded at once** (Settings → Node & limits) foi atingido e nada pode ser desalojado |

Um modelo simplesmente desconhecido retorna `model '<name>' not found`, como `500` nas rotas Ollama, `503` nas rotas OpenAI e `404` (`not_found_error`) nas rotas Anthropic, sem código. Uma requisição encaminhada que expira em um peer retorna `504`. Um modelo que foi lançado ou já estava carregando, mas nunca fica pronto, retorna `500`, sem código, e a requisição não tenta outro membro. Quando o próprio modelo recusa uma requisição, por exemplo com um prompt maior que o seu contexto, todas as rotas repassam o status e a mensagem do modelo.

<a id="settings-system-request-log"></a>
## Configurações, sistema, log de requisições

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Obter / salvar configurações globais. As chaves por node incluem `eager_wake_enabled` e `eager_wake_polls`; veja [Acordar sob carga](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | Uso de CPU, contagem de núcleos, uso de RAM |
| `GET` | `/api/gpu-info` | VRAM e utilização por GPU (nativo; recorre a exec no container). Uma GPU fora de **GPUs instances may use** vem com `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - sempre aberto, sem auth necessária |
| `GET` | `/api/request-log/conversations` | Conversas recentes com metadados agregados (`limit` na query, padrão 100, máx. 500) |
| `GET` | `/api/request-log/conversations/<id>` | Todos os turnos registrados de uma conversa, mais antigos primeiro |
| `GET` | `/api/request-log/stats` | Métricas agregadas (tokens, média/pico tokens/s, TTFT, latência, erros, contagens transmitidas). `inst_id` + `window_hours` opcionais |

<a id="ollama--openai-compat"></a>
## Compatibilidade com Ollama, OpenAI e Anthropic

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate auto-iniciam).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat auto-inicia). Em um cluster, `/v1/embeddings` é roteado entre os nodes como as outras rotas de inferência.
Anthropic: `/v1/messages` (auto-inicia) e `/v1/messages/count_tokens`, roteadas por `model` como as rotas OpenAI, inclusive em cluster. A key pode vir em `x-api-key`. Os overrides de amostragem só definem `temperature`, `top_p` e `top_k`; Thinking e os limites de tokens se aplicam como na porta da instância. Clientes Anthropic seguem o interruptor de desalojo da API OpenAI.
`/v1/models` traz os campos da OpenAI e os da Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), então os dois SDKs leem a mesma lista. `/v1/models/<id>` retorna um modelo.
Rerank: `/v1/rerank` (também `/rerank`, `/v1/reranking`), roteado por `model` como `/v1/embeddings` e auto-iniciado. A instância precisa rodar o llama-server com `--reranking` (ex.: Extra Args `--reranking`); caso contrário, volta o próprio erro 501 do llama-server.
Modelos de decisão: `/v1/systemone` (auto-inicia) - veja [Modelos de decisão](MODELS.md#decision-models).
Fala para texto: `/v1/audio/transcriptions` e `/v1/audio/translations` (`multipart/form-data`, iniciam automaticamente), roteadas por `model` como as outras rotas, também num cluster. `/v1/models` lista os modelos de fala; a API do Ollama os deixa de fora. Um modelo do tipo errado para a rota retorna `422`, e um upload acima do limite `413`. Veja [Fala para texto](WHISPER.md#api).
Base de conhecimento: `/api/kb/*` (só admin) e o endpoint MCP `/mcp/knowledge` - veja [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Os endpoints node-a-node de cluster usam `X-Cluster-Secret` - veja [Clustering](CLUSTERING.md).
