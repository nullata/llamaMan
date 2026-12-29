# Modelos, downloads e desalojo

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/MODELS.md), que é a referência.

Tudo sobre a biblioteca de modelos: adicionar modelos, mantê-los atuais, como o proxy os escolhe e desaloja, e os ajustes de manutenção.

## Índice

- [Modelos](#models) · [Modelos de decisão](#decision-models) · [Desalojo de modelos](#model-eviction) · [Configurações de download](#download-settings) · [Gerenciamento de imagens Docker](#docker-image-management) · [Arquivamento de modelos](#model-archive) · [Backup e restauração de modelos](#model-backup-and-restore) · [Configurações de limpeza](#cleanup-settings)

<a id="models"></a>
## Modelos

Coloque modelos sob o volume `/models` como arquivos `.gguf`, diretórios de repositório HuggingFace (contendo `config.json`), ou use o botão **Download** na UI. Os modelos de fala do whisper.cpp (`ggml-*.bin`) também vão lá: veja [Fala para texto](WHISPER.md).

<a id="display-name"></a>
### GGUFs divididos e tabelas PLE

Escolha qualquer shard de um GGUF dividido (`…-00001-of-00003.gguf`) e o download baixa todos os shards dele. Alguns repositórios guardam um shard em outro lugar: os builds Qwen4-35B-A3B da ISTA-DASLab trazem só o arquivo 1 de 2, e o arquivo 2 é uma tabela n-gram (PLE) compartilhada por todos os builds, em `ngram/`. O download então baixa os shards que o repositório tem e avisa quais faltam. Baixe também a tabela (o caminho dela, ex.: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, no campo de arquivo único). Um modelo sem uma das partes passa então a receber uma tabela baixada do mesmo repositório (BF16 primeiro) no campo **PLE Table** do formulário de inicialização, passada com `--ple`; altere ou limpe o campo para escolher outra tabela ou nenhuma. Os detalhes do modelo na biblioteca mostram a tabela. Um `--ple` ou `--shard` seu em **Extra Args** tem prioridade. A biblioteca marca essa tabela como **PLE table** e não a oferece como um modelo próprio.

### Nome de exibição

Os modelos são listados pelo radical do nome de arquivo GGUF por padrão. Cada modelo pode ganhar um **Display Name** amigável (no formulário de lançamento). Quando definido, é o id que os clientes de API veem em `/api/tags` e `/v1/models`, então o OpenWebUI mostra `Qwen 2.5 14B` em vez de `Qwen2.5-14B-Instruct-Q4_K_M`. Precisa ser único e não colidir com o nome de arquivo de outro modelo nem com um nome de grupo de fila do cluster.

<a id="model-updates"></a>
### Atualizações de modelos

O botão **Check for updates** (mostrado para modelos com repositório de origem conhecido) compara o arquivo local contra o hash de conteúdo publicado do repositório:

- **Up to date** - o hash registrado casa
- **Update available** - re-baixa para uma pasta de staging e troca atomicamente só quando o download conclui (um pull falho deixa o modelo atual intacto). Recusa com 409 enquanto o modelo está carregado.
- **Verify hash** - hasheia o arquivo local (job em segundo plano com progresso) quando nenhum hash foi registrado ainda

Uma varredura em segundo plano opt-in (**Settings → Download Settings**, veja [Configurações de download](#download-settings)) mantém essas respostas prontas com antecedência.

<a id="decision-models"></a>
## Modelos de decisão

Modelos de decisão respondem perguntas tipadas sobre uma entrada com probabilidades em vez de gerar texto: a API System One introduzida pelo Jev da TypeSafe, servida pelo llama.cpp (imagens construídas depois de 2026-10-05) em `POST /v1/systemone`. GGUFs abertos: Julia-1, Laya, Kev-4B, lev, Clef-Flash, Clef, OpenJev (OpenJev e Clef também aceitam imagens, com seu `--mmproj`). O llama-server os reconhece por `<arch>.decision.type` no GGUF; nenhuma flag é necessária.

- **Detecção.** Escolher um no formulário de lançamento diz isso sob Model Path. Sem um preset o formulário é preenchido para ele: **Exclude from Max Models** ligado, **Web UI** desligado (a página de chat dele não consegue conduzir o modelo), **Parallel Slots** `8` (cada pergunta de uma requisição pega uma vaga, e elas compartilham a entrada), **Embedding Model** desligado (o llama.cpp liga o modo embedding sozinho onde o modelo precisa; forçá-lo não é necessário). Um modelo codificador (estilo BERT) também tem Context, Batch e Micro-batch Size definidos ao comprimento de contexto dele: a entrada inteira precisa caber num micro-batch. O **Clef** (e o Clef-Flash) faz todas as perguntas num único prompt e as lê de uma única passada, então ele pega **Parallel Slots** `1` e Batch = Micro-batch = Context (16384, seu padrão treinado, quando Context está em branco): a requisição inteira (entrada, cada pergunta e opção) precisa caber num micro-batch, ou o llama-server responde "increase the physical batch size".
- **Roteamento.** `POST :42069/v1/systemone` escolhe o modelo por `"model"` como o `/v1/chat/completions` (auto-início, regras de desalojo, encaminhamento de cluster, fila). A requisição é encaminhada sem mudanças (sem sampling overrides). Na porta própria da instância ela passa pela fila do proxy por instância quando esse proxy roda.
- **Os endpoints de chat os recusam** (HTTP 422) - eles não geram texto.
- **Request log:** as respostas, e `input_tokens` como os tokens do prompt (`output_tokens` é sempre 0).
- **Erros:** uma pergunta cujas opções não cabem num batch é rejeitada pelo llama-server ("increase the physical batch size") - aumente Batch Size / Micro-batch Size.

```bash
curl http://localhost:42069/v1/systemone -H "Content-Type: application/json" -d '{
  "model": "Clef-Flash-Q4_K_M",
  "state": "Customer: I was charged twice for my order last week.",
  "questions": {
    "route":   {"type": "choice", "instructions": "Which team?", "criteria": {"billing": null, "shipping": null}},
    "angry":   {"type": "noul",   "instructions": "Is the customer angry?"},
    "urgency": {"type": "score",  "instructions": "How urgent?", "criteria": ["can wait", "today", "right now"]}
  }
}'
```

<a id="model-eviction"></a>
## Desalojo de modelos

**Max models loaded at once** (Settings → Node & limits) limita os modelos de **chat** concorrentes via o proxy. Quando o teto está cheio e um novo modelo de chat é requisitado, o modelo de chat LRU é desalojado:

| Lançador | Desaloja | Não pode desalojar |
|---|---|---|
| **Admin UI** | Gerenciados por Ollama primeiro (LRU), depois lançados por admin | - |
| **Ollama API** | Gerenciados por Ollama (LRU) | Lançados por admin *(por padrão)* |
| **OpenAI / Anthropic API** | Nada *(por padrão; retorna 503 quando cheio)* | Tudo *(por padrão)* |

Três interruptores sob **Settings → App Settings** relaxam esses padrões:

- **Enforce the model limit for admin UI launches** - desalojo LRU silencioso antes do lançamento (gerenciados por Ollama primeiro). Desligado por padrão → a UI pergunta antes.
- **Allow Ollama API to evict admin-launched models** - fallback quando nenhum modelo gerenciado por Ollama está disponível. Desligado por padrão.
- **Allow the OpenAI and Anthropic APIs to evict admin-launched models** - concede às duas APIs o mesmo desalojo LRU do Ollama. Desligado por padrão.

Outros detalhes:

- Todas as instâncias de chat rodando contam (tanto admin UI quanto gerenciadas pelo proxy).
- **Instâncias dormindo ainda contam** (a reserva da vaga persiste durante a pausa ociosa) - mas acordar uma instância dormindo para o próprio modelo nunca é bloqueado pelo teto. Isso inclui um membro de grupo de fila [acordando sob carga](CLUSTERING.md#waking-under-load).
- Instâncias com **Exclude from Max Models** ligado (formulário de lançamento) não contam e nunca são desalojadas: modelos de embedding, modelos de decisão, qualquer coisa pequena que deva ficar ativa. Ligar **Embedding Model** liga-o também, e presets salvos antes de o interruptor existir o herdam da sua configuração de Embedding Model.
- Um limite de modelos `0` desativa a remoção completamente.

<a id="download-settings"></a>
## Configurações de download

Sob **Settings → Download Settings**:

- **Global speed limit (Mbps)** (0 = ilimitado) - limita todo download neste node e se aplica a downloads rodando dentro de um segundo. Por node: num cluster cada node tem seu próprio limite (um valor salvo antes de ele se tornar por-node se aplica a todo node até aquele node salvar o seu)
- **Auto-retry failed downloads** (desligado por padrão) + **Retry count per failed download** (padrão 3)
- **Check models for updates in the background** (desligado por padrão) - worker opt-in que pergunta a cada repositório de origem se um arquivo foi republicado, mais calcula um checksum para qualquer modelo que ainda não tem um. **Update check interval (hours)** padrão 24. Hasheia no máximo um modelo por passada; nunca roda enquanto um download está em andamento.

<a id="docker-image-management"></a>
## Gerenciamento de imagens Docker

**Settings → Docker Images**: baixar qualquer imagem llama.cpp pelo nome, apagar imagens locais antigas (desativado para a imagem padrão; retorna erro se o Docker recusar porque um contêiner a usa) e, opcionalmente, atualizar automaticamente as imagens llama.cpp do nó (a imagem padrão e cada imagem baixada ali) em um agendamento. Cada engine tem seu próprio card com suas imagens, uma linha para adicionar, sua imagem padrão e atualização automática; o card do Strata aparece quando **Strata engine** está ligado (não há origem padrão do Strata; digite o nome). **Pull repo & build latest** baixa o commit mais recente do repositório do Strata (um tarball do GitHub, em `STRATA_SRC_DIR`) e constrói *Built image name* com BuildKit pelo socket do Docker. A atualização automática do Strata baixa de novo as imagens do Strata baixadas e, se o repositório foi baixado, busca seu commit mais recente e reconstrói quando mudou (ou a imagem falta); ela nunca baixa o repositório por conta própria. **Delete image & repo** remove a imagem construída (recusado enquanto uma instância em execução a usa) e o repositório baixado, para um nó que usa uma imagem baixada. Lançamentos do Strata usam **Default Strata image** quando ela está no nó; senão a construída; senão uma baixada. Veja [Strata](STRATA.md). O card do whisper.cpp lista as imagens do whisper.cpp do nó, a da GPU dele e a de CPU, e qualquer outra imagem baixada para ele; veja [Fala para texto](WHISPER.md#images).

<a id="model-archive"></a>
## Arquivamento de modelos

*(opt-in)* Mova modelos de armazenamento rápido para um segundo volume e de volta pela UI, em vez de mexer nos arquivos à mão no host.

**Ative** montando o volume de arquivo no contêiner do llamaMan em `/archive`:

```yaml
    volumes:
      - /opt/backup/llms:/archive
```

Só isso: um volume montado em `/archive` ativa o recurso (defina `ARCHIVE_DIR` só para usar outro caminho no contêiner). Sem ele, o recurso fica oculto. O llamaMan move os arquivos por conta própria, então nenhum caminho `HOST_` é necessário.

**Use-o.**

- Passe o mouse sobre um modelo na biblioteca e clique no ícone de arquivar.
- Modelos arquivados ficam na lista, esmaecidos, com um badge *archived* e um botão **Restore**. Eles não podem ser selecionados para lançamento e nunca aparecem em `/api/tags` / `/v1/models`.
- As movimentações aparecem no painel **Downloads** com progresso, velocidade e tempo restante, e podem ser canceladas.
- Restore devolve um modelo ao seu caminho original, então presets, favoritos, notas e display names voltam com ele.

**O que se move.** A pasta de nível superior inteira de um modelo sob `/models`: a pasta de um download, com cada shard de um GGUF dividido. Um `.gguf` localizado diretamente em `/models` é movido junto com seus irmãos divididos. A pasta de shards de um modelo Strata (`strata/<tag>`) é movida sozinha.

**Segurança.**

- **Mesmo disco:** a movimentação é um rename instantâneo.
- **Entre discos:** o llamaMan copia para uma pasta oculta `.llamaman-partial-*` no destino, faz fsync, confere o tamanho de cada arquivo, renomeia para o lugar, e só então deleta a origem.
- **Falhas:** um cancelamento, uma checagem falha ou pouco espaço livre deixam a origem intacta. Cópias parciais deixadas por um restart no meio de uma movimentação são removidas na inicialização.
- **Uma movimentação por vez.**
- **Recusado** enquanto uma instância usa o modelo (incluindo uma dormindo, ou como modelo draft / mmproj, ou uma instância Strata usando os shards), enquanto um download escreve nele, ou quando o nome de destino já existe. Lançar ou deletar um modelo que está sendo movido também é recusado.

**Limites.** Os jobs de movimentação vivem em memória: depois de um restart do llamaMan a lista fica vazia, e uma movimentação interrompida precisa ser recomeçada (nada é perdido). No modo de cluster cada node arquiva para o seu próprio volume, e os botões aparecem para o node que você está navegando. A movimentação roda nesse node, e o progresso aparece em Downloads com o nome do node. Um node mostra os botões aos seus peers quando roda a versão 2.4.7.1 ou posterior.

<a id="model-backup-and-restore"></a>
## Backup e restauração de modelos

**Settings → App Settings**:

- **Download Stored Models JSON** - exporta todos os modelos varridos + configurações de preset para um JSON com timestamp
- **Restore from JSON** - por modelo: já presente → preset mesclado (valores existentes preservados); ausente mas com uma fonte HuggingFace → na fila para baixar com o preset pré-preenchido; ausente e sem fonte conhecida → reportado como não restaurável

<a id="cleanup-settings"></a>
## Configurações de limpeza

Sob **Settings → Cleanup Settings** (todas rodam periodicamente em segundo plano; só removem/atualizam registros - nunca deletam arquivos de modelo):

- **Auto-clean completed/failed downloads** (padrão 24h) - downloads ativos nunca tocados
- **Auto-clean stopped instances** (padrão 24h) - instâncias rodando nunca removidas
- **Auto-remove stale instance records** (padrão intervalo de 5 min) - reconfere registros `starting`/`healthy`/`sleeping` contra o Docker; aqueles cujo container sumiu são marcados como parados
