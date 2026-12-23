# Arquitetura, fluxo de requisições e decisões de design

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/ARCHITECTURE.md), que é a referência.

Como o llamaMan funciona por baixo dos panos. A visão de node único está no [README](../../README.md#architecture); esta página acrescenta a visão de cluster mais o detalhe profundo.

## Índice

- [Visão do cluster](#cluster-view) · [Como funciona](#how-it-works) · [Portas e como os clientes se conectam](#ports-and-clients) · [Fluxo de requisições](#request-flow) · [Decisões de design e trade-offs](#design-decisions--trade-offs)

<a id="cluster-view"></a>
## Visão do cluster

```mermaid
flowchart TB
  client([Client])
  subgraph A[Node A]
    lmA[llamaMan]
    a1[qwen2.5-14b]
    a2[gpt-oss-20b]
  end
  subgraph B[Node B]
    lmB[llamaMan]
    b1[qwen2.5-14b]
    b2[deepseek-v3]
  end
  db[(Shared MariaDB<br/>presets · instance state · heartbeats)]
  client -->|prompt| lmA
  lmA ==>|forward when peer is less loaded| lmB
  lmA --> a1
  lmA --> a2
  lmB --> b1
  lmB --> b2
  lmA -.- db
  lmB -.- db
  classDef core fill:#4f46e5,stroke:#312e81,color:#fff
  classDef worker fill:#0d9488,stroke:#134e4a,color:#fff
  classDef ext fill:#64748b,stroke:#334155,color:#fff
  class lmA,lmB core
  class a1,a2,b1,b2 worker
  class client,db ext
```

<a id="how-it-works"></a>
## Como funciona

**Containerizado vs bare-metal.** O llamaMan roda em Docker por padrão (`llamaman-net`, alcançando irmãos por nome de container) ou bare-metal no host (alcança os containers spawnados via `localhost` nas portas publicadas). O modo é autodetectado; force com `LLAMAMAN_IN_DOCKER`.

**Clusters heterogêneos.** Cada node tem seu próprio hardware (contagem/fabricante/VRAM de GPU), seus próprios arquivos de modelo no disco, sua própria imagem llama.cpp, e seus próprios overrides de preset com escopo de hardware. O DB compartilhado carrega presets, usuários, chaves API, estado de instâncias por node e heartbeats de cluster - não os arquivos de modelo. Veja [Clustering](CLUSTERING.md).

**Dispatch consciente de fila + roubo de trabalho entre nodes.** Quando dois nodes servem o mesmo modelo (ou o mesmo alias `share_queue_group`), uma requisição recebida para esse nome é roteada ao membro acordado com menos requisições em voo. Membros healthy vêm primeiro, depois os que ainda estão carregando, e membros dormindo só depois de tudo o que está acordado, incluindo fallbacks. Se o node escolhido estiver saturado, seu `RequestGate` ainda tenta passar a requisição a um peer com uma vaga livre em um membro healthy em vez de enfileirá-la. Quando um grupo continua saturado, um membro dormindo acorda antes de ser necessário; veja [Acordar sob carga](CLUSTERING.md#waking-under-load). Membros parados nunca são iniciados para balancear a carga.

**Carregamento de modelos + desalojo LRU.** O proxy de compatibilidade `:42069` auto-lança modelos a demanda. Uma vez atingido **Max models loaded at once** (Settings → Node & limits), a instância não-admin menos usada recentemente é parada para abrir espaço. Instâncias dormindo ainda contam contra a vaga; o idle timeout é um eixo separado. Regras completas: [Desalojo de modelos](MODELS.md#model-eviction).

**Armazenamento resiliente.** O MariaDB está no caminho crítico de toda requisição (a auth lê configurações e chaves a cada chamada). Um espelho JSON local em `DATA_DIR/db_mirror/` grava write-through cada atualização com escopo de node; quando o breaker abre, as leituras recorrem ao espelho e as escritas são registradas em journal e reaplicadas na reconexão. Desligado por padrão, um ajuste para ligar: [Surviving a database outage](CONFIGURATION.md#surviving-a-database-outage-local-mirror).

**Multimodal.** Modelos de visão carregam o projetor `--mmproj` junto ao GGUF principal. OpenAI `image_url` / `file` e Ollama `images[]` ambos funcionam. PDFs são rasterizados página por página, ou tomam um atalho como texto extraído quando o PDF é nativamente digital. Detalhes: [Entrada de imagem e PDF](LAUNCH-SETTINGS.md#image--pdf-input).

**Comportamento ante falhas.** Um container morto é detectado pelo poller e marcado, e a vaga da instância é liberada no próximo tick. Um processo llamaman morto, ao reiniciar, readota containers rotulados que ainda estão de pé (seu gate, proxy sidecar e relay de cauda de log são todos reconstruídos), então nenhuma ginástica de `--restart=always` é necessária. Um node peer que perde sua janela de heartbeat sai do dispatch até voltar.

**Atualize o llama.cpp sem reconstruir o llamaman:** baixe uma imagem `server-*` mais recente pela UI (Settings → Docker Images, veja [Gerenciamento de imagens Docker](MODELS.md#docker-image-management)), ou chame o endpoint de pull. Novas instâncias lançam na imagem nova; as existentes seguem rodando até você reiniciá-las.

<a id="ports-and-clients"></a>
## Portas e como os clientes se conectam

Cada modelo em execução tem sua própria porta, tirada de um pool (`PORT_RANGE_START`–`PORT_RANGE_END`, padrão 8000–8020). Uma porta atende um modelo por vez.

### Use a API de modelos

A forma recomendada de se conectar é a API de modelos do llamaMan: compatível com Ollama, OpenAI e Anthropic, em `:42069` (`LLAMAMAN_PROXY_PORT`) e na porta da UI `:5000`. Um cliente envia um nome de modelo, e o llamaMan inicia ou acorda o modelo, aplica o limite de modelos, enfileira as requisições e as encaminha entre os nodes. A porta própria de um modelo não faz nada disso.

Um modelo pode ser pedido por qualquer um dos nomes que a API lista em `/api/tags` e `/v1/models`:

| Nome | De onde vem | O que uma requisição faz |
|---|---|---|
| Nome do arquivo | O arquivo GGUF, ex.: `Qwen2.5-14B-Instruct-Q4_K_M` | Roda esse modelo neste node |
| **Display Name** | Definido no formulário de inicialização. Substitui o nome do arquivo na lista. | Igual ao nome do arquivo |
| **Queue group name** | Fila compartilhada ligada, com um nome de grupo no formulário de inicialização | Vai para o membro menos ocupado do grupo, em qualquer node. Cada membro continua listado com o próprio nome no seu node, e esse nome chega só àquele deployment. |
| `name@node` | **Settings → Cluster → Advertise hosted node tag** | Roda o modelo só naquele node |
| Modelo de outro node | **Settings → Cluster → Advertise remote node models** | Vai para o node que o tem |

### A porta própria de um modelo

Você pode se conectar diretamente à porta de um modelo. O llamaMan não gerencia essas conexões: sem limite de modelos, sem fila entre nodes, sem acordar uma instância parada. A porta também não é fixa:

| Instância | A porta dela |
|---|---|
| Rodando ou iniciando | Ocupada pela instância |
| Dormindo | Mantida, para acordar na mesma porta |
| Parada | Devolvida ao pool para outras instâncias |
| Iniciada de novo após parar | Pega uma porta do pool: a antiga se ainda estiver livre, senão outra |

### Limite de modelos

**Settings → Node & limits → Max models loaded at once** (padrão 1, por node; antes a variável de ambiente `LLAMAMAN_MAX_MODELS`) limita quantos modelos rodam ao mesmo tempo em um node.

| Caso | Conta no limite |
|---|---|
| Nova inicialização | Sim |
| Instância parada iniciada de novo | Sim, como uma nova inicialização: um modelo ocioso é desalojado para abrir espaço, ou o início é recusado. As regras estão em [Desalojo de modelos](MODELS.md#model-eviction). |
| Instância dormindo acordada | Nenhuma vaga nova. Ela já conta enquanto dorme. |
| Modelo com **Exclude from Max Models** ligado (formulário de inicialização) | Nunca conta, nunca é desalojado |

<a id="request-flow"></a>
## Fluxo de requisições

Uma requisição de chat compatível com OpenAI concreta contra um cluster de dois nodes:

1. O cliente faz `POST /v1/chat/completions` para `nodeA:42069` com o modelo `qwen2.5-14b`.
2. O `nodeA` procura o alvo: é um modelo vivo neste node **e** no `nodeB`. Ambos pertencem ao mesmo grupo de fila efetivo.
3. O dispatcher consulta a carga viva de cada candidato (uma sondagem em cache de curta duração + contador inflight de janela curta) e classifica os membros acordados à frente dos que estão dormindo. Um peer que não responde à sondagem continua candidato pelo seu snapshot, mas fica por último. O `nodeB` está menos carregado → a requisição é encaminhada à URL de anúncio do `nodeB` (sua porta `:5000` de UI/API) no mesmo caminho.
4. O `nodeB` reivindica uma vaga de gate (429 se a fila está cheia e nenhum peer tem espaço). Se os sampling overrides estão ligados, eles são injetados. Se existe um sidecar por instância (idle / max-concurrent / proxy-sampling), a requisição chega primeiro ao sidecar, que acorda o container se ele está dormindo.
5. O sidecar encaminha ao `llama-server` na porta interna. O stream volta pelo sidecar → `nodeB` → `nodeA` → cliente.
6. No fim do stream: o worker do request-log registra TTFT / throughput / contagem final de tokens; a vaga de gate é liberada; o timestamp LRU é atualizado para que esta instância não seja desalojada em seguida.

Se o `nodeB` tivesse caído entre o heartbeat e esta chamada, o dispatcher teria detectado o erro de conexão e reescolhido o próximo candidato (localmente neste caso). O mesmo acontece se a fila do `nodeB` estiver cheia, ou se ele não puder atender a requisição porque seu membro está parando ou parado, ou porque não conseguiu acordar. Se nenhum node puder aceitar a requisição, o cliente recebe um `429` ou `503` nomeando cada node e o motivo.

<a id="design-decisions--trade-offs"></a>
## Decisões de design e trade-offs

- **Um worker gunicorn, `gthread`, `preload_app=False`.** O estado vivo (instâncias, gates, downloads, proxies ociosos) são dicts Python em memória; multi-worker o fragmentaria. A concorrência vem de threads (`threads=32` - dimensionado para gerações encaminhadas de cluster segurando uma thread durante toda a sua duração). Compromisso: sem escala horizontal dentro de um host; escale adicionando nodes de cluster.
- **`LLAMAMAN_NODE_NAME` é obrigatório.** É a chave de particionamento do armazenamento. Mudá-lo após o primeiro boot deixa as linhas daquele node órfãs. Compromisso: uma variável de ambiente extra exigida até para instalações de node único, mas um DB compartilhado permanece consistente em todo o cluster e linhas legadas são adotadas automaticamente no primeiro boot.
- **O node de entrada segura a conexão.** Uma requisição encaminhada mantém uma thread tanto no node de entrada quanto no alvo durante toda a geração - sem dispatch no lado do cliente, assim qualquer cliente OpenAI/Ollama funciona sem mudanças. Compromisso: o pool de threads do node de entrada limita a inferência cross-node concorrente.
- **Encaminhamento de sentinelas.** Valores llama.cpp como `-2 = all` para `--n-gpu-layers` ou `-1 = --cpu-moe` são repassados literalmente em vez de traduzidos do nosso lado. Compromisso: frágil contra o upstream mudar o que essas sentinelas significam, mas zero deriva de tradução e cada release do llama-server aterrissa no mesmo dia.
- **Estado em memória, o DB é o espelho.** A verdade de runtime são os dicts de nível de módulo sob um lock; o DB é um espelho durável. Compromisso: um crash entre pontos de save perde segundos, não requisições - cada chamada que muda estado tira um snapshot para o backend antes de retornar.
- **O `ResilientBackend` é desligado por padrão.** Com um MariaDB compartilhado, um ajuste liga um espelho JSON local + journal de escrita para que uma queda do DB não dê 500 em toda requisição nem falhe o startup. Desligado por padrão para que deployments de DB único mantenham o caminho de código mais simples. Compromisso: o modo espelho reconcilia em bloco as linhas com escopo de node na reconexão, então não serve a um cluster onde dois nodes mutam concorrentemente os mesmos dados particionados (eles não mutam, por design).
