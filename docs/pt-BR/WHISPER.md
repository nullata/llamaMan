# Fala para texto (whisper.cpp)

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/WHISPER.md), que é a referência.

*(qualquer nó, GPU ou CPU)* O [whisper.cpp](https://github.com/ggml-org/whisper.cpp) transforma fala em texto. O llamaMan roda o `whisper-server` dele como contêiner irmão, um modelo por instância, do mesmo jeito que roda o llama.cpp, e o serve na API de modelos como os endpoints de transcrição e tradução da OpenAI. Não há nada para ligar: todo nó tem o motor.

<a id="contents"></a>
## Conteúdo

- [Primeiros passos](#getting-started) · [Imagens](#images) · [API](#api) · [Log de requisições](#request-log) · [Limites e comportamento](#limits-and-behaviour)

<a id="getting-started"></a>
## Primeiros passos

**1. Obtenha um modelo.** No lançador, sem nenhum modelo escolhido, escolha **whisper.cpp** em **Inference Engine** e clique em **Models**. A lista traz os modelos multilíngues do próprio whisper.cpp, de `ggerganov/whisper.cpp`, cada um em tamanho completo e quantizado:

| Modelo | Completo | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** inicia um download comum e abre a página **Models**, onde ele aparece em **Downloads**. Quando termina, a lista mostra **downloaded**. Qualquer outro arquivo de modelo do whisper.cpp (`ggml-*.bin`) também funciona: coloque-o no diretório de modelos, ou baixe-o em **Models → Download**. O llamaMan distingue um modelo whisper de outros arquivos `.bin` pelo cabeçalho. A biblioteca o lista com o motor **whisper.cpp** e **Speech to text**.

**2. Lance-o.** Escolha o modelo na biblioteca. O motor já é whisper.cpp, e o formulário mostra só o que o whisper-server usa:

| Configuração | Padrão | Flag | Notas |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | O idioma falado, entre os que o whisper.cpp conhece. Uma requisição pode enviar seu próprio `language` |
| **Threads** | metade dos núcleos do nó | `-t` | Um número inteiro. Vazio ou `0` usa metade dos núcleos que o llamaMan pode usar |
| **CPU only** | desligado | `--no-gpu` | Roda a imagem de CPU sem GPU conectada. Um nó sem GPU sempre roda na CPU |
| **Max Concurrent** | `1`, fixo | | O whisper-server atende uma requisição por vez. As outras esperam no llamaMan, até **Max Queue Depth** |

O formulário também mantém a imagem Docker, GPU Devices, o limite de memória, o idle timeout, o compartilhamento de fila, o reinício automático e **Exclude from Max Models**. Ele esconde os campos do llama.cpp (Context Size, camadas de GPU, sampling, Thinking, limites de tokens, Anti-Loop, entrada de imagem & PDF, Extra Args), e a API recusa os campos exclusivos do llama.cpp para um modelo whisper.cpp.

**3. Envie áudio.** Use como modelo o nome que `/v1/models` lista: o nome do arquivo sem `.bin`, por exemplo `ggml-base`, ou seu **Display Name**. A primeira requisição inicia o modelo, como num modelo de chat.

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

O cliente da OpenAI funciona como está:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

O link no card da instância abre a página de upload do próprio whisper-server.

<a id="images"></a>
## Imagens

| Nó | Imagem |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD, ou tipo de GPU Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (nenhuma imagem ROCm é publicada) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| Sem GPU, ou **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

O tipo de GPU do nó escolhe a imagem (**Settings → Node & limits**). **Settings → Docker Images** tem um card do whisper.cpp com as duas imagens do nó, a da GPU dele e a de CPU, baixadas ou não, e qualquer outra imagem baixada para o whisper.cpp. Lá elas são baixadas, atualizadas e apagadas. Elas não são atualizadas automaticamente. Um lançamento baixa sozinho uma imagem que falta; a instância mostra **starting** com o log vazio até o pull terminar.

A imagem CUDA não inicia sem GPU, então **CPU only** sempre roda a imagem de CPU, inclusive quando uma instância reinicia depois de o interruptor ser mudado. A lista de imagens do formulário segue o interruptor. Outra imagem escolhida no formulário, como um build seu, é mantida como escolhida.

Ainda não verificado em hardware AMD ou Intel; por favor, conte o que funciona.

<a id="api"></a>
## API

As duas rotas ficam na API de modelos (`:42069`), como as rotas de chat:

| Método | Endpoint | Resposta |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | A fala como texto, no idioma falado |
| `POST` | `/v1/audio/translations` | A fala como texto em inglês |

O corpo é `multipart/form-data`, como a API da OpenAI recebe: `file` (o áudio, em qualquer formato que o ffmpeg lê, como mp3, wav, m4a, ogg, flac ou webm) e `model`. Os opcionais `language`, `prompt`, `temperature` e `response_format` vão para o whisper-server como enviados.

`response_format` é `json` (o padrão, `{"text": "..."}`), `verbose_json` (com segmentos e tempos), `text`, `srt` ou `vtt`. A resposta volta com o content type desse formato.

Os erros têm o formato da OpenAI ([Erros de modelo nas rotas de inferência](API.md#model-errors-on-inference-routes)):

| Status | Quando |
|---|---|
| `400` | Sem `file`, um `response_format` desconhecido, ou um arquivo que não é áudio que o whisper.cpp consiga ler |
| `413` | O upload é maior que **Largest audio upload**, também quando enviado sem `Content-Length` |
| `422` | O `model` é um modelo de texto; ou um modelo de fala foi enviado a uma rota de texto (chat, completions, embeddings, rerank, `/v1/messages`, `/api/chat` e `/api/generate` do Ollama) |

**Largest audio upload** fica em **Settings → Node & limits**, para todos os nós (padrão 25 MB). Ele é definido só em Settings; não há variável de ambiente para ele.

`/v1/models` lista os modelos de fala junto com os outros. A API do Ollama (`/api/tags`, `/api/ps`, `/api/show`) os deixa de fora, porque clientes Ollama só conversam. Num cluster, uma requisição para um modelo de outro nó vai para lá com o upload como foi enviado.

<a id="request-log"></a>
## Log de requisições

Com a gravação de requisições ligada, uma transcrição é gravada como um turno de chat: os campos do formulário, o nome, o tamanho e o `sha256` do áudio, e a transcrição como resposta. O áudio em si nunca é guardado. Também nunca é gravado em disco: o llamaMan lê o arquivo enviado na memória, e o whisper.cpp o converte no `/tmp` da instância, uma pasta em memória (`tmpfs`) que some quando a instância para. Cada gravação é sua própria conversa, com o nome do arquivo como título, e o mesmo arquivo enviado de novo entra nela.

O card da instância conta as transcrições como requisições. Os tokens por segundo e o tempo até o primeiro token ficam vazios, já que o whisper.cpp não informa tokens.

<a id="limits-and-behaviour"></a>
## Limites e comportamento

- **Uma requisição por vez** por instância. Para mais ao mesmo tempo, rode o modelo em mais nós num grupo de fila ([Grupos de fila](CLUSTERING.md#queue-groups)).
- **Sem streaming.** A resposta chega quando o arquivo inteiro está pronto.
- **A tradução é só para o inglês**, como no próprio Whisper.
- O limite de modelos conta instâncias whisper.cpp como qualquer outra. **Exclude from Max Models** deixa uma pequena de fora.
- **Use a API de modelos, não a porta própria de uma instância.** Essa porta é o próprio whisper-server, e quem chega nela pode chamar o `/load` dele, que substitui ou quebra o modelo carregado. O llamaMan nunca o chama.
