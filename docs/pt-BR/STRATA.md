# Motor Strata

> **Observação:** esta é uma tradução e pode estar desatualizada em relação à [versão em inglês](../en/STRATA.md), que é a referência.

*(opt-in, NVIDIA ou AMD)* O [Strata](https://github.com/Niko1221/Strata) roda a família de mixture-of-experts Qwen3.8-Flash-Next (e suas variantes Coder, Swift 1.5 e Unsloth), o Qwen3.6-35B-A3B e o Inkling-2-Mini em GPUs NVIDIA ou AMD (ROCm) de consumo mais RAM do sistema. O llamaMan pode lançar, monitorar, fazer proxy de, dormir/acordar e parar instâncias Strata ao lado das de llama.cpp. O comportamento do llama.cpp não muda: a camada de motores (`core/engines/`) mantém o lançamento do llama.cpp byte por byte idêntico (testado por snapshot).

## Índice

- [Primeiros passos](#getting-started) · [Qwen3.6-35B-A3B e fine-tunes](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash e Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Limites e comportamento](#limits-and-behaviour) · [Notas de design e verificação](#design-notes-and-verification)

<a id="getting-started"></a>
## Primeiros passos

**1. Consiga uma imagem.** Para AMD, veja [AMD (ROCm)](#amd-rocm) abaixo. Para NVIDIA (o host precisa do driver NVIDIA **580+**, i.e. CUDA 13, e do NVIDIA Container Toolkit). Depois de habilitar o Strata (passo 2), ou baixe uma em que você confie pelo nome em **Settings → Docker Images** (motor *Strata* na linha de pull), ou use **Pull repo & build latest**, que baixa o repositório para `STRATA_SRC_DIR` e constrói **Built image name** através do socket Docker para as gerações de GPU do node (lidas do driver; todas as suportadas se isso falhar), ou construa-a à mão:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

O upstream publica uma imagem ROCm por família de GPU. Baixe a da sua placa em **Settings → Docker Images** (motor *Strata*), ou defina-a como **Default Strata image**:

| Placa | Imagem |
|---|---|
| Série RX 9000, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| Série RX 7000 (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- O node precisa rodar em modo ROCm: detectado por uma placa AMD, ou **GPU type** `rocm` (Settings → Node & limits). Com **GPU type** `vulkan` o Strata é recusado, porque o modo Vulkan não repassa `/dev/kfd`. Defina **GPU type** `rocm` também quando houver uma iGPU Intel ao lado da placa AMD.
- *Pull repo & build latest* fica oculto em nodes AMD: o Dockerfile do repositório compila só o motor CUDA.
- Uma imagem contém uma família de GPU, então um node com placas de duas famílias (ex.: RX 7900 XTX + RX 9070) precisa de **GPU Devices** fixado em uma família.
- RX 6000 (RDNA 2) e a 780M não têm imagem publicada e não são suportadas.
- Ainda não verificado em hardware AMD; por favor, relate o que funciona.

**2. Ative** no nó do llamaMan: ligue **Strata engine** em **Settings → Node & limits**. Settings → Docker Images então mostra o card do Strata: as imagens do Strata baixadas, a construída (commits baixado e construído, o botão de build) e sua atualização automática. O formulário de lançamento oferece Strata quando uma delas está no nó.

**3. Lance.** A biblioteca de modelos ganha uma entrada virtual por família × tamanho: `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(experimental)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Cada uma é sua própria instância e container, então trocar de modelos funciona como no llama.cpp: lance ou acorde outra instância, com as regras usuais de [desalojo](MODELS.md#model-eviction) (uma instância Strata é um modelo de chat). As entradas também aparecem em `/api/tags` e `/v1/models`, e as requisições podem usar o id (`strata/qwen-IQ2_XS`, qualquer caixa, `:tag` ignorado) ou o nome servido próprio do Strata (`qwen3.8-flash-next-iq2_xs`).

O formulário de lançamento esconde os campos exclusivos de llama.cpp (GPU layers, MoE, threads, parallel, KV types, flash attention, spec decoding, mmproj, DRY, extra args) e mostra **Image Input** (no / GPU / CPU), **KV Cache** (padrão do Strata int8, `int8`, `q4_0`, `k8v4`) e **Low-RAM Mode** (auto / on / off). A API rejeita campos exclusivos de llama.cpp definidos para um modelo Strata.

O dropdown **Inference Engine** oferece o Strata para um arquivo que o Strata consegue rodar (um dos arquivos de modelo dele ou um fine-tune do Qwen3.6-35B-A3B, marcado *Strata* na biblioteca) num node que consegue rodá-lo e tem a imagem dele. Sem modelo selecionado ele é oferecido livremente, e o botão **Models** ao lado abre o catálogo pronto para baixar. O Strata fica acinzentado enquanto um modelo que ele não consegue rodar está selecionado - clique de novo nesse modelo para desmarcá-lo (o formulário de lançamento volta ao estado sem modelo) e a opção é liberada. Um arquivo `.strata` do Inkling-2-Mini também aparece na biblioteca, e o Strata é seu único motor: selecioná-lo escolhe o Strata e deixa o llama.cpp acinzentado.

**Primeira inicialização.** Nas famílias Flash-Next, o Strata baixa ~58-111 GB, prepara seu "pack" e busca sua camada MTP antes de o servidor abrir sua porta ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) é menor e pula a camada MTP); inicializações seguintes vão direto ao carregamento (1-3 minutos). O card da instância mostra *setting up → downloading (com %) → preparing pack → loading* parseado do log do container, e o botão Logs transmite o log. Duas formas de baixar:

- **Deixe o Strata baixar** no seu volume `/data` (padrão).
- **Pré-baixe com o llamaMan** (botão na seção Strata, ou `POST /api/engines/strata/download`): uma entrada comum na aba Downloads (progresso, pausa/retomada, retry, tokens HF, limites de velocidade) que busca os shards da revisão do Hugging Face fixada pelo Strata para `MODELS_DIR/strata/<tag>/`. Concluídos, eles são bind-montados no container e o setup do Strata os usa em vez de baixar. Um lançamento é recusado enquanto esse download ainda está rodando. A camada MTP (~5 GB) e o pack ainda são preparados pelo Strata na primeira inicialização.

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B e fine-tunes

O Qwen3.6-35B-A3B tem seu próprio caminho de motor no Strata e é um único arquivo GGUF, sem pack nem camada MTP separada.

| Tamanho | Download | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Fine-tunes funcionam.** Qualquer GGUF único na biblioteca de modelos pode rodar no Strata se seu nome terminar em um desses tamanhos e, além disso, seu nome contiver `35B-A3B` ou a arquitetura do arquivo for `qwen35moe`. O llamaMan o monta sob o nome publicado, e o Strata avisa sobre uma build diferente, mas não a recusa. Os clientes o endereçam como `strata/qwen36-<size>`, como `qwen3.6-35b-a3b-<size>` ou por um nome de grupo de fila, não pelo nome próprio do fine-tune.

- **Requisições simultâneas.** O campo **Requests at Once** do formulário de lançamento (`strata_parallel`, 1 a 8, padrão 1) define quantas requisições rodam juntas, e o Max Concurrent o acompanha. Cada vaga extra tira cerca de 1.5 GB de VRAM dos experts com contexto de 32K, e em placas de 12 ou 16 GB no modo híbrido mais vagas deixam toda requisição mais lenta. Alterá-lo não exige novo setup.
- **Contexto** é limitado a 262144 tokens, o comprimento treinado do modelo.
- **Imagens estão desligadas por enquanto.** Seu codificador de imagens ainda não é baixado nem montado.
- **Uma GPU.** O Strata usa apenas a primeira GPU neste caminho. KV Cache, Low-RAM Mode e Layer Split não se aplicam e ficam ocultos.
- **Trocar de arquivo refaz o setup.** Dois arquivos do mesmo tamanho compartilham um id de modelo, uma config de execução e um tokenizer no volume. Lançar um arquivo diferente roda o setup e reconstrói o tokenizer, e eles não podem rodar lado a lado em um node.
- **Imagens mais antigas.** Se o motor da imagem não tiver esta família, o setup para e o card da instância pede para atualizar a imagem.

## Inkling-2-Mini

O Strata roda o Inkling-2-Mini da Thinking Machines (26.4B-A3.4B) com um motor próprio (`strata-inkling`, em `shapes/inkling2` da imagem). Cada tamanho é um arquivo, montado com seu nome publicado como o Qwen3.6-35B-A3B. O llamaMan lista os tamanhos que o `setup.py` da imagem lista (`INKLING_FAMILIES`):

| Tamanhos | Origem | Download |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | As builds `.strata` próprias do Strata (`strata-engine/Inkling-2-Mini-Strata`), com o drafter DSpark embutido | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Os GGUFs da Unsloth (`unsloth/Inkling-2-Mini-GGUF`, no commit que o Strata fixa) | 7.8-22.9 GB |

Baixe um tamanho pelo catálogo **Models** e lance-o pela biblioteca de modelos. Os arquivos `.strata` aparecem lá com um selo *STRATA* e rodam só no Strata. Os clientes o endereçam como `strata/inkling-2-mini-<size>` ou `inkling-2-mini-<size>`.

- **Requisições simultâneas:** de 1 a 64. O setup posiciona os experts com espaço para essa quantidade de slots, então mudar o valor roda o setup de novo.
- **Contexto:** até 1M tokens (menu do setup: 8K-256K).
- **Imagens:** o setup baixa o leitor `Inkling-2-Mini-Vision.strata` (0.64 GB) para o volume de dados na primeira vez que as imagens estão ligadas. Os arquivos `mmproj` da Unsloth são projetores do llama.cpp, que o motor do Strata não consegue ler.
- **O drafting nos tamanhos GGUF fica desligado.** O llamaMan baixa só o arquivo do modelo, e o setup só faz drafting quando há um arquivo de drafter DSpark ao lado dele. As builds `.strata` levam o drafter dentro do arquivo.
- KV Cache, Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

## Qwen4-35B-A3B

O Strata roda o Qwen4-35B-A3B da Qwen em um motor próprio (`strata-q4-lite`, Strata 0.2.26 em diante). O llamaMan lista os builds que o `setup.py` da imagem lista (`QWEN4_FAMILIES`):

| Build | Para | Download | RAM |
|---|---|---|---|
| `Compact` | uma placa de 12-16 GB | 23.5 GB | 24 GB |
| `Balanced` | uma placa de 24 GB | 34.7 GB | 35 GB |
| `Ultra` | uma placa de 32 GB ou mais | 40.1 GB | 40 GB |

Cada build é um arquivo `.strata`, e o setup também lê os arquivos ao lado dele: a tabela PLE (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11,5 GB), o sidecar MTP, o arquivo Loop e o tokenizer. Baixar um build pelo catálogo **Models** traz todos para `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` em um único download (os tamanhos acima já os incluem), e o llamaMan monta essa pasta. A tabela PLE não aparece na biblioteca de modelos. Um arquivo de build cuja pasta não tenha algum deles é recusado no lançamento. Os clientes o chamam de `strata/qwen4-35b-a3b-<build>` ou `qwen4-35b-a3b-<build>`.

- **KV Cache** (`strata_kv`): int8 (padrão), k8v4 (cerca de 23% menor) ou q4_0 (cerca de 45% menor). Um formato menor também reduz cada conversa no Conversation Cache, com respostas um pouco menos exatas.
- **Drafting** (`strata_mtp`): auto (o motor decide pela placa), on ou off.
- **Loop** (`strata_loop`): desligado por padrão. O modelo passa por cada palavra duas vezes: mais lento, mas respostas melhores com muito menos raciocínio. O MTP fica desligado enquanto o Loop estiver ligado.
- Mudar qualquer um dos três roda o setup de novo. Cada um também tem **Image default**, o padrão do formulário: o llamaMan não passa flag e o setup da imagem escolhe (os padrões citados aqui).
- **Thinking** (`thinking_override`, a configuração do llamaMan para qualquer modelo) oferece os níveis deste modelo: off / low / high / x-high. Uma mudança vale a partir da próxima requisição, sem setup. Um Thinking Effort (`strata_effort`) salvo por uma versão anterior é mantido como nível de Thinking.
- **Uma requisição por vez.** **Contexto:** até 512K tokens.
- **Imagens desligadas.** O motor ainda não lê imagens com os builds `.strata`.
- **Os builds GGUF da Unsloth** (`UD-Q4_K_XL` 36,2 GB, `UD-IQ4_XS` 32,0 GB, `UD-IQ3_XXS` 28,7 GB, os dois shards de cada) são baixados pelo catálogo ou executados pela biblioteca. No primeiro launch o setup os prepara para a engine e grava cerca de 20-27 GB (uma visão trunk, um pack e o drafter MTP, que ele baixa do repo da Qwen) em `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, então os launches seguintes os reutilizam. Seus arquivos são só verificados, nunca alterados. Contexto de até 1M tokens; sem Loop (o arquivo dele não está no repo da Unsloth).
- **Builds de outros repositórios** (23, de 23,1 a 60,0 GB): os arquivos GSQ-RCO da ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), os abliterated de `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` e `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, os Swift da ukisai (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) e os Uncensored da AtomicChat (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). Um download baixa o primeiro arquivo do build do seu repositório, no commit que o Strata fixa, e a tabela de palavras do repositório da Unsloth. A tabela é salva ao lado do primeiro arquivo como `<file>-00002-of-00002.gguf`, então a biblioteca mostra um só modelo, e o llamaMan a monta com o nome próprio da tabela para o setup. Cada build mantém a sua própria cópia da tabela (11,5 a 21,8 GB). O setup os prepara como os da Unsloth.
- **Ainda não listados:** a tabela PLE Q8_0. O log do llamaMan nomeia as famílias que uma imagem lista e o llamaMan não suporta.
- Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash e Ling-3.2-Air

O Strata executa o Hy4.1-Flash da Tencent e o Ling-3.2-Air da inclusionAI (104B-A7.4B) em engines próprias. O llamaMan lista os builds que o `setup.py` da imagem lista (`HY4_FAMILIES`, `LING32_FAMILIES`):

| Modelo | Build | Download |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172,8 a 197,1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127,8 a 170,0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93,6 a 124,3 GB |
| Ling-3.2-Air | `SQ-96` | 88,7 GB |

Cada família guarda seus builds em uma pasta, `MODELS_DIR/strata/hy4-flash/` ou `MODELS_DIR/strata/ling-3.2-air/`, e o llamaMan monta essa pasta. Os clientes os chamam de `strata/hy4-flash-<build>` e `strata/ling-3.2-air-SQ-96`.

- O **Hy4.1-Flash** (Strata 0.2.44 e posteriores): um download por build traz cada um dos seus arquivos do próprio repositório: o arquivo do modelo (em duas partes nos builds da AngelSlim e da Xylolabs) de `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` ou `Xylolabs/Hy4.1-flash-GGUF`, o drafter DFly2.1 de `strata-engine/Hy4.1-Flash-Strata` (o de um build GSQ-RCO, do repositório da ISTA-DASLab) e o leitor de imagens do repositório da ISTA-DASLab. Um build GSQ-RCO também lê do SSD, enquanto responde, o arquivo Engram de 126,7 GB (`Hy4.1-flash-Engram-BF16.gguf`); os builds GSQ-RCO o compartilham, então um build posterior o mantém. Os builds da AngelSlim têm a mesma segunda parte (63,4 GB), e os da Xylolabs também (35,6 GB), mas cada build baixa a sua própria cópia: o setup só lê da pasta os arquivos do próprio build. Contexto de até 1M tokens. Imagens funcionam (`strata_vision`). **Drafting** (`strata_mtp`): auto ou off.
- **Os builds do Hy4.0** (`SQ-64`, `SQ-96`, `SQ-128`, arquivos `.strata`) agora são os `legacy_models` da tabela. O setup ainda os executa, então um nó que já tem um continua com ele na lista, junto com o arquivo Engram (`Hy4-Flash-Engram-Q8.strata`); eles não são mais oferecidos para download. Contexto de até 128K tokens; imagens desativadas.
- O arquivo do modelo **Ling-3.2-Air** fica no Hugging Face em duas partes. O download baixa uma parte por vez, a acrescenta ao arquivo e a apaga, então o disco precisa de cerca de 130 GB no pico. O sidecar MTP e o arquivo Vision vêm junto. Contexto de até 256K tokens; imagens funcionam (`strata_vision`).
  - **Thinking** (`strata_thinking`): desativado por padrão. Uma requisição ainda pode pedir o contrário.
  - **Drafting** (`strata_mtp`): auto (a engine decide), on ou off.
  - **Memory Tier** (`strata_tier`): auto, A (tudo na memória de vídeo, uma placa de cerca de 88 GB), B (os experts mais usados na memória de vídeo, o resto na RAM) ou C (uma parte na RAM, o resto lido do SSD, lento).
  - Mudar qualquer um dos três executa o setup de novo. Cada um também tem **Image default**, o padrão do formulário: o llamaMan não passa flag e o setup da imagem escolhe (os padrões citados aqui).
- **Uma requisição por vez.** Os arquivos Engram, MTP e Vision não aparecem na biblioteca de modelos, e um build cuja pasta não tenha algum deles é recusado no launch.
- KV Cache, Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

O Strata roda o Muse-Glimmer 1.5 30B da Meta, um modelo denso que também lê imagens, em uma engine própria (`strata-glimmer`, Strata 0.2.44 e posteriores). O llamaMan lista cada build que o `setup.py` da imagem lista (`GLIMMER_FAMILIES`), incluindo os estendidos. Cada build é um GGUF de um destes repositórios, no commit que o Strata fixa:

| Builds | Repositório |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | os repositórios CHiPS-Abliterated do Kujirachan |

- **Um download por build** baixa o arquivo do modelo, o drafter DFlash-2 (cerca de 1,6 GB) e o leitor de imagens (cerca de 2 GB), cada um do seu próprio repositório (o drafter de um build da Unsloth vem do repositório da ISTA-DASLab). Com os três, um build tem entre cerca de 14 e 59 GB.
- Todos os builds ficam em `MODELS_DIR/strata/glimmer/`, que o llamaMan monta; um segundo build mantém o drafter e o leitor de imagens que já estão lá. Os clientes os chamam de `strata/glimmer-<build>`.
- Contexto de até 1M tokens. Imagens funcionam (`strata_vision`).
- **Requests at Once** (`strata_parallel`): de 1 a 64. O setup planeja a memória para elas, então um número novo roda o setup de novo.
- **Drafting** (`strata_mtp`): auto (a engine decide), on ou off.
- **Thinking** oferece os níveis do Glimmer: low, medium, high e xhigh (o padrão do Strata). Não há off: o Strata o trata como low.
- KV Cache, Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

O Strata roda o NemoChonk-Nano-95B-A7B da Mistral AI (Mistral 5 Nano), que também lê imagens, em uma engine própria (`strata-nemochonk`, Strata 0.2.44 e posteriores). O llamaMan lista os builds que o `setup.py` da imagem lista (`NEMOCHONK_FAMILIES`):

| Builds | Repositório | Download |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31,0 a 42,8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53,6 GB, 41,0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53,6 GB, 41,0 GB |

- **Um download por build** baixa o arquivo do modelo do seu repositório e, de `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`, o leitor de imagens (cerca de 1,7 GB), o drafter DMTP5 (cerca de 1,1 GB) e os arquivos do tokenizador, que vão para `tokenizer/` na pasta, como no repositório. O repositório de um build CHiPS guarda o arquivo com o nome do build oficial; o llamaMan o salva com o nome próprio, então ele nunca substitui o build oficial.
- Todos os builds ficam em `MODELS_DIR/strata/nemochonk/`, que o llamaMan monta; um segundo build mantém os arquivos que já estão lá. Os clientes os chamam de `strata/nemochonk-<build>`.
- O repositório oficial é seguido em `main`; os repositórios GSQ-RCO e CHiPS ficam nos commits que o Strata fixa.
- Contexto de até 1M tokens. Imagens funcionam (`strata_vision`). Uma requisição por vez.
- **Drafting** (`strata_mtp`): auto (a engine decide), on ou off.
- **Thinking** oferece low, high e xhigh; o Strata lê xhigh como o max do NemoChonk.
- Os GGUFs da comunidade que a tabela também lista não são oferecidos.
- KV Cache, Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

O Strata roda o DeepSeek-V4.1-Flash-1214, que também lê imagens, em uma engine própria (`strata-dsv41`, Strata 0.2.44 e posteriores). O llamaMan lista os builds que o `setup.py` da imagem lista (`DSV41_FAMILIES`):

| Builds | Repositório | Download |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223,5 a 258,4 GB com o Engram IQ4_NL |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315,9 a 350,9 GB com o Engram MXFP8 |

- **Um download por build** baixa suas cinco partes, o drafter DSpark-3 (cerca de 8,5 GB) e o leitor de imagens de `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, além da tabela Engram no formato escolhido ao lado do botão Download: IQ4_NL (um GGUF de cerca de 111 GB, o padrão) ou MXFP8 (os dois últimos safetensors de `deepseek-ai/DeepSeek-V4.1-Flash-1214`, cerca de 203 GB). O setup usa o que estiver na pasta; basta um deles para iniciar.
- Todos os builds ficam em `MODELS_DIR/strata/deepseek41/`, que o llamaMan monta; um segundo build mantém os arquivos que já estão lá, o Engram também. Os clientes os chamam de `strata/deepseek41-<build>`; o Strata os serve como `deepseek-v4.1-flash-<build>`.
- Os dois repositórios são seguidos em `main`.
- Contexto de até 1M tokens. Imagens funcionam (`strata_vision`). Até 8 requisições por vez (`strata_parallel`); o setup planeja a memória para elas, então um número novo configura de novo.
- **Drafting** (`strata_mtp`): auto (a engine decide) ou off.
- **Thinking** oferece low, medium, high e xhigh; o Strata lê xhigh como o max do DeepSeek.
- KV Cache, Low-RAM Mode, Layer Split e Skip Rarely Used Experts não se aplicam e ficam ocultos.

<a id="limits-and-behaviour"></a>
## Limites e comportamento

- **Uma requisição por vez** (exceto [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) e [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent é forçado a 1; requisições seguintes enfileiram no gate do llamaMan (Max Queue Depth, depois 429).
- **RAM.** O Strata carrega 32-62 GB na RAM (`--ulimit memlock=-1` é sempre definido). Um **System Memory Limit** força o modo Low-RAM para ligado (o setup do 0.2.x vê o limite do container, mas imagens mais antigas leem só a RAM do host); a UI avisa abaixo de ~64 GB. A partir do 0.2.17, o setup deixa 17 GB livres em vez de 24 para o orçamento de RAM do Unsloth UD-Q4_K_XL / UD-IQ4_XS, e o llamaMan move uma vez, na próxima inicialização, os orçamentos configurados no 0.2.16 para a nova regra.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) fica desligado por padrão a partir do Strata 0.2.17. Escolher um rank (7 é o "On" do Strata) decodifica mais rápido, mas as respostas diferem levemente do modelo completo. O valor é gravado na run config do modelo a cada inicialização, então mudá-lo não exige novo setup. Não é oferecido para o Qwen3.6-35B-A3B.
- **Conversation Cache** (`--conversation-cache-mib`) e **Conversations Kept** (`--conversation-cache-slots`). Quando outra requisição chega entre os turnos de uma conversa, o Strata deixa a conversa de lado na RAM para que o próximo turno continue de onde parou em vez de ler o prompt inteiro de novo. O próprio Strata dimensiona essa RAM (40% do que fica livre após o carregamento, no máximo 8 GB), e uma conversa que não cabe é descartada: uma conversa do Qwen4-35B-A3B com 54K tokens precisa de cerca de 1,1 GB. Vazio mantém a escolha do Strata (4 conversas); um Conversation Cache de 0 o desliga. Ambos são gravados nos `user_args` da run config a cada início, então mudá-los não exige setup. Um motor que não tem a opção inicia sem ela, e o log de início avisa.
- **Novo pin do Coder (0.2.17).** O Strata agora fixa um novo shard 1 IQ1_M para o modelo Coder, do mesmo tamanho do antigo. Um Coder baixado antes pelo llamaMan continua funcionando, mas o setup o reporta como "not the published file" e serve os pesos antigos. Para passar ao novo build, apague a pasta do modelo em `MODELS_DIR/strata/`, baixe-o de novo e reinicie.
- **As configurações ficam fixadas no setup do Strata.** Context / image input / KV / Low-RAM / GPU pinning são registrados por modelo no volume de dados. O llamaMan lembra as configurações com que cada modelo ficou healthy por último e passa `REINSTALL=1` só quando elas mudam (os arquivos são reutilizados).
- **Idle timeout** funciona (o sono para o container; a próxima requisição o acorda), mas um cold start leva minutos e a requisição que desperta espera por ele (**Strata load timeout**, Settings → Node & limits).
- **Uma instância por modelo Strata por node** (instâncias de um modelo compartilham seu setup no volume).
- **Só NVIDIA ou AMD (ROCm).** A opção fica indisponível, com o motivo, em nodes Intel / Vulkan / CPU e quando **Strata engine** (Settings → Node & limits) está desligado. Num cluster cada node anuncia seus motores, então só nodes capazes oferecem modelos Strata.
- O llamaMan bare-metal alcança o Strata do mesmo jeito que o llama-server (porta publicada em `LLAMA_HOST_ADDR`).

---

<a id="design-notes-and-verification"></a>
# Notas de design e verificação

Esta página cobre como a integração funciona, em que ela se apoia no upstream, seus limites, e como verificá-la num host NVIDIA
real.

As referências de upstream apontam para o commit `99f3dbd` (2026-10-03) do Strata.

<a id="how-it-fits"></a>
## Como se encaixa

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- O motor de uma instância é `config["engine"]`. Um valor ausente significa llama.cpp, então cada linha de instância,
  preset e rótulo de container existente continua significando o que significava. Configurações llama.cpp nunca são
  carimbadas com a chave, porque isso mudaria o rótulo `llamaman.config` do container. `tests/fixtures/llamacpp_container_spec.json` guarda os
  kwargs de `containers.run` pré-refatoração de 9 configs × 5 fabricantes GPU, e `tests/test_engines.py` verifica que eles
  estão inalterados.
- Nenhuma migração de armazenamento é necessária. Presets e instâncias são blobs JSON em ambos os backends (`presets.json` /
  `state.json`, e as colunas TEXT `data` do MariaDB), então `engine` e `strata_*` são chaves aditivas.
- Cada modelo Strata é uma entrada virtual, `/strata/<family>-<SIZE>` (id `strata/<family>-<SIZE>`), e é sua própria
  instância e container. Trocar de modelos, desalojar, dormir e acordar funcionam como funcionam para arquivos GGUF.
- `_run_container` pega o `container_spec()` do motor e acrescenta os dispositivos GPU que o motor pede. Um container
  Strata recebe:

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images) (senão a imagem Strata construída, depois uma baixada) |
  | command | nenhuma (o entrypoint só lê variáveis de ambiente) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (famílias Flash-Next; gravado no `env` da run config como `STRATA_ROUTE_TAIL_SKIP`), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept; gravados nos `user_args` da run config pelo `CONV_CACHE_SCRIPT`), `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`? (só famílias com caminho próprio; requisições simultâneas; o setup do Inkling-2-Mini também o recebe como `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`, ou na AMD `/dev/kfd` + `/dev/dri`, os GIDs render/video do host e `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)) |
  | mounts | volume de dados → `/data`; logs; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>` (`<family>-<SIZE>` para não-qwen; a pasta de shards sensível a caixa do setup.py) (rw), quando o llamaMan tem shards completos, e também um modelo de arquivo único lançado da biblioteca, seja qual for o nome |
  | mem_limit | do System Memory Limit (força `LOW_RAM=on`) |
  | network / ports / labels | como para o llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

<a id="answers-to-the-open-questions"></a>
## Respostas às questões em aberto

1. **Prontidão.** O `/health` responde `{"status": "ok", ..., "service": "strata"}` antes do gate de chave de API
   (`serve/server.py:2172`). A porta HTTP só abre depois que o modelo carregou: `serve()` roda em
   `server.py:3008`, depois de o motor iniciar em `:2925`. Enquanto o Strata está baixando ou carregando, conexões são
   recusadas, então a checagem de saúde existente do llamaMan (`status == "ok"`) não precisa de caso especial. O `/v1/models` retorna uma lista
   vazia enquanto o modelo está descarregado no modo lazy (`server.py:2190`), então não é um bom sinal de prontidão.
   O `/v1/status` precisa da chave de API quando uma está definida.
2. **Configurações.** Tudo é passado como uma variável de ambiente lida pelo `docker-entrypoint.sh`: `HOST`, `PORT`, `API_KEY`,
   `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION` (`:14-24`). Argumentos de comando são ignorados,
   porque o entrypoint reconstrói `$@` (`:42`, `:65`). O GPU pinning usa a numeração de container: o runtime NVIDIA (ou `ROCR_VISIBLE_DEVICES` na AMD)
   renumera as GPUs do host que o llamaMan anexa, então host `1,3` vira `GPUS=0,1`. O llamaMan não define `API_KEY`, o que
   casa com como ele roda o llama-server (sem chave); seu próprio proxy e auth ficam na frente.
3. **Reusar GGUFs no disco.** O `setup.py` tem `--gguf-dir` (`setup.py:2954`), mas o entrypoint nunca o encaminha.
   O setup, porém, aceita shards inteiros que já estão em `/data/models/<fam tag><SIZE>/<original name>` (p. ex. `IQ3_S`, `coder-IQ1_M`; sensível a caixa): ele confere cada
   um contra seu próprio diretório de tensores e o marca como feito (`setup.py:3389-3405`, "#173"). O llamaMan portanto bind-monta
   sua cópia lá (leitura-escrita, para as marcas `.done`), e só depois que seu próprio download desses shards concluiu.
   Os shards são buscados das revisões do Hugging Face que o Strata fixa (`setup.py:65-70`, espelhadas em
   `core/engines/strata.py`). A camada MTP (~5 GB) e o pack ainda são preparados dentro do container.
4. **Limite de memória / memlock.** O setup do 0.2.x usa o menor entre `/proc/meminfo` e o limite cgroup do container
   (`setup.py` `ram_gb`). Imagens mais antigas leem só `/proc/meminfo`, que é o total do host, então nelas um container com teto
   precisa pedir `LOW_RAM=on` (comentário do Dockerfile em `:31`, `docs/INSTALL.md:116-118`). Sem ele, o setup escolhe o
   modo in-RAM e o container provavelmente será morto por OOM. O llamaMan força `LOW_RAM=on` sempre que um limite de memória é
   definido, e a UI avisa abaixo de 64 GB. O `memlock=-1` importa porque o motor trava em memória parte de sua arena para DMA de GPU,
   e experts que ele não consegue fixar passam por cópias de host mais lentas (`src/prefill/prefill.cpp:110`, `:207-214`). Pelo
   código-fonte, um limite de memlock ausente parece uma lentidão em vez de uma falha, mas **não consegui verificar isso sem uma
   GPU**. O llamaMan sempre o define.

Também do código-fonte: no caminho Flash-Next, o Strata serve uma requisição por vez (`server.py:1323`). O Dockerfile define `STRATA_EXECV=1`,
então o servidor é o PID 1 e o `docker stop` o alcança. Um container parado no meio do download retoma de seus arquivos `.part`
na inicialização seguinte.

<a id="design-decisions"></a>
## Decisões de design

- **A concorrência é forçada a 1** (a `strata_parallel` em uma família com caminho próprio) no lançamento, na mesclagem de preset, nas edições ao vivo de preset e nos presets
  salvos. O gate força o proxy sidecar, então o enfileiramento acontece no llamaMan (`RequestGate`), não dentro do Strata.
- **`REINSTALL` por fingerprint.** Context, vision, KV, Low-RAM e GPU pinning são registrados na config por modelo do
  Strata no volume. `DATA_DIR/strata_setups.json` lembra as configurações com que cada modelo ficou healthy por última
  vez, indexado por volume de dados e setup tag, e `REINSTALL=1` é enviado só quando diferem. Um fingerprint desconhecido (primeiro
  lançamento via llamaMan, ou um volume montado à mão) também reinstala. Isso custa uma passada de setup que reutiliza os arquivos.
  O fingerprint de uma família com caminho próprio também guarda o caminho, o tamanho e a data de modificação do arquivo de origem, e
  seu setup reconstrói o tokenizer, para que um fine-tune diferente do mesmo tamanho não seja servido com o do anterior.
- **O Inkling-2-Mini também guarda `strata_parallel` no fingerprint**, porque seu setup posiciona os experts com espaço para cada slot.
- **Uma instância ativa por modelo Strata por node.** Duas instâncias de um modelo rodariam setup sobre os mesmos arquivos.
- **Um lançamento é recusado enquanto o llamaMan ainda está baixando aquele modelo**, para que o container não o baixe uma
  segunda vez no seu volume.
- **Shards pré-baixados pulam a procedência de checagem de atualização.** Um arquivo fixado não deve ser "atualizado" ao `main` do repo.
- **Os modelos virtuais são listados só onde podem rodar** (**Strata engine**, Settings → Node & limits mais uma GPU NVIDIA ou ROCm): em `/api/models`,
  `/api/tags`, `/v1/models` e na resolução de nomes. As varreduras de atualização e o snapshot de modelos do cluster
  continuam baseados apenas em arquivos. Os peers aprendem a disponibilidade de motores de `snapshot.system.engines` (aninhado sob `system`,
  então peers mais antigos o ignoram).
- **O estágio de carregamento** sai dos últimos 64 KB do log do container: os cabeçalhos `=== Step N ===` do setup, a
  linha de progresso `\r` do download, e o "loading the model" do servidor. É best-effort: se falhar, simplesmente não há linha de estágio.
- **vLLM (#53)** seria outro `Engine`: sua própria imagem, comando, porta (`internal_port`), semântica de saúde e campos
  de lançamento. Os lugares que assumem que ambos os motores usam a porta 8080 (os chamadores de `resolve_llama_endpoint`)
  são os que precisariam ser parametrizados nesse caso.

<a id="not-verified-without-a-gpu"></a>
## Não verificado sem GPU

- Um lançamento Strata real, download da primeira inicialização, construção do pack, carregamento e chat. Tudo acima foi
  conferido contra o código-fonte de upstream e com testes unitários que mockeiam o Docker; nenhum container Strata rodou.
- O formato exato do log numa primeira inicialização real. O parser de estágios segue a saída `step()` / `download()` do
  `setup.py` e os prints de inicialização do servidor.
- O comportamento sem `memlock=-1`, e a RAM realmente usada com `LOW_RAM=on` com um limite de container.
- O bind mount aninhado (`/data/models/<tag>` sobre um volume nomeado em `/data`) nas versões de Docker em uso. O Docker
  suporta montagens aninhadas, mas isto não foi executado aqui.

<a id="known-limitations"></a>
## Limitações conhecidas

- AMD: a imagem é escolhida à mão (ainda sem detecção da arquitetura gfx), nada verifica antes do setup se ela corresponde à placa, e uma run config criada por uma imagem de outra variante num volume de dados compartilhado não é detectada.
- O codificador de visão (mmproj) é sempre baixado pelo próprio Strata, para o volume.
- A própria UI web do Strata (`/`, `/settings`, `/load`, `/unload`) é alcançável pela porta da instância, mas o llamaMan
  não a usa nem a gerencia. Sua função de idle-unload fica sem uso; o sono do llamaMan para o container.
- Mudar uma configuração que está registrada no setup re-executa a passada de setup do Strata na inicialização seguinte (os arquivos são reutilizados).
- Uma primeira inicialização pode demorar mais que o timeout próprio de um cliente HTTP (Open WebUI e outros). O llamaMan segue
  esperando até **Strata load timeout** (Settings → Node & limits), mas o cliente pode desistir antes. Pré-baixe, ou lance uma vez pela UI antes de colocá-lo em uso.
- O catálogo (famílias, tamanhos, revisões fixadas, nomes de arquivo) é um espelho do `setup.py` do Strata. Uma nova
  família ou tamanho do upstream precisa de uma edição correspondente em `core/engines/strata.py`.

<a id="manual-verification-checklist-nvidia-host"></a>
## Checklist de verificação manual (host NVIDIA)

Pré-requisitos: um driver NVIDIA 580+, um `docker run --gpus all` funcionando, 64 GB de RAM recomendados, e uns 150 GB
de disco livre.

1. **Build:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Opcionalmente
   acrescente `--build-arg CUDA_ARCHITECTURES=<your arch>`. Ou, depois do passo 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** Ele constrói só para as gerações de GPU deste node.
2. **Ativar:** ligue **Strata engine** em **Settings → Node & limits** (sem reiniciar).
   - `GET /api/engines` mostra strata `available: true`, com seus modelos (12 na lista embutida).
   - Settings → Docker Images → *Manage Strata images* mostra `strata:latest` como **local**.
3. **Gating:** num node sem GPU NVIDIA nem ROCm (ou com **GPU type** `intel` / `vulkan` (Settings → Node & limits)), os modelos Strata não são
   listados, e `POST /api/instances` para `/strata/qwen-IQ2_XS` retorna 400 com o motivo.
4. **Lance pela UI:** selecione `strata/qwen-IQ2_XS`.
   - Os campos exclusivos de llama.cpp ficam escondidos, a seção Strata é mostrada, e Max Concurrent fica travado em 1.
   - Defina um limite de memória de 32g e confira que o aviso abaixo de 64 GB aparece; limpe-o de novo.
   - Lance.
5. **Primeira execução (download pelo container):**
   - O card da instância mostra *setting up → downloading NN% → preparing pack → loading*.
   - O botão Logs transmite a saída do setup do Strata.
   - O card fica **healthy**, e o `docker inspect` mostra `Ulimits: memlock -1`, as variáveis de ambiente e o volume `/data`.
6. **Chat:**
   - Pelo proxy Ollama: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Pelo `/v1/chat/completions` em `:42069`, e diretamente na porta da instância.
   - Teste também `model: "qwen3.8-flash-next-iq2_xs"`.
   - Envie duas requisições de uma vez: a segunda enfileira (o card mostra 1/1 active · 1 queued).
7. **Sono e despertar por idle:**
   - Defina Idle Timeout para 1 min (o aviso de cold-start aparece). Depois de um minuto a instância está **sleeping** e seu
     container sumiu.
   - A próxima requisição o acorda (minutos) e é respondida.
   - Nenhuma passada de setup no log (sem linhas `=== Step`; `REINSTALL` ausente do `docker inspect`).
8. **Mudança de configuração:**
   - Mude o contexto para 65536 e reinicie.
   - O `docker inspect` mostra `REINSTALL=1`, e o log mostra uma passada de setup sem download.
   - No restart seguinte, `REINSTALL` está ausente de novo.
9. **Caminho de pré-download:**
   - Escolha outro modelo (p. ex. `strata/qwen-Q2_0`) e clique *Pre-download with llamaMan*.
   - A aba Downloads mostra o download da revisão fixada.
   - Lançar durante o download é recusado.
   - Depois que conclui, lance: o `docker inspect` mostra `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`, e o
     log não mostra nenhum download de shard (só a camada MTP e o pack).
10. **Parar / remover:** pare a instância. O container é removido, e Remove limpa o card.
11. **Reinicie o llamaMan com uma instância Strata rodando:**
    - Ela é reanexada (state restore), ou adotada se o estado foi perdido: delete-a de `state.json` e reinicie.
    - O card mostra o badge Strata e `strata/qwen-IQ2_XS`.
    - As requisições ainda funcionam.
12. **Modo bare-metal:**
    - Rode o llamaMan com `python app.py` (`LLAMAMAN_IN_DOCKER=false`) e repita 4-6.
    - O llamaMan alcança a porta publicada em `LLAMA_HOST_ADDR`.
13. **Cluster:**
    - Adicione um peer que não roda Strata (sem GPU NVIDIA nem ROCm). Os modelos Strata aparecem para o node capaz só
      quando ele é o Target node.
    - Lançar no peer capaz a partir da UI do outro node funciona.
14. **llama.cpp inalterado:** lance um modelo GGUF como antes.
    - A linha de comando (Args do `docker inspect`) casa com uma de antes da atualização.
    - Presets salvos antes da atualização carregam e lançam inalterados.
