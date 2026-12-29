# 音声のテキスト化 (whisper.cpp)

> **注:** これは翻訳であり、[英語版](../en/WHISPER.md)より内容が古い場合があります。英語版が正式な内容です。

*(すべてのノード、GPU または CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) は音声をテキストに変換します。llamaMan はその `whisper-server` を兄弟コンテナとして、llama.cpp と同じくインスタンスごとに 1 モデルで実行し、モデル API 上で OpenAI の文字起こし・翻訳エンドポイントとして提供します。有効にする設定はありません: すべてのノードにこのエンジンがあります。

<a id="contents"></a>
## 目次

- [はじめに](#getting-started) · [イメージ](#images) · [API](#api) · [リクエストログ](#request-log) · [制限と動作](#limits-and-behaviour)

<a id="getting-started"></a>
## はじめに

**1. モデルを入手する。** ランチャーでモデルを選んでいない状態で、**Inference Engine** で **whisper.cpp** を選び、**Models** をクリックします。一覧には `ggerganov/whisper.cpp` にある whisper.cpp 自身の多言語モデルが、フルサイズと量子化版の両方で並びます:

| モデル | フル | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** は通常のダウンロードを開始して **Models** ページを開き、ダウンロードは **Downloads** に表示されます。完了すると一覧に **downloaded** と表示されます。ほかの whisper.cpp モデルファイル (`ggml-*.bin`) も使えます: モデルディレクトリに置くか、**Models → Download** でダウンロードします。llamaMan はヘッダーで whisper モデルをほかの `.bin` ファイルと見分けます。ライブラリにはエンジン **whisper.cpp**、**Speech to text** として表示されます。

**2. 起動する。** ライブラリでモデルを選びます。エンジンはすでに whisper.cpp で、フォームには whisper-server が使う項目だけが表示されます:

| 設定 | 既定値 | フラグ | 備考 |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | 話されている言語。whisper.cpp が知っている言語から選びます。リクエストごとに `language` を送ることもできます |
| **Threads** | ノードのコア数の半分 | `-t` | 整数。空欄または `0` で、llamaMan が使えるコアの半分を使います |
| **CPU only** | オフ | `--no-gpu` | GPU を接続せずに CPU イメージを実行します。GPU のないノードは常に CPU で動きます |
| **Max Concurrent** | `1` (固定) | | whisper-server は一度に 1 リクエストを処理します。ほかのリクエストは llamaMan で **Max Queue Depth** まで待機します |

フォームには Docker イメージ、GPU Devices、メモリ上限、idle timeout、キュー共有、自動再起動、**Exclude from Max Models** も残ります。llama.cpp の項目 (Context Size、GPU レイヤー、サンプリング、Thinking、トークン上限、Anti-Loop、画像と PDF の入力、Extra Args) は隠され、API は whisper.cpp モデルに対する llama.cpp 専用フィールドを拒否します。

**3. 音声を送る。** モデルには `/v1/models` に表示される名前を使います: `.bin` を除いたファイル名 (例: `ggml-base`)、またはその **Display Name** です。最初のリクエストで、チャットモデルと同じようにモデルが起動します。

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

OpenAI のクライアントはそのまま使えます:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

インスタンスカードのリンクを開くと、whisper-server 自身のアップロードページが表示されます。

<a id="images"></a>
## イメージ

| ノード | イメージ |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD、または GPU タイプ Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (ROCm イメージは公開されていません) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| GPU なし、または **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

イメージはノードの GPU タイプで決まります (**Settings → Node & limits**)。**Settings → Docker Images** には whisper.cpp のカードがあり、ノードの 2 つのイメージ (その GPU 用と CPU 用) を pull 済みかどうかにかかわらず表示し、whisper.cpp 用に pull したほかのイメージも表示します。pull、更新、削除はそこで行います。自動更新はされません。起動時に足りないイメージは自動で pull され、pull が終わるまでインスタンスは空のログのまま **starting** と表示されます。

CUDA イメージは GPU がないと起動しないため、**CPU only** では常に CPU イメージを実行します。スイッチを変えた後にインスタンスが再起動した場合も同じです。起動フォームのイメージ一覧もスイッチに合わせて変わります。フォームでほかのイメージ (自分でビルドしたものなど) を選んだ場合は、その選択が保たれます。

AMD と Intel のハードウェアではまだ検証していません。動いたものを報告してください。

<a id="api"></a>
## API

どちらのルートも、チャットのルートと同じくモデル API (`:42069`) にあります:

| メソッド | エンドポイント | 応答 |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | 音声を、話された言語のテキストにします |
| `POST` | `/v1/audio/translations` | 音声を英語のテキストにします |

ボディは OpenAI の API と同じ `multipart/form-data` です: `file` (音声。ffmpeg が読める形式なら何でもよく、mp3、wav、m4a、ogg、flac、webm など) と `model`。任意の `language`、`prompt`、`temperature`、`response_format` は、送られたまま whisper-server に渡されます。

`response_format` は `json` (既定、`{"text": "..."}`)、`verbose_json` (セグメントと時刻付き)、`text`、`srt`、`vtt` のいずれかです。応答はその形式の content type で返ります。

エラーは OpenAI の形式です ([推論ルートでのモデルエラー](API.md#model-errors-on-inference-routes)):

| ステータス | 条件 |
|---|---|
| `400` | `file` がない、不明な `response_format`、または whisper.cpp が読める音声ではないファイル |
| `413` | アップロードが **Largest audio upload** より大きい。`Content-Length` なしで送られた場合も含みます |
| `422` | `model` がテキストモデル。または音声モデルがテキストのルート (chat、completions、embeddings、rerank、`/v1/messages`、Ollama の `/api/chat` と `/api/generate`) に送られた |

**Largest audio upload** は **Settings → Node & limits** にあり、全ノード共通です (既定 25 MB)。Settings でのみ設定でき、環境変数はありません。

`/v1/models` は音声モデルもほかのモデルと一緒に表示します。Ollama の API (`/api/tags`、`/api/ps`、`/api/show`) には表示されません。Ollama クライアントはチャットしかしないためです。クラスターでは、別のノードにあるモデルへのリクエストは、アップロードを送られたままの形でそのノードに転送します。

<a id="request-log"></a>
## リクエストログ

リクエストの記録をオンにすると、文字起こしはチャットの 1 ターンと同じように記録されます: フォームの各フィールド、音声のファイル名、サイズ、`sha256`、そして応答としての文字起こし結果です。音声そのものは保存されません。ディスクに書き込まれることもありません: llamaMan はアップロードをメモリ上で読み込み、whisper.cpp はインスタンスの `/tmp` で変換します。`/tmp` はメモリ上のフォルダー (`tmpfs`) で、インスタンスが停止すると消えます。録音ごとに 1 つの会話になり、ファイル名がタイトルになります。同じファイルを再び送ると、その会話に加わります。

インスタンスカードは文字起こしをリクエストとして数えます。whisper.cpp はトークンを報告しないため、毎秒トークン数と最初のトークンまでの時間は空欄のままです。

<a id="limits-and-behaviour"></a>
## 制限と動作

- インスタンスごとに **一度に 1 リクエスト** です。同時に多く処理するには、1 つのキューグループで複数のノードにモデルを置きます ([キューグループ](CLUSTERING.md#queue-groups))。
- **ストリーミングはありません。** ファイル全体の処理が終わってから応答が返ります。
- Whisper 自体と同じく、**翻訳は英語へのみ** です。
- モデル上限は whisper.cpp のインスタンスもほかと同じように数えます。小さなものは **Exclude from Max Models** で上限から外せます。
- **インスタンス自身のポートではなく、モデル API を使ってください。** そのポートは whisper-server そのもので、到達できる人は誰でもその `/load` を呼べます。`/load` は読み込まれたモデルを置き換えたり壊したりします。llamaMan が呼ぶことはありません。
