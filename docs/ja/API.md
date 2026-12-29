# REST API

> **注:** これは翻訳であり、[英語版](../en/API.md)より内容が古い場合があります。英語版が正式な内容です。

すべてのエンドポイントは JSON を返却 / 受信します。管理エンドポイントにはセッション Cookie（ブラウザログイン）または `Authorization: Bearer <key>` が必要です。`require_auth` がオン（デフォルト）の場合、モデル配信エンドポイントにも API キーが必要です: `Authorization: Bearer <key>`、または Anthropic クライアントが送る形の `x-api-key: <key>`。認証の詳細: [Authentication](CONFIGURATION.md#authentication-detail)。

## 目次

- [認証とキー](#認証とキー) · [インスタンス](#インスタンス) · [ダウンロード、モデル、プリセット](#ダウンロードモデルプリセット) · [推論ルートのモデルエラー](#model-errors-on-inference-routes) · [設定、システム、リクエストログ](#設定システムリクエストログ) · [Ollama・OpenAI・Anthropic の互換性](#ollama--openai-compat)

## 認証とキー

| メソッド | エンドポイント | 説明 |
|---|---|---|
| `GET` / `POST` | `/login` | ログインページ / 認証 |
| `GET` / `POST` | `/setup` | 初回セットアップ |
| `GET` | `/logout` | セッション終了 |
| `GET` / `POST` | `/api/api-keys` | API キーの一覧表示 / 作成 |
| `DELETE` | `/api/api-keys/<id>` | 失効 |

**キー一覧** (`GET /api/api-keys`): 各キーの `id`、`name`、`prefix`、`created_at`、`last_used_on` を返します。`last_used_on` はキーがどこかで最後に受け付けられた UTC の日付 (`YYYY-MM-DD`) で (モデル API、インスタンスのポート、管理 API、ナレッジベースの MCP エンドポイント)、一度も使われていなければ `null` です。保存はキーごとに 1 日 1 回までなので、時刻ではなく日付です。キー本体とそのハッシュは返されません。

## インスタンス

| メソッド | エンドポイント | 説明 |
|---|---|---|
| `GET` / `POST` | `/api/instances` | 一覧表示 / 起動 |
| `GET` / `DELETE` | `/api/instances/<id>` | 取得 / 停止および削除 |
| `POST` | `/api/instances/<id>/restart` | 停止中/スリープ中のインスタンスを再起動 |
| `DELETE` | `/api/instances/<id>/remove` | 停止済みインスタンスのレコードを削除 |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | ログの末尾表示 / SSE ストリーム |
| `GET` | `/api/next-port` | プールから次の利用可能なポートを取得 |
| `POST` | `/api/preview-command` | 起動ボディと同等の `llama-server ...` コマンドをレンダリング（UI の「Copy llama.cpp command」ツールで使用。起動は行わない） |

**起動ボディ** (`POST /api/instances`): JSON としてシリアライズされた起動フォームのフィールド。[Launch settings reference](LAUNCH-SETTINGS.md#launch-settings-reference) で各フィールドとそのデフォルト値を確認してください。列挙値フィールド（`flash_attn`、`reasoning_format`、`split_mode`、`cache_type_k/v`、`spec_type`）はそこにリストされている値のみを受け入れ、リファレンスのデフォルト値が初期値となります。`null` のままか省略された数値フィールドはリファレンスのデフォルト値が使用され、不明なフィールドは無視されます。ノードの現在の状態（ポート使用中、モデル数の上限、モデルごとに 1 インスタンス、起動処理中）で拒否された起動・再起動は `409` を返します。

注意すべき境界の挙動:

- `n_gpu_layers`: `-1` = **auto**（llama.cpp が VRAM を推定）、`-2` = **all**（全レイヤーを強制）、`0` = CPU のみ（コンテナに GPU がアタッチされない）、正の整数 N = 正確に N レイヤー。
- `n_cpu_moe_layers`: `0`（デフォルト）は両方の MoE フラグを省略。`-1` は `--cpu-moe` を出力（すべてのルーティングされたエキスパートを CPU に配置）。正の整数 N は `--n-cpu-moe N` を出力（最初の N レイヤーのエキスパートを CPU に配置）。dense モデルでは無効。
- `threads`: 設定時、llama-server に `--threads N` を適用**し**、コンテナの CPU クォータを N コアに設定。
- `threads_batch`: null / 省略 → フラグは出力されず、llama-server は `--threads` にフォールバック。
- `flash_attn`: 3値（tri-state）化前の設定からのレガシーな `true` / `false` 値は読み取り時に畳み込まれるため（`true` → `"on"`、`false` → `"off"`）、ストレージのマイグレーションは不要。
- `cache_type_v` の量子化値には `flash_attn: "on"` が必要です — `"auto"` では保証されず、それ以外の場合 llama-server は起動を拒否します。
- `spec_draft_model` は、`spec_enabled: true` かつ `spec_type` が `"draft-mtp"` 以外の場合に必須です — これがないリクエストは 400 で拒否されます。
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / 省略時はフラグを省略します。`0` は null とは異なる有効な値であり、そのまま渡されます。

## ダウンロード、モデル、プリセット

| メソッド | エンドポイント | 説明 |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | 一覧表示 / 開始 |
| `GET` / `DELETE` | `/api/downloads/<id>` | 取得 / キャンセル |
| `DELETE` | `/api/downloads/<id>/remove` | 完了/失敗したエントリを削除 |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | ログの末尾表示 / SSE ストリーム |
| `GET` | `/api/models` | 検出されたモデル（判明している場合は `repo_id` を含む。アーカイブされたモデルは `archived` フラグと `restore_path` を保持） |
| `POST` | `/api/models/delete` | ディスクから削除（`{"path": "/models/..."}`） |
| `GET` | `/api/model-layers?path=<path>` | GGUF メタデータからレイヤー数を読み取り |
| `GET` | `/api/disk-space` | モデルボリュームの空き/使用済み容量 |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | プリセットの取得 / 保存 / 削除（`GET /api/presets` で一覧表示） |
| `GET` | `/api/engines` | このノードの推論エンジン: 利用可能性（理由付き）、機能、起動フィールド、Strata のモデルカタログ、whisper.cpp の推奨モデル (それぞれこのノードでのダウンロード状態付き) と対応言語 |
| `GET` | `/api/archive` | アーカイブ状態（`enabled`、`available`、`reason`、`free_bytes`）と移動ジョブ |
| `POST` | `/api/archive` | モデルのアーカイブ: `{"path": "/models/..."}`（フォルダ全体を移動）。使用中は 409 |
| `POST` | `/api/archive/restore` | アーカイブされたモデルの復元: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | キュー中/実行中の移動をキャンセル（ソースは保持）、または完了したジョブを削除 |
| `POST` | `/api/engines/strata/download` | Strata モデルのシャードを事前ダウンロード（`{"model": "strata/qwen-IQ2_XS"}`、オプションで `hf_token_id` / `speed_limit_mbps`） |
| `POST` | `/api/engines/whisper/download` | whisper.cpp の推奨モデルを 1 つダウンロード (`{"model": "ggml-base.bin"}`、任意で `hf_token_id` / `speed_limit_mbps`)。ダウンロード済み、または未完了のダウンロードがある場合は 409 |

ダウンロードボディ: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`。`filename` を空にするとリポジトリ全体をプルします。

インスタンスとプリセットは、オプションの `engine`（デフォルトは `llamacpp`、または `strata`。`/strata/...` モデルパスから推測）、および Strata の場合は `strata_vision`（`no`/`yes`/`cpu`）、`strata_kv`（`""`/`int8`/`q4_0`/`k8v4`）、`strata_low_ram`（`auto`/`on`/`off`）、`strata_layer_split`（空 = auto、または 2 枚目以降の各 GPU が開始するレイヤー。例: `18` や `16,32`）、`strata_watchdog_s` / `strata_watchdog_io_s`（整数の秒数。空 = Strata のデフォルト、`0` = オフ）、`strata_conv_cache_mib`（MB。空 = Strata の選択、`0` = オフ）、`strata_conv_cache_slots`（`1`-`64`。空 = Strata のデフォルト、4）、`strata_route_tail_skip`（`0` = オフ（デフォルト）、または `1`〜`9`。Qwen3.6-35B-A3B では不可）を受け入れます。Qwen3.6-35B-A3B はさらに `strata_parallel`（`1` 〜 `8`、デフォルト `1`）も受け入れ、Inkling-2-Mini は `1` 〜 `64` を受け入れます。他の Strata ファミリーは `1` を超える値を拒否します。Inkling-2-Mini の `.strata` ファイルからの起動はデフォルトで `strata` になり、`llamacpp` は拒否されます。Qwen4-35B-A3B は `strata_kv`（`int8`/`q4_0`/`k8v4`、デフォルト `int8`）、`strata_mtp`（`auto`/`on`/`off`、デフォルト `auto`）、`strata_loop`（`off`/`on`、デフォルト `off`）を受け付けます。その `thinking_override` は `off`/`low`/`high`/`xhigh` を受け付け、以前の `strata_effort` はこれとして読み込まれます。Ling-3.2-Air は `strata_thinking`（`off`/`on`、既定 `off`）、`strata_mtp`（`auto`/`on`/`off`、既定 `auto`）、`strata_tier`（`auto`/`A`/`B`/`C`、既定 `auto`）を受け付けます。どれも `""`（デフォルト）を受け付け、フラグを渡さずイメージの setup に任せます（記載の既定値はイメージのものです）。その `.strata` ファイルからの起動もデフォルトで `strata` になります。Strata のモデルパスは仮想パスです: `/strata/<family>-<SIZE>`（例: `PUT /api/presets/strata/qwen-IQ2_XS`）。[Strata](STRATA.md) を参照してください。

エンジン `whisper` (whisper.cpp) は `whisper_cpu_only` (`true`/`false`)、`whisper_threads` (整数。既定の `0` はノードのコア数の半分)、`whisper_language` (既定の `auto`、または whisper.cpp が知っている言語コード、例: `en`) を受け付けます。`ctx_size` は不要で、`max_concurrent` は常に `1` です。whisper.cpp のモデルファイル (`ggml-*.bin`) の既定は `whisper` で、ほかのエンジンはそれを拒否します。[音声のテキスト化](WHISPER.md) を参照してください。

<a id="model-errors-on-inference-routes"></a>
## 推論ルートのモデルエラー

モデルを提供できない場合、Ollama ルートは `{"error": "<message>"}` を、OpenAI ルートは `{"error": {"message": "<message>", "code": "<code>"}}` を返します。Anthropic ルートは `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}` を返し、type はステータスに従います: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503)、`timeout_error` (504)。

| ステータス | コード | 意味 |
|---|---|---|
| `429` | `group_full` | 他のノードがグループをホストしており、少なくとも1つのピアのキューが満杯です。再試行すれば成功する可能性があります。 |
| `503` | `group_unavailable` | 他のノードがグループをホストしていますが、どのノードもリクエストを受け付けられません。メッセージに各ノードとその理由が示されます。 |
| `503` | `group_stopped` | このノード上のグループのメンバーがすべて停止しています |
| `503` | `model_stopping` | メンバーがシャットダウン中です |
| `503` | `wake_failed` | モデルのウェイクに失敗しました |
| `503` | `wake_timeout` | モデルが時間内に正常な状態になりませんでした |
| `503` | `model_limit` | **Max models loaded at once** (Settings → Node & limits) に達しており、エビクションできるものがありません |

単に不明なモデルは `model '<name>' not found` を返します（Ollama ルートでは `500`、OpenAI ルートでは `503`、Anthropic ルートでは `404`（`not_found_error`）、コードなし）。転送されたリクエストがピアでタイムアウトした場合は `504` を返します。起動された、またはすでにロード中のモデルが準備完了にならない場合は、コードなしの `500` を返し、そのリクエストは他のメンバーを試しません。モデル自体がリクエストを拒否した場合（たとえばプロンプトがコンテキストより長い場合）、どのルートもモデルのステータスとメッセージをそのまま返します。

## 設定、システム、リクエストログ

| メソッド | エンドポイント | 説明 |
|---|---|---|
| `GET` / `POST` | `/api/settings` | グローバル設定の取得 / 保存。ノード単位のキーには `eager_wake_enabled` と `eager_wake_polls` があります。[負荷時のウェイク](CLUSTERING.md#waking-under-load) を参照 |
| `GET` | `/api/system-info` | CPU 使用率、コア数、RAM 使用量 |
| `GET` | `/api/gpu-info` | GPU ごとの VRAM と使用率（ネイティブ取得。コンテナ内 exec にフォールバック）。**GPUs instances may use** から外した GPU には `excluded: true` が付きます |
| `GET` | `/health` | `{"status": "ok"}` - 常に公開、認証不要 |
| `GET` | `/api/request-log/conversations` | 集約されたメタデータを含む最近の会話（`limit` クエリ、デフォルト 100、最大 500） |
| `GET` | `/api/request-log/conversations/<id>` | 1つの会話のすべての記録されたターン（古い順） |
| `GET` | `/api/request-log/stats` | 集約メトリクス（トークン数、平均/ピークのトークン/秒、TTFT、レイテンシ、エラー、ストリーム回数）。オプションで `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Ollama・OpenAI・Anthropic の互換性

Ollama: `/api/tags`、`/api/version`、`/api/show`、`/api/ps`、`/api/chat`、`/api/generate`（chat/generate は自動起動）。
OpenAI: `/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`（chat は自動起動）。クラスタでは、`/v1/embeddings` も他の推論ルートと同様にノード間でルーティングされます。
Anthropic: `/v1/messages`（自動起動）と `/v1/messages/count_tokens`。OpenAI ルートと同様に `model` でルーティングされ、クラスタでも同じです。キーは `x-api-key` でも送れます。サンプリングのオーバーライドが設定するのは `temperature`、`top_p`、`top_k` のみです。Thinking とトークン上限はインスタンスのポートと同様に適用されます。Anthropic クライアントは OpenAI API のエビクショントグルに従います。
`/v1/models` は OpenAI のフィールドと Anthropic のフィールド (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`) の両方を持つため、どちらの SDK も同じ一覧を読めます。`/v1/models/<id>` はモデルを 1 つ返します。
Rerank: `/v1/rerank`（`/rerank`、`/v1/reranking` も可）は `/v1/embeddings` と同様に `model` でルーティングされ、自動起動します。インスタンスは `--reranking` 付きで llama-server を実行している必要があります（例: Extra Args に `--reranking`）。そうでない場合は llama-server 自身の 501 エラーが返されます。
意思決定モデル: `/v1/systemone`（自動起動）- [Decision Models](MODELS.md#decision-models) を参照。
音声のテキスト化: `/v1/audio/transcriptions` と `/v1/audio/translations` (`multipart/form-data`、自動起動)。ほかのルートと同じく `model` でルーティングされ、クラスターでも同様です。`/v1/models` は音声モデルを表示し、Ollama の API には表示されません。ルートに合わない種類のモデルは `422`、上限を超えるアップロードは `413` を返します。[音声のテキスト化](WHISPER.md#api) を参照してください。
ナレッジベース: `/api/kb/*`（管理者専用）および MCP エンドポイント `/mcp/knowledge` - [Knowledge Base & MCP](KNOWLEDGE-BASE.md) を参照。クラスタのノード間エンドポイントは `X-Cluster-Secret` を使用 - [Clustering](CLUSTERING.md) を参照。
