# トラブルシューティング

> **注:** これは翻訳であり、[英語版](../en/TROUBLESHOOTING.md)より内容が古い場合があります。英語版が正式な内容です。

完全な「症状 → 解決策」の一覧表。[README](../../README.md#troubleshooting) には初回実行時によくある9つの代表的な問題が記載されています。その他の問題はすべてここに記載されています。

| 症状 | 解決策 |
|---|---|
| インスタンスが **starting** のまま停止する | Logs ボタンからログを確認してください。よくある原因: OOM（メモリ不足）、モデルパスの誤字、破損した GGUF、イメージがプルされていない |
| 起動直後に **starting** のままログが空 | モデルの Docker イメージをまだダウンロード中です。コンテナが起動するとログが出力されます。**Stop** で起動を取り消せます |
| embeddings や rerank のリクエストが 429 または 504 になる | インスタンスの **Max Concurrent** がチャットと同様にこれらも制限します。値か **Max Queue Depth** を増やすか、`0` にしてください |
| _"Docker image not found"_ | 対応するイメージをプルしてください: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda`（または `server-rocm` / `server-sycl` / `server`） |
| 起動時に _"Docker API error"_ が発生する | `/var/run/docker.sock` がマウントされていることを確認してください（`docker-compose.yml` ではデフォルト） |
| GPU が認識されない / CUDA エラー | NVIDIA Container Toolkit がインストールされており、ホスト上で `docker run --gpus all` が機能することを確認してください |
| GPU が認識されない / ROCm エラー | `/dev/kfd` と `/dev/dri` が存在し、ユーザーが `video`/`render` グループに所属していることを確認してください |
| GPU が認識されない / Intel Arc エラー | `/dev/dri` にアクセス可能であり、ユーザーが `video`/`render` グループに所属していることを確認してください |
| Vulkan イメージが _"Unable to find group render"_ で失敗する | **GPU type** `vulkan` (Settings → Node & limits) を設定し、llamaMan がホストの render/video GID を数値でアタッチするようにしてください（/etc/group に `render` エントリが含まれていないイメージでは名前ベースの group_add が失敗するため） |
| GPU 統計情報が利用できない | NVIDIA: `deploy.resources.reservations` ブロックのコメントアウトを解除してください。AMD/Intel: `/sys/class/drm:ro` がマウントされていることを確認してください。Intel Arc の VRAM が n/a と表示される場合: `/dev/dri` もデバイスとして llamaMan コンテナに渡し（ボリュームではなく `devices:` で）、A シリーズのカードまたはカーネル 6.18 より前では `PERFMON` ケーパビリティも追加してください |
| 誤った GPU ベンダーが検出される | **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) を設定して上書きしてください |
| ベアメタル実行時にインスタンスが **starting** のまま停止する | コンテナ自体は正常ですが、llamaman が接続できません。ランタイム環境に対する自動検出が誤っている場合は、明示的に `LLAMAMAN_IN_DOCKER=false`/`true` を設定してください |
| whisper.cpp のインスタンスが起動直後に終了する (終了コード 127) | GPU イメージが GPU を見つけられませんでした (GPU がないと `libcuda.so.1` がありません)。起動フォームで **CPU only** をオンにするか、GPU の設定を直してください。[音声のテキスト化](WHISPER.md#images) を参照 |
| `/v1/audio/transcriptions` から `413` | ファイルが **Largest audio upload** (**Settings → Node & limits**、既定 25 MB) より大きいです。上限を上げるか、短いファイルを送ってください |
| _"the file is not audio the model can read"_ (`400`) | whisper.cpp イメージ内の ffmpeg がアップロードを読めません。音声を送ってください: mp3、wav、m4a、ogg、flac、webm |
| _"... is a speech-to-text model; send audio to /v1/audio/transcriptions"_ (`422`) | whisper.cpp のモデルがチャットなどのテキストのルートに送られました。音声モデルは音声だけを受け付けます |
| Ollama クライアントの一覧に whisper.cpp のモデルがない | Ollama の API (`/api/tags`) は音声モデルを表示しません。`/v1/models` には表示されます。[音声のテキスト化](WHISPER.md#api) を参照 |
| Strata: _"Docker image 'strata:latest' not found"_ | Settings → Docker Images で Strata イメージをプルまたはビルドしてください（または Strata リポジトリのクローン内で `docker build -t strata .` を実行）。[Strata](STRATA.md) を参照 |
| Strata モデルが表示されない | **Strata engine** (Settings → Node & limits) を設定してください。ノードは NVIDIA、または ROCm モードの AMD である必要があります（検出に失敗する場合は **GPU type** `cuda` / **GPU type** `rocm`。**GPU type** `vulkan` は拒否されます）。`GET /api/engines` で理由を確認できます |
| **Strata** エンジンの選択肢がグレーアウトしている | Strata が実行できないモデルがライブラリで選択されています。Strata が実行するのは、自身のモデルファイル（Inkling-2-Mini の `.strata` および GGUF ファイルを含む）、その名前を変えたコピー、Qwen3.6-35B-A3B のファインチューンのみです（[Strata](STRATA.md#qwen36-35b-a3b-とファインチューン) を参照）。選択中のモデルをもう一度クリックして選択を解除し、Strata を選んでその **Models** リストを開き、モデルをダウンロードしてください |
| Strata インスタンスが **starting** のまま停止する | 初回起動時は数分かかるのが正常です（ダウンロード + パック準備）。カードに進捗ステージが表示され、ログに Strata のセットアップが出力されます。「setup failed」はセットアップが停止したことを意味します — ログの `[X]` 行を確認してください |
| Strata カードに _"this Strata image can't run ... yet: update it"_ と表示される | イメージのエンジンがそのモデルファミリーに対応していません。Settings → Docker Images で新しい Strata イメージをプルまたはビルドしてください |
| Coder モデルで Strata のログに _"... is not the published file (SHA-256 ..."_ と表示される | Strata 0.2.17 で Coder の IQ1_M シャード 1 が再ピン留めされました。古いファイルは動作しますが、古い重みが使われます。新しいビルドにするには `MODELS_DIR/strata/` 配下のモデルのフォルダーを削除し、llamaMan で再ダウンロードして再起動してください |
| 統計モーダルが空である | **Settings → App Settings → Request recording** を有効にしてください（[Request Recording & Stats](CONFIGURATION.md#request-recording--stats) を参照） |
| GPU パススルーのないホストで起動が GPU/CDI エラーで失敗する | GPU デバイスをアタッチせず CPU のみを使用する場合は **GPU Layers** を `0` に設定するか、GPU ランタイムを修復してください |
| ポートの競合 | フォームは未使用のポートを自動提案します。必要に応じて調整してください |
| モデルが OpenWebUI に表示されない | `OLLAMA_BASE_URL=http://llamaman:42069` が設定されていることを確認してください。`/api/tags` がモデルを返すか確認してください |
| OpenWebUI で 401 エラーが発生する | `require_auth` がオンになっています（デフォルト）。API キーを作成し、OpenWebUI で `OPENAI_API_KEYS` を設定してください |
| モデルが満杯のときに OpenAI または Anthropic クライアントが 503 を受け取る | **Max models loaded at once** (Settings → Node & limits) の上限に達しており、OpenAI API と Anthropic API はデフォルトでエビクションを行いません。上限を引き上げるか、エビクショントグルを有効にしてください: [Model Eviction](MODELS.md#model-eviction) |
| 停止後にコンテナがクリーンアップされない | llamaMan は停止時にコンテナを削除します。クラッシュ後に孤立したコンテナがある場合: `docker ps --filter name=llamaman-` を実行するか、llamaMan を再起動してください（起動時に孤立コンテナの引き取り処理が実行されます） |
| クライアント（Hermes / OpenWebUI など）がプリセットの上限ではなく学習時のコンテキストウィンドウを報告する | 1.1.2+ にアップグレードしてください。`/api/ps` にインスタンス起動時のランタイム ctx を反映した `context_length` が含まれるようになり、`/api/show` の `model_info["<arch>.context_length"]` も有効な上限値で上書きされます |
| キューグループ名を問い合わせたクライアントが実際のデプロイの ctx ではなく独自のデフォルト ctx（例: 128k）を取得する | `/api/show` および `/v1/models` は、共有状態から得られるピアのランタイム ctx を使用して、クラスタ化された任意のノード（ローカルメンバーを持たないノードを含む）上でキューグループに応答するようになりました。複数メンバーのグループは、通知値がどのディスパッチ先でも安全になるよう、アクティブメンバー全体の最小値を報告します。[Clustering](CLUSTERING.md) を参照 |
| キューグループへのリクエストが `group_full` または `group_unavailable` を返す | どのノードも受け付けられず、メッセージに各ノードとその理由が示されています。`group_full` は再試行で成功する可能性があります。それ以外は示されたノードを確認してください: [グループを処理できない場合](CLUSTERING.md#when-a-group-cant-be-served) |
| キューグループ名が `/api/tags` と `/v1/models` にない | 停止したメンバー、およびオフラインまたは表示専用のノード上のメンバーは掲載されません。メンバーが実行中であることと、そのノードの `CLUSTER_ADVERTISE_URL` を確認してください: [キューグループ](CLUSTERING.md#queue-groups) |
| キューグループのスリープ中のメンバーがリクエストなしで起動する | グループが飽和し続けている場合の想定どおりの動作です: [負荷時のウェイク](CLUSTERING.md#waking-under-load)。無効にするには、そのノードで `eager_wake_enabled` を `false` に設定してください |
| 起動、ウェイク、再起動で _"unknown engine 'X' (this node's version is too old)"_ | モデルの設定が、このノードの llamaMan にないエンジンを指定しています (新しいバージョンのノードで保存された設定)。このノードを更新するか、そのエンジンがあるノードでモデルを実行してください |
