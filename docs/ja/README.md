<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">すべてのローカルモデルを、ひとつのエンドポイントで。</h3>

<p align="center">
  <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>、<a href="STRATA.md">Strata</a>、<a href="WHISPER.md">whisper.cpp</a> のコンテナを、1 台のマシンでもクラスター全体でも起動・スリープ・ウェイク・退避し、<br>Ollama / OpenAI / Anthropic 互換の単一 API の背後にまとめ、ブラウザ UI から操作します。
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-クイックスタート"><b>クイックスタート</b></a> ·
  <a href="#-ドキュメント"><b>ドキュメント</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>リリース</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <b>日本語</b> · <a href="../de/README.md">Deutsch</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt-BR/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **注:** これは翻訳であり、[英語版](../../README.md)より内容が古い場合があります。英語版が正式な内容です。

## 🦙 概要

llamaMan はローカル推論サーバーのためのオーケストレーションエンジンです。1 台または複数台のマシン上で [llama.cpp](https://github.com/ggml-org/llama.cpp)、[Strata](STRATA.md)、[whisper.cpp](WHISPER.md) のコンテナを起動・スリープ・ウェイク・エビクションし、それらすべてを Ollama および OpenAI 互換の単一エンドポイントの背後にまとめます。操作はブラウザ UI と REST API から行います。ビルド済みの Docker イメージが Docker Hub で公開されています：**[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**。

llamaMan 自体には推論コードも GPU への依存関係もありません。エンジンは Docker ソケット経由で兄弟コンテナとして実行されるため、llama.cpp のアップグレードはより新しい `server` イメージを pull するだけです。実行されていないモデルへのリクエストは、そのモデルをオンデマンドで起動またはウェイクします。同時にロードできるモデル数の上限に達すると、最も長くアイドル状態のモデルがエビクションされて空きが作られます。クラスタリングを有効にすると、ノードは共通データベースとハートビートを通じて状態を共有し、キューグループへのリクエストはいずれかのノード上で最も負荷の低い起動中のメンバーに送られます。そのローカルキューが詰まった場合は、空き容量のあるピアへ移されます。

> llama-server フラグのセマンティクスは llama.cpp 側が一次情報源です: **[server CLI reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**

## ✨ 機能

<table>
<tr>
<td width="50%" valign="top">

**🎛️ ユニバーサル GPU イメージ**<br>
NVIDIA、AMD (ROCm)、Intel Arc、CPU を単一のフローでサポート。ハードウェアベンダーを自動検出（**GPU type** `vulkan`, Settings → Node & limits によるオプトインで Vulkan も利用可能）

</td>
<td width="50%" valign="top">

**🔌 `:42069` での Ollama・OpenAI + Anthropic プロキシ**<br>
Open WebUI にそのまま組み込み可能。モデルをオンデマンドで自動起動し、**Max models loaded at once** (Settings → Node & limits) 到達後は LRU でエビクション

</td>
</tr>
<tr>
<td valign="top">

**📚 モデルライブラリ + ダウンローダー**<br>
速度制限、レジューム（中断再開）、自動リトライ、アトミックな再プルを伴う再公開検出に対応して Hugging Face からプル

</td>
<td valign="top">

**🚀 ワンクリック起動 + プリセット**<br>
llama.cpp のすべての調整パラメータ（投機的デコード、MoE オフロード、KV キャッシュ量子化、mmproj、PDF 入力…）を第一級の UI フィールドとして用意。再起動が不要なフィールドはプリセットのリアルタイム更新に対応

</td>
</tr>
<tr>
<td valign="top">

**📈 インスタンス監視**<br>
GPU ごとの VRAM、コンテナの CPU/RAM、インスタンスごとの TTFT / スループット / レイテンシ

</td>
<td valign="top">

**🖼️ 画像、PDF、音声の入力**<br>
`--mmproj` によるビジョンモデル対応。PDF をページ単位でラスタライズ。whisper.cpp による[音声のテキスト化](WHISPER.md) (GPU または CPU)

</td>
</tr>
<tr>
<td valign="top">

**🌐 マルチノードクラスタリング** <sub>オプトイン</sub><br>
異種ノードを 1 つの論理クラスタとして統合。集約ダッシュボード、共有キューによる負荷分散

</td>
<td valign="top">

**🔐 認証**<br>
ユーザーアカウント、API キー（Bearer トークン）、エンドポイントごとの認証切り替えトグル

</td>
</tr>
<tr>
<td valign="top">

**⚡ Strata エンジン** <sub>オプトイン · NVIDIA または AMD</sub><br>
llama.cpp インスタンスと並んで [Strata](https://github.com/Niko1221/Strata) インスタンスを起動

</td>
<td valign="top">

**🧠 ナレッジベース + MCP サーバー** <sub>オプトイン · MariaDB バックエンド</sub><br>
ドキュメントをトピックとして保存し、独自の埋め込みモデルで意味検索を行い、あらゆる MCP クライアントに機能全体を公開（すべてローカル完結）

</td>
</tr>
</table>

## 📸 スクリーンショット

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: ライブラリ、量子化、機能、ダウンロード</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: モデルを選び、llama.cpp のあらゆるオプションを設定</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: スループット、レイテンシ、トークン、会話</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: ノードごとのハードウェアと上限、クラスター共通のタイムアウト</sub></p></td>
</tr>
</table>

## 📋 要件

- `/var/run/docker.sock` へのアクセス権を持つ Docker
- **次のいずれか:**
  - NVIDIA GPU 用の [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
  - AMD GPU 用の [ROCm 互換セットアップ](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
  - `/dev/dri` へのアクセス権を持つ Intel Arc
  - CPU のみ

## 🚀 クイックスタート

最初に `docker-compose.yml` を編集します:

- `HOST_MODELS_DIR` / `HOST_LOGS_DIR` に、ボリュームマウントの背後にある**実際のホストパス**を設定します（llamaMan は兄弟コンテナを生成する際にこれらを Docker デーモンに渡します）。
- `LLAMAMAN_NODE_NAME`（サンプルの compose では `srv1`。**組み込みのデフォルト値はありません** - これがないとアプリの起動が拒否されます）は**すべてのインストールで必須**です - このデプロイの保存された状態のパーティションキーとなります。一度決めたら保持してください（後で変更すると保存された状態が孤立します）。

起動します:

```bash
docker compose up --build
```

llamaMan は GPU を検出し、対応する llama.cpp イメージ（CUDA、ROCm、SYCL、CPU）を選びます。別のイメージに固定する場合や Vulkan を使う場合は、**Settings → Docker Images** と **Settings → Node & limits** で設定します。compose の変更は不要です。

NVIDIA ネイティブ VRAM 監視を行う場合は、`docker-compose.yml` 内の `deploy.resources.reservations` のコメントアウトも解除してください。

- **管理 UI**: <http://localhost:5000>（`/setup` で管理者を作成）
- **Ollama 互換 API**: <http://localhost:42069>
- **llama-server インスタンスポート**: 8000-8020（サンプルの compose では、llamaMan のプロキシ配下のインスタンスにはホストポート 18000-18020 で接続します）

> **セキュリティに関する注意:** マウントされた `/var/run/docker.sock` は、コンテナにホスト上の Docker に対する完全な制御権を与えます。Docker ソケットへのアクセスに関する標準的な安全上の影響が適用されます。

ベアメタル（開発環境、WSL）で実行しますか？[ベアメタル実行](CONFIGURATION.md#running-bare-metal) を参照してください。

## 🧩 最小 compose 構成

必須の変数は 3 つです。それ以外は既定値があるか、アプリ内で設定します:

| 変数 | 説明 |
|---|---|
| `LLAMAMAN_NODE_NAME` | このデプロイの一意で不変の名前。一度決めたら変えないでください |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | モデルとログのボリュームの実際のホストパス（Docker デーモンが llama-server コンテナにマウントします） |

任意: `DATABASE_URL`（JSON ファイルの代わりに MariaDB）、`SECRET_KEY`、クラスタ用の `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL`。Docker ネットワークとアーカイブボリュームはコンテナから検出されます。

モデル上限、各種タイムアウト、GPU の種類とデバイス、既定のイメージ、Strata のオプションは **Settings → Node & limits** と **Settings → Docker Images** に移りました。旧環境変数は Settings で値を保存するまで有効ですが、非推奨です。まだ使われているものは UI と起動ログに表示されます。完全なリファレンス:[環境変数](CONFIGURATION.md#environment-variables)。

## 🏁 初めてのモデル起動

1. **モデルの取得:** models ディレクトリに `.gguf` ファイルを配置するか、UI を開き、**Models → Download** で Hugging Face リポジトリを選択して llamaMan にプルさせます。
2. **モデルの起動:** ダッシュボードで **Launch** をクリックし、ライブラリからモデルを選んで起動します。llamaMan は llama-server コンテナを生成し、インスタンスがステータスバッジとともに表示されます。デフォルト設定（4096 ctx、自動 GPU レイヤー）はほとんどのモデルで機能します。**Save Preset** で設定が記憶されます。すべての起動フィールドは [起動設定](LAUNCH-SETTINGS.md) に記載されています。
3. **API キーの作成:** **API Keys** でキーを作成します（`llm-xxxxxxxxxx`）。モデルエンドポイントはデフォルトで Bearer トークンを要求します。
4. **クライアントの設定:** 任意の OpenAI、Ollama、Anthropic クライアントが `:42069` に対して動作します（Anthropic の SDK は `/v1/messages` に送信します）。Open WebUI の場合:

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI は `/api/tags` 経由でモデルを一覧表示します（**Display Name** を設定していない限り GGUF ファイル名語幹で表示）。モデルを選択すると自動的に起動し、正常（healthy）になるまで待機してからプロキシ転送します。生の量子化ファイル名の代わりにわかりやすい名前を表示するには、モデルごとに **Display Name** を設定してください。

> **上限に関する注意点:** モデル上限の既定値は 1 です（**Settings → Node & limits**）。上限が設定されている場合、満杯になると Ollama 接続は LRU モデルをエビクションしますが、OpenAI 接続（`OPENAI_API_BASE_URLS`）は Anthropic クライアントと同じく、デフォルトで **503** を返します - どちらかのパスを選択するか、上限を引き上げてください。ルール: [モデルのエビクション](MODELS.md#model-eviction)

問題が発生した場合は、後述の [トラブルシューティング](#-トラブルシューティング) で初回のよくある失敗事例をカバーしています。

## 🔐 認証

2 種類の認証情報:

- UI 用の **セッション cookie**（初回起動時に `/setup` 経由で作成）
- 外部クライアント用の **API キー**（`Authorization: Bearer llm-xxxxxxxxxx`）、UI の **API Keys** で管理

**"Require authentication for all endpoints"** トグル（デフォルトで有効）は、モデル配信エンドポイントで Bearer トークンを要求するかどうかを制御します。詳細: [認証](CONFIGURATION.md#authentication-detail)

## 🏗️ アーキテクチャ

llamaMan は llama.cpp のコードに直接触れることのない軽量な Python アプリです。Docker ソケット経由で各 `llama-server` を兄弟コンテナとして起動し、フリートを監視して、OpenAI/Ollama の統合エントランスを提供します。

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

単一ノードの構成（デフォルト）は上半分のみです - 1 つの llamaman コンテナ、ローカル Docker デーモン上の N 個の `llama-server` 兄弟コンテナ、クラスタピアなし、共有 DB の代わりに JSON ファイル。クラスタリングはオプトインかつ追加機能です。

リクエストフロー、キュー対応ディスパッチ、障害時の動作、設計上のトレードオフなど、詳細な動作原理: [アーキテクチャ](ARCHITECTURE.md)

## 📖 ドキュメント

| ガイド | 内容 |
|---|---|
| [起動設定](LAUNCH-SETTINGS.md) | 起動フォームのすべてのフィールドと対応する llama-server フラグ: ctx、KV キャッシュ、GPU レイヤー、MoE オフロード、投機的デコード、サンプリングの上書き、同時実行とキューイング、プリセットのライブ更新、[画像および PDF 入力](LAUNCH-SETTINGS.md#image--pdf-input)、[Anti-Loop](LAUNCH-SETTINGS.md#anti-loop)、インスタンス別プロキシ、アイドルタイムアウト |
| [モデル](MODELS.md) | 表示名、モデルの更新、[意思決定モデル](MODELS.md#decision-models) (`/v1/systemone`)、[モデルのエビクション](MODELS.md#model-eviction)、ダウンロード設定、Docker イメージ管理、モデルアーカイブ、バックアップと復元、クリーンアップ |
| [設定とストレージ](CONFIGURATION.md) | ベアメタルインストール、認証の詳細、GPU 統計情報、リクエストの記録、JSON と MariaDB バックエンド、[データベース障害の克服](CONFIGURATION.md#surviving-a-database-outage-local-mirror)、および完全な [環境変数](CONFIGURATION.md#environment-variables) リファレンス |
| [クラスタリング](CLUSTERING.md) | マルチノードセットアップ: 共有 DB、ハートビート、共有キューによる負荷分散、負荷時のウェイク、ルーティングエラー |
| [ナレッジベース & MCP](KNOWLEDGE-BASE.md) | トピック、埋め込み、MCP エンドポイント、アクセスモード |
| [Strata](STRATA.md) | 第 2 の推論エンジン: セットアップ、カタログ、制限事項、設計ノート |
| [音声のテキスト化](WHISPER.md) | whisper.cpp: モデル、起動設定、イメージ、`/v1/audio/transcriptions` と `/v1/audio/translations`、リクエストログ |
| [REST API](API.md) | コアエンドポイント: インスタンス、ダウンロード、プリセット、設定、リクエストログ、起動リクエスト本文の特殊動作 |
| [トラブルシューティング](TROUBLESHOOTING.md) | 完全な「症状 → 解決策」対応表 |

## 🩺 トラブルシューティング

| 症状 | 解決策 |
|---|---|
| インスタンスが **starting** のまま停止する | Logs ボタンからログを確認してください。よくある原因: OOM、モデルパスの誤字、壊れた GGUF、イメージ未プル |
| _"Docker image not found"_ | 対応するイメージをプルしてください: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda`（または `server-rocm` / `server-sycl` / `server`） |
| 起動時に _"Docker API error"_ | `/var/run/docker.sock` がマウントされていることを確認してください（`docker-compose.yml` のデフォルト） |
| GPU が認識されない / CUDA エラー | NVIDIA Container Toolkit がインストールされており、ホスト上で `docker run --gpus all` が機能することを確認してください |
| GPU 統計情報が利用できない | NVIDIA: `deploy.resources.reservations` ブロックのコメントアウトを解除。AMD/Intel: `/sys/class/drm:ro` がマウントされていることを確認。Intel Arc の VRAM が n/a: `/dev/dri` もデバイスとして llamaMan コンテナに渡す（ボリュームではなく `devices:`）。A シリーズまたはカーネル 6.18 より前では `PERFMON` ケーパビリティも追加 |
| OpenWebUI にモデルが表示されない | `OLLAMA_BASE_URL=http://llamaman:42069` を確認。`/api/tags` がモデルを返すか確認 |
| OpenWebUI で 401 が発生する | `require_auth` が有効（デフォルト）。API キーを作成し、OpenWebUI で `OPENAI_API_KEYS` を設定 |
| モデル満杯時に OpenAI または Anthropic クライアントで 503 が発生する | **Max models loaded at once** (Settings → Node & limits) の上限に達しており、OpenAI API と Anthropic API はデフォルトでエビクションを実行できません。上限を引き上げるか、エビクショントグルを有効にしてください: [モデルのエビクション](MODELS.md#model-eviction) |
| ポートの競合 | フォームが未使用のポートを自動提案します。必要に応じて調整してください |

完全な対応表: [トラブルシューティング](TROUBLESHOOTING.md)

## 🙏 クレジット

この成果は [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)、[ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp)、[Strata](https://github.com/Niko1221/Strata) なしには実現できませんでした。

## 📄 ライセンス

llamaMan は [Elastic License 2.0](../../LICENSE) の下でライセンスされています。以下の条件に従って、ソフトウェアを使用、複製、頒布、改変することができます:

- 本ソフトウェアの機能または実質的な機能セットへのアクセスをユーザーに提供するホスティングサービス / マネージドサービスとして、本ソフトウェアを第三者に提供しないこと。
- ライセンサーのライセンス表示、著作権表示、その他の通知を削除または不鮮明にしないこと。

### サードパーティライセンス

- Fonticons, Inc. による **[Font Awesome Free 7.1.0](https://fontawesome.com/)** - アイコン (CC BY 4.0)、フォント (SIL OFL 1.1)、コード (MIT)。完全なライセンス本文は [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt) に同梱されています。
