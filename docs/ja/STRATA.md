# Strata エンジン

> **注:** これは翻訳であり、[英語版](../en/STRATA.md)より内容が古い場合があります。英語版が正式な内容です。

*(オプトイン、NVIDIA または AMD)* [Strata](https://github.com/Niko1221/Strata) は、Qwen3.8-Flash-Next の Mixture-of-Experts ファミリー（およびその Coder、Swift 1.5、Unsloth バリアント）、Qwen3.6-35B-A3B、Inkling-2-Mini をコンシューマー向け NVIDIA または AMD (ROCm) GPU とシステム RAM 上で実行します。llamaMan は、llama.cpp インスタンスの隣で Strata インスタンスの起動、監視、プロキシ、スリープ/復帰、停止を行うことができます。llama.cpp の動作は変わりません: エンジン層（`core/engines/`）により、llama.cpp の起動はバイト単位で同一に保たれます（スナップショットテスト済み）。

## 目次

- [クイックスタート](#クイックスタート) · [Qwen3.6-35B-A3B とファインチューン](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash と Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [制限と動作](#制限と動作) · [設計上の留意点と検証](#設計上の留意点と検証)

## クイックスタート

**1. イメージの取得。** AMD の場合は下記の [AMD (ROCm)](#amd-rocm) を参照してください。NVIDIA の場合（ホストには NVIDIA ドライバ **580+**（つまり CUDA 13）および NVIDIA Container Toolkit が必要です）。Strata を有効にした後（ステップ2）、**Settings → Docker Images** で名前を指定して信頼できるイメージをプルするか（プル行でエンジン *Strata* を選択）、**Pull repo & build latest** を使用してリポジトリを `STRATA_SRC_DIR` にダウンロードし、Docker socket 経由でノードの GPU 世代向けに **Built image name** をビルドします（ドライバから読み取り、失敗した場合はサポートされているすべての世代を対象とします）。または手動でビルドします:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

上流は GPU ファミリーごとに 1 つの ROCm イメージを公開しています。お使いのカード用のイメージを **Settings → Docker Images**（エンジン *Strata*）でプルするか、**Default Strata image** に設定してください:

| カード | イメージ |
|---|---|
| RX 9000 シリーズ、Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| RX 7000 シリーズ (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- ノードは ROCm モードで動作している必要があります（AMD カードから検出、または **GPU type** `rocm` (Settings → Node & limits)）。**GPU type** `vulkan` では Vulkan モードが `/dev/kfd` を渡さないため、Strata は拒否されます。AMD カードの横に Intel iGPU がある場合も **GPU type** `rocm` を設定してください。
- AMD ノードでは *Pull repo & build latest* は非表示です。リポジトリの Dockerfile は CUDA エンジンのみをビルドします。
- 1 つのイメージには 1 つの GPU ファミリーしか含まれないため、2 つのファミリーのカードを持つノード（例: RX 7900 XTX + RX 9070）では **GPU Devices** を 1 つのファミリーに固定する必要があります。
- RX 6000 (RDNA 2) と 780M には公開イメージがなく、サポートされていません。
- AMD ハードウェアでの検証はまだです。動作した内容をぜひ報告してください。

**2. 有効化**（llamaMan ノード上で）: **Settings → Node & limits** で **Strata engine** をオンにします。すると Settings → Docker Images に Strata のカードが表示されます: pull した Strata イメージ、ビルドしたイメージ（ダウンロード済み・ビルド済みのコミット、ビルドボタン）とその自動更新です。いずれかがノード上にあれば、起動フォームで Strata を選べます。

**3. 起動。** モデルライブラリには、ファミリー × サイズごとに1つの仮想エントリが追加されます: `strata/qwen-Q2_0`、`strata/qwen-IQ2_XS`、`strata/qwen-IQ3_XXS`、`strata/qwen-IQ3_S`、`strata/swift-IQ2_XS`、`strata/swift-IQ3_XXS`、`strata/coder-IQ1_M`、`strata/unsloth-UD-Q4_K_XL` *(実験的)*、`strata/unsloth-UD-IQ4_XS`、`strata/qwen36-UD-Q4_K_XL`、`strata/qwen36-UD-Q6_K_XL`、`strata/qwen36-Q8_0`。それぞれが独自のインスタンスおよびコンテナであるため、モデルの切り替えは llama.cpp と同様に機能します: 通常の[エビクション](MODELS.md#model-eviction)ルール（Strata インスタンスは1つのチャットモデル）に従って、別のインスタンスを起動または復帰させます。エントリは `/api/tags` および `/v1/models` にも表示され、リクエストには ID（`strata/qwen-IQ2_XS`、大文字小文字不問、`:tag` は無視）または Strata 自身の提供名（`qwen3.8-flash-next-iq2_xs`）を使用できます。

起動フォームでは、llama.cpp 専用フィールド（GPU レイヤー、MoE、スレッド、パラレル、KV タイプ、Flash Attention、投機的デコーディング、mmproj、DRY、追加引数）が非表示になり、**Image Input**（no / GPU / CPU）、**KV Cache**（Strata デフォルト int8、`int8`、`q4_0`、`k8v4`）、**Low-RAM Mode**（auto / on / off）が表示されます。API は Strata モデルに対して設定された llama.cpp 専用フィールドを拒否します。

**Inference Engine** ドロップダウンは、Strata が実行できるファイル（Strata 自身のモデルファイルまたは Qwen3.6-35B-A3B のファインチューンで、ライブラリで *Strata* バッジが付いたもの）について、Strata を実行でき、そのイメージを持つノード上でのみ Strata を提示します。モデルが未選択の場合は自由に選択でき、その横の **Models** ボタンでカタログが開き、すぐにダウンロードできます。Strata が実行できないモデルが選択されている間は Strata がグレーアウトします。そのモデルをもう一度クリックして選択を解除すると（起動フォームはモデル未選択の状態に戻ります）、選択できるようになります。Inkling-2-Mini の `.strata` ファイルもライブラリに表示され、実行できるエンジンは Strata だけです。選択すると Strata が選ばれ、llama.cpp はグレーアウトされます。

**初回起動。** Flash-Next ファミリーでは、Strata は約 58〜111 GB をダウンロードし、「パック」を準備して、サーバーがポートを開く前に MTP レイヤーを取得します（[Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) はより小さく、MTP レイヤーを取得しません）。以降の起動は直接ロードに進みます（1〜3分）。インスタンスカードには、コンテナログから解析された *setting up → downloading (with %) → preparing pack → loading* が表示され、Logs ボタンでログをストリーミングできます。ダウンロードには2つの方法があります:

- **Strata にダウンロードさせる** `/data` ボリュームに直接ダウンロードします（デフォルト）。
- **llamaMan で事前ダウンロード**（Strata セクションのボタン、または `POST /api/engines/strata/download`）: Downloads タブの通常のエントリ（進捗、一時停止/再開、再試行、HF トークン、速度制限）として、Strata が固定している Hugging Face リビジョンからシャードを `MODELS_DIR/strata/<tag>/` に取得します。完了するとコンテナにバインドマウントされ、Strata のセットアップはダウンロードの代わりにこれらを使用します。そのダウンロードの実行中は起動が拒否されます。MTP レイヤー（約 5 GB）とパックは、初回起動時に引き続き Strata によって準備されます。

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B とファインチューン

Qwen3.6-35B-A3B は Strata 内に独自のエンジンパスを持つ単一の GGUF ファイルで、パックや個別の MTP レイヤーはありません。

| サイズ | ダウンロード | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**ファインチューンも動作します。** モデルライブラリ内の単一の GGUF は、名前がこれらのサイズのいずれかで終わり、かつ名前に `35B-A3B` を含むかファイルのアーキテクチャが `qwen35moe` であれば、Strata で実行できます。llamaMan はそれを公開名でマウントし、Strata は異なるビルドについて警告しますが、拒否はしません。クライアントはファインチューン自身の名前ではなく、`strata/qwen36-<size>`、`qwen3.6-35b-a3b-<size>`、またはキューグループ名で指定します。

- **同時リクエスト数。** 起動フォームの **Requests at Once** フィールド（`strata_parallel`、1 〜 8、デフォルト 1）で同時に処理するリクエスト数を設定し、Max Concurrent もこれに従います。追加スロットごとに、32K コンテキストで約 1.5 GB の VRAM がエキスパートから奪われ、ハイブリッドモードの 12 GB または 16 GB カードではスロットを増やすとすべてのリクエストが遅くなります。変更に新たなセットアップは不要です。
- **コンテキスト** は、モデルの学習長である 262144 トークンに制限されます。
- **画像は当面オフです。** 画像エンコーダーはまだダウンロードもマウントもされません。
- **GPU は1基。** このパスでは Strata は最初の GPU のみを使用します。KV Cache、Low-RAM Mode、Layer Split は適用されず、非表示になります。
- **ファイルを切り替えるとセットアップをやり直します。** 同じサイズの2つのファイルは、ボリューム上で1つのモデル ID、1つの実行設定、1つのトークナイザーを共有します。別のファイルを起動するとセットアップが実行されてトークナイザーが再構築され、1つのノード上で同時に実行することはできません。
- **古いイメージ。** イメージのエンジンがこのファミリーに対応していない場合、セットアップが停止し、インスタンスカードにイメージの更新を促すメッセージが表示されます。

## Inkling-2-Mini

Strata は Thinking Machines の Inkling-2-Mini（26.4B-A3.4B）を専用エンジン（イメージの `shapes/inkling2` にある `strata-inkling`）で実行します。各サイズは 1 つのファイルで、Qwen3.6-35B-A3B と同様に公開名でマウントされます。llamaMan はイメージの `setup.py` が列挙するサイズ（`INKLING_FAMILIES`）を表示します。

| サイズ | 入手元 | ダウンロード |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Strata 独自の `.strata` ビルド（`strata-engine/Inkling-2-Mini-Strata`）。DSpark ドラフターを内蔵 | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Unsloth の GGUF（`unsloth/Inkling-2-Mini-GGUF`、Strata が固定するコミット） | 7.8-22.9 GB |

**Models** カタログからサイズをダウンロードし、モデルライブラリから起動します。`.strata` ファイルはライブラリに *STRATA* バッジ付きで表示され、Strata でのみ実行できます。クライアントからは `strata/inkling-2-mini-<size>` または `inkling-2-mini-<size>` で指定します。

- **同時リクエスト数:** 1 〜 64。セットアップはそのスロット数の領域を確保してエキスパートを配置するため、変更するとセットアップが再実行されます。
- **コンテキスト:** 最大 1M トークン（セットアップのメニューは 8K〜256K）。
- **画像:** 画像を初めて有効にしたとき、セットアップが 0.64 GB のリーダー `Inkling-2-Mini-Vision.strata` をデータボリュームにダウンロードします。Unsloth の `mmproj` ファイルは llama.cpp のプロジェクターで、Strata のエンジンでは読めません。
- **GGUF サイズではドラフティングはオフです。** llamaMan はモデルファイルのみをダウンロードし、セットアップは DSpark ドラフターのファイルが隣にある場合にのみドラフティングします。`.strata` ビルドはファイル内にドラフターを持っています。
- KV Cache、Low-RAM Mode、Layer Split、Skip Rarely Used Experts は適用されず、非表示になります。

## Qwen4-35B-A3B

Strata は Qwen の Qwen4-35B-A3B を専用エンジン（`strata-q4-lite`、Strata 0.2.26 以降）で実行します。llamaMan はイメージの `setup.py` が挙げるビルド（`QWEN4_FAMILIES`）を表示します。

| ビルド | 対象 | ダウンロード | RAM |
|---|---|---|---|
| `Compact` | 12-16 GB のカード | 23.5 GB | 24 GB |
| `Balanced` | 24 GB のカード | 34.7 GB | 35 GB |
| `Ultra` | 32 GB 以上のカード | 40.1 GB | 40 GB |

各ビルドは 1 つの `.strata` ファイルで、setup はその隣のファイルも読みます: PLE テーブル（`Qwen4-35B-A3B-PLE-Q4.gguf`、11.5 GB）、MTP サイドカー、Loop ファイル、トークナイザーです。**Models** カタログからビルドをダウンロードすると、これらすべてが 1 つのダウンロードとして `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` に取得され（上のサイズはそれらを含みます）、llamaMan はそのフォルダーをマウントします。PLE テーブルはモデルライブラリに表示されません。フォルダーにいずれかが欠けているビルドファイルは起動時に拒否されます。クライアントは `strata/qwen4-35b-a3b-<build>` または `qwen4-35b-a3b-<build>` で指定します。

- **KV Cache**（`strata_kv`）: int8（デフォルト）、k8v4（約 23% 小さい）、q4_0（約 45% 小さい）。小さい形式では Conversation Cache 内の各会話も小さくなりますが、回答の正確さがわずかに下がります。
- **Drafting**（`strata_mtp`）: auto（エンジンがカードに応じて判断）、on、off。
- **Loop**（`strata_loop`）: デフォルトはオフ。モデルが各単語を 2 回処理します。遅くなりますが、思考をずっと減らしてより良い回答になります。Loop がオンの間は MTP がオフになります。
- 3 つのいずれかを変更すると setup が再実行されます。どれにもフォームの既定である **Image default** があり、llamaMan はフラグを渡さず、イメージの setup が選びます（ここに書いた既定値）。
- **Thinking**（`thinking_override`、全モデル共通の llamaMan の設定）では、このモデルのレベル（off / low / high / x-high）を選べます。変更は setup なしで次のリクエストから適用されます。以前のバージョンで保存した Thinking Effort（`strata_effort`）は Thinking のレベルとして引き継がれます。
- **一度に1リクエストのみ。** **コンテキスト:** 最大 512K トークン。
- **画像はオフです。** エンジンは `.strata` ビルドではまだ画像を読めません。
- **Unsloth の GGUF ビルド**（`UD-Q4_K_XL` 36.2 GB、`UD-IQ4_XS` 32.0 GB、`UD-IQ3_XXS` 28.7 GB、いずれも 2 シャード）は、カタログからダウンロードするか、ライブラリーから起動できます。初回起動時に setup がエンジン用に準備し、約 20-27 GB（trunk ビュー、pack、Qwen のリポジトリーから取得する MTP ドラフター）を `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` に書き込むので、以降の起動ではそれを再利用します。自分のファイルは検査されるだけで、変更されません。コンテキストは最大 1M トークン。Loop はありません（そのファイルが Unsloth のリポジトリーにないため）。
- **他のリポジトリーのビルド**（23 個、23.1〜60.0 GB）: ISTA-DASLab の GSQ-RCO ファイル（`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`）、`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` と `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF` の abliterated 版、ukisai の Swift 版（`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`）、AtomicChat の Uncensored 版（`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`）。ダウンロードでは、ビルドの最初のファイルをそのリポジトリーから Strata が固定するコミットで取得し、単語テーブルを Unsloth のリポジトリーから取得します。テーブルは最初のファイルの横に `<file>-00002-of-00002.gguf` として保存されるので、ライブラリーには 1 つのモデルとして表示されます。llamaMan は setup のためにテーブル本来の名前でマウントします。テーブル（11.5〜21.8 GB）はビルドごとに 1 部ずつ持ちます。setup は Unsloth のビルドと同じように準備します。
- **まだ表示されないもの:** Q8_0 の PLE テーブル。イメージに含まれていて llamaMan が対応していないファミリーは llamaMan のログに表示されます。
- Low-RAM Mode、Layer Split、Skip Rarely Used Experts は適用されず、非表示になります。

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash と Ling-3.2-Air

Strata は Tencent の Hy4.1-Flash と inclusionAI の Ling-3.2-Air（104B-A7.4B）を専用エンジンで動かします。llamaMan はイメージの `setup.py` が挙げるビルド（`HY4_FAMILIES`、`LING32_FAMILIES`）を表示します:

| モデル | ビルド | ダウンロード |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172.8〜197.1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127.8〜170.0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93.6〜124.3 GB |
| Ling-3.2-Air | `SQ-96` | 88.7 GB |

各ファミリーはビルドを 1 つのフォルダー（`MODELS_DIR/strata/hy4-flash/` または `MODELS_DIR/strata/ling-3.2-air/`）に置き、llamaMan はそのフォルダーをマウントします。クライアントは `strata/hy4-flash-<build>`、`strata/ling-3.2-air-SQ-96` で指定します。

- **Hy4.1-Flash**（Strata 0.2.44 以降）: ビルドごとに 1 回のダウンロードで、各ファイルをそれぞれのリポジトリから取得します。モデルファイル（AngelSlim と Xylolabs のビルドは 2 分割）は `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`、`AngelSlim/Hy4.1-flash-GGUF`、`Xylolabs/Hy4.1-flash-GGUF` から、DFly2.1 ドラフターは `strata-engine/Hy4.1-Flash-Strata` から（GSQ-RCO ビルドのものは ISTA-DASLab のリポジトリから）、画像リーダーは ISTA-DASLab のリポジトリから取得します。GSQ-RCO ビルドは応答中に 126.7 GB の Engram ファイル（`Hy4.1-flash-Engram-BF16.gguf`）も SSD から読みます。GSQ-RCO ビルドはこれを共有するので、後のビルドはそれを使い続けます。AngelSlim のビルドは同じ 2 つ目のパート（63.4 GB）を持ち、Xylolabs のビルドも同様です（35.6 GB）が、各ビルドは自分用のコピーをダウンロードします。setup はフォルダーからそのビルド自身のファイルしか読まないためです。コンテキストは最大 1M トークン。画像も使えます（`strata_vision`）。**Drafting**（`strata_mtp`）: auto または off。
- **Hy4.0 のビルド**（`SQ-64`、`SQ-96`、`SQ-128`、`.strata` ファイル）は、テーブルの `legacy_models` になりました。setup は引き続きこれらを実行できるので、すでに持っているノードでは Engram ファイル（`Hy4-Flash-Engram-Q8.strata`）とともに一覧に残ります。ダウンロードはもう提供されません。コンテキストは最大 128K トークン。画像はオフです。
- **Ling-3.2-Air** のモデルファイルは Hugging Face 上で 2 つに分割されています。ダウンロードは 1 つずつ取得してファイルに追記し、削除するので、ディスクはピーク時に約 130 GB 必要です。MTP サイドカーと Vision ファイルも一緒に取得します。コンテキストは最大 256K トークン。画像は使えます（`strata_vision`）。
  - **Thinking**（`strata_thinking`）: 既定はオフ。リクエストで逆を指定することもできます。
  - **Drafting**（`strata_mtp`）: auto（エンジンが判断）、on、off。
  - **Memory Tier**（`strata_tier`）: auto、A（すべてビデオメモリー、約 88 GB のカード）、B（よく使うエキスパートをビデオメモリー、残りを RAM）、C（一部を RAM、残りを SSD から読む、低速）。
  - この 3 つのどれを変えても setup がやり直されます。どれにもフォームの既定である **Image default** があり、llamaMan はフラグを渡さず、イメージの setup が選びます（ここに書いた既定値）。
- **一度に 1 リクエスト。** Engram、MTP、Vision ファイルはモデルライブラリーに表示されず、フォルダーにどれかが欠けたビルドは起動時に拒否されます。
- KV Cache、Low-RAM Mode、Layer Split、Skip Rarely Used Experts は対象外で、非表示です。

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata は Meta の Muse-Glimmer 1.5 30B（画像も読める dense モデル）を専用エンジン（`strata-glimmer`、Strata 0.2.44 以降）で実行します。llamaMan はイメージの `setup.py` が挙げるビルド（`GLIMMER_FAMILIES`）を、拡張ビルドも含めてすべて一覧にします。各ビルドは次のいずれかのリポジトリにある GGUF 1 つで、Strata が固定するコミットのものです。

| ビルド | リポジトリ |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | Kujirachan の CHiPS-Abliterated リポジトリ |

- **ビルドごとに 1 回のダウンロード**で、モデルファイル、DFlash-2 ドラフター（約 1.6 GB）、画像リーダー（約 2 GB）を、それぞれのリポジトリから取得します（Unsloth のビルドのドラフターは ISTA-DASLab のリポジトリから来ます）。3 つ合わせて、1 ビルドは約 14〜59 GB です。
- すべてのビルドは `MODELS_DIR/strata/glimmer/` に置かれ、llamaMan はこのフォルダーをマウントします。2 つ目のビルドは、すでにあるドラフターと画像リーダーをそのまま使います。クライアントは `strata/glimmer-<build>` で指定します。
- コンテキストは最大 1M トークン。画像も使えます（`strata_vision`）。
- **Requests at Once**（`strata_parallel`）: 1〜64。setup がその数に合わせてメモリを計画するため、数を変えると setup をやり直します。
- **Drafting**（`strata_mtp`）: auto（エンジンが判断）、on、off。
- **Thinking** には Glimmer のレベル low、medium、high、xhigh（Strata の既定）が並びます。off はなく、Strata は low として扱います。
- KV Cache、Low-RAM Mode、Layer Split、Skip Rarely Used Experts は対象外で、非表示です。

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata は Mistral AI の NemoChonk-Nano-95B-A7B（Mistral 5 Nano、画像も読めるモデル）を専用エンジン（`strata-nemochonk`、Strata 0.2.44 以降）で実行します。llamaMan はイメージの `setup.py` が挙げるビルド（`NEMOCHONK_FAMILIES`）を一覧にします。

| ビルド | リポジトリ | ダウンロード |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31.0〜42.8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53.6 GB、41.0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53.6 GB、41.0 GB |

- **ビルドごとに 1 回のダウンロード**で、モデルファイルをそのリポジトリから、画像リーダー（約 1.7 GB）、DMTP5 ドラフター（約 1.1 GB）、トークナイザーのファイルを `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` から取得します。トークナイザーのファイルはリポジトリと同じく、フォルダー内の `tokenizer/` に置かれます。CHiPS ビルドのリポジトリはそのファイルを公式ビルドの名前で持っていますが、llamaMan は自身の名前で保存するため、公式ビルドを置き換えることはありません。
- すべてのビルドは `MODELS_DIR/strata/nemochonk/` に置かれ、llamaMan はこのフォルダーをマウントします。2 つ目のビルドは、すでにあるファイルをそのまま使います。クライアントは `strata/nemochonk-<build>` で指定します。
- 公式リポジトリは `main` を追い、GSQ-RCO と CHiPS のリポジトリは Strata が固定するコミットのものです。
- コンテキストは最大 1M トークン。画像も使えます（`strata_vision`）。一度に 1 リクエストです。
- **Drafting**（`strata_mtp`）: auto（エンジンが判断）、on、off。
- **Thinking** には low、high、xhigh が並びます。Strata は xhigh を NemoChonk の max として読みます。
- テーブルが併せて挙げるコミュニティの GGUF は提供しません。
- KV Cache、Low-RAM Mode、Layer Split、Skip Rarely Used Experts は対象外で、非表示です。

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata は DeepSeek-V4.1-Flash-1214（画像も読めるモデル）を専用エンジン（`strata-dsv41`、Strata 0.2.44 以降）で実行します。llamaMan はイメージの `setup.py` が挙げるビルド（`DSV41_FAMILIES`）を一覧にします。

| ビルド | リポジトリ | ダウンロード |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | IQ4_NL の Engram で 223.5〜258.4 GB |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | MXFP8 の Engram で 315.9〜350.9 GB |

- **ビルドごとに 1 回のダウンロード**で、5 つの分割ファイル、DSpark-3 ドラフター（約 8.5 GB）、画像リーダーを `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` から取得し、Download ボタンの横で選んだ形式の Engram テーブルも取得します。IQ4_NL（約 111 GB の GGUF 1 つ、既定）か MXFP8（`deepseek-ai/DeepSeek-V4.1-Flash-1214` の最後の 2 つの safetensors、約 203 GB）です。setup はフォルダーにある方を使い、どちらか 1 つあれば起動できます。
- すべてのビルドは `MODELS_DIR/strata/deepseek41/` に置かれ、llamaMan はこのフォルダーをマウントします。2 つ目のビルドは、Engram を含め、すでにあるファイルをそのまま使います。クライアントは `strata/deepseek41-<build>` で指定し、Strata は `deepseek-v4.1-flash-<build>` として提供します。
- 両方のリポジトリとも `main` を追います。
- コンテキストは最大 1M トークン。画像も使えます（`strata_vision`）。同時に最大 8 リクエスト（`strata_parallel`）。setup はその数に合わせてメモリを計画するため、数を変えるとセットアップし直します。
- **Drafting**（`strata_mtp`）: auto（エンジンが判断）または off。
- **Thinking** には low、medium、high、xhigh が並びます。Strata は xhigh を DeepSeek の max として読みます。
- KV Cache、Low-RAM Mode、Layer Split、Skip Rarely Used Experts は対象外で、非表示です。

<a id="limits-and-behaviour"></a>
## 制限と動作

- **一度に1リクエストのみ**（[Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes)、[Inkling-2-Mini](#inkling-2-mini)、[Muse-Glimmer](#muse-glimmer-15-30b) と [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) を除く）。Max Concurrent は強制的に 1 になります。以降のリクエストは llamaMan のゲートでキューイングされます（Max Queue Depth に達すると 429）。
- **RAM。** Strata は 32〜62 GB を RAM にロードします（`--ulimit memlock=-1` は常に設定されます）。**System Memory Limit** を設定すると Low-RAM モードが強制的にオンになります。0.2.x のセットアップはコンテナの制限を認識しますが、それより古いイメージはホストの RAM しか読み取らないためです。UI は約 64 GB 未満で警告を表示します。0.2.17 以降、セットアップは Unsloth UD-Q4_K_XL / UD-IQ4_XS の RAM バジェットで空けておく RAM を 24 GB から 17 GB に減らしました。llamaMan は 0.2.16 でセットアップされたバジェットを、次回起動時に一度だけ新しいルールに移行します。
- **Skip Rarely Used Experts**（`STRATA_ROUTE_TAIL_SKIP`）は Strata 0.2.17 からデフォルトでオフです。ランクを選ぶ（7 が Strata の「On」）とデコードが速くなりますが、回答はフルモデルとわずかに異なります。起動のたびにモデルの run config に書き込まれるため、変更してもセットアップのやり直しは不要です。Qwen3.6-35B-A3B では提供されません。
- **Conversation Cache**（`--conversation-cache-mib`）と **Conversations Kept**（`--conversation-cache-slots`）。会話のターンの合間に別のリクエストが来ると、Strata はその会話を RAM に退避し、次のターンでプロンプト全体を読み直さずに続きから処理できるようにします。この RAM の量は Strata が自分で決め（読み込み後の空き RAM の 40%、最大 8 GB）、収まらない会話は破棄されます。54K トークンの Qwen4-35B-A3B の会話には約 1.1 GB が必要です。空にすると Strata の選択（4 会話）のままになり、Conversation Cache を 0 にするとオフになります。どちらも起動のたびに run config の `user_args` に書き込まれるため、変更にセットアップは不要です。このオプションを持たないエンジンはオプションなしで起動し、起動ログにその旨が出ます。
- **Coder の再ピン留め（0.2.17）。** Strata は Coder モデルの IQ1_M シャード 1 を新しいファイル（旧ファイルと同じサイズ）にピン留めしました。以前 llamaMan でダウンロードした Coder は引き続き動作しますが、セットアップは「not the published file」と報告し、古い重みを使います。新しいビルドに移行するには、`MODELS_DIR/strata/` 配下のモデルのフォルダーを削除し、再ダウンロードして再起動してください。
- **設定は Strata のセットアップに焼き込まれます。** Context / 画像入力 / KV / Low-RAM / GPU ピニングは、データボリューム上のモデルごとに記録されます。llamaMan は各モデルが最後に正常起動したときの設定を記憶し、それらが変更された場合にのみ `REINSTALL=1` を渡します（ファイルは再利用されます）。
- **アイドルタイムアウト** は機能します（スリープによりコンテナが停止し、次のリクエストで復帰します）が、コールドスタートには数分かかり、復帰リクエストはその完了を待ちます（**Strata load timeout**, Settings → Node & limits）。
- **ノードあたり Strata モデルごとに1インスタンス**（同一モデルのインスタンスはボリューム上のセットアップを共有します）。
- **NVIDIA または AMD (ROCm) 専用。** Intel / Vulkan / CPU ノード、および **Strata engine** (Settings → Node & limits) がオフの場合は理由付きで利用不可となります。クラスタでは各ノードが自身のエンジンを通知するため、対応ノードのみが Strata モデルを提供します。
- ベアメタル実行の llamaMan は、llama-server と同様の方法で Strata にアクセスします（`LLAMA_HOST_ADDR` 上の公開ポート）。

---

# 設計上の留意点と検証

このページでは、統合の仕組み、上流への依存関係、制限事項、および実際の NVIDIA ホスト上での検証方法について説明します。

上流のリファレンスは Strata コミット `99f3dbd`（2026-10-03）を指しています。

## 構成の適合方法

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- インスタンスのエンジンは `config["engine"]` です。値がない場合は llama.cpp を意味するため、既存のすべてのインスタンス行、プリセット、コンテナラベルは以前と同じ意味を持ち続けます。llama.cpp の設定にこのキーが付与されることはありません。付与するとコンテナの `llamaman.config` ラベルが変更されてしまうためです。`tests/fixtures/llamacpp_container_spec.json` は、9つの設定 × 5つの GPU ベンダーについてリファクタリング前の `containers.run` kwargs を保持しており、`tests/test_engines.py` がそれらが変更されていないことをアサートします。
- ストレージのマイグレーションは不要です。プリセットとインスタンスは両方のバックエンド（`presets.json` / `state.json`、および MariaDB の `data` TEXT 列）で JSON blob であるため、`engine` と `strata_*` は追加のキーとなります。
- 各 Strata モデルは仮想エントリ `/strata/<family>-<SIZE>`（ID `strata/<family>-<SIZE>`）であり、それぞれ独自のインスタンスおよびコンテナとなります。モデルの切り替え、エビクション、スリープ、復帰は GGUF ファイルと同様に機能します。
- `_run_container` はエンジンの `container_spec()` を受け取り、エンジンが要求する GPU デバイスを追加します。Strata コンテナは以下を取得します:

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images)（それ以外の場合はビルド済み、次いでプルされた Strata イメージ） |
  | command | なし（entrypoint は環境変数のみを読み取ります） |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`?（ハングウォッチドッグ / 低速ストレージ許容時間）, `ROUTE_TAIL_SKIP`（Flash-Next ファミリー。run config の `env` に `STRATA_ROUTE_TAIL_SKIP` として書き込まれます）, `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`?（Conversation Cache / Conversations Kept。`CONV_CACHE_SCRIPT` が run config の `user_args` に書き込みます）, `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`?（独自パスのファミリーのみ。同時リクエスト数。Inkling-2-Mini のセットアップには `--parallel` としても渡されます） |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`、AMD では `/dev/kfd` + `/dev/dri`、ホストの render/video GID、`ROCR_VISIBLE_DEVICES`（`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)） |
  | mounts | データボリューム → `/data`; ログ; llamaMan が完全なシャードを保持している場合、`MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>`（非 qwen の場合は `<family>-<SIZE>`; setup.py の大文字小文字を区別するシャードフォルダ）(rw)。ライブラリから起動した単一ファイルモデルも、名前に関係なく同様です |
  | mem_limit | System Memory Limit から（`LOW_RAM=on` を強制） |
  | network / ports / labels | llama-server と同様（`llamaman-net`、`8080 → host port`、`llamaman.*`） |

## 未解決の疑問への回答

1. **準備完了判定。** API キーゲートの前に、`/health` は `{"status": "ok", ..., "service": "strata"}` を返します（`serve/server.py:2172`）。HTTP ポートはモデルがロードされた後にのみ開きます: `server.py:3008` で `serve()` が実行され、その前に `:2925` でエンジンが起動します。Strata がダウンロード中またはロード中の間は接続が拒否されるため、llamaMan の既存のヘルスチェック（`status == "ok"`）に特別なケースは不要です。lazy モードでモデルがアンロードされている間、`/v1/models` は空のリストを返すため（`server.py:2190`）、準備完了のシグナルとしては適していません。API キーが設定されている場合、`/v1/status` にはそのキーが必要です。
2. **設定。** すべて `docker-entrypoint.sh` によって読み取られる環境変数として渡されます: `HOST`, `PORT`, `API_KEY`, `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION`（`:14-24`）。コマンド引数は無視されます。entrypoint が `$@` を再構築するためです（`:42`, `:65`）。GPU ピニングはコンテナの番号付けを使用します: NVIDIA ランタイム（AMD では `ROCR_VISIBLE_DEVICES`）は llamaMan がアタッチするホスト GPU に番号を振り直すため、ホストの `1,3` は `GPUS=0,1` になります。llamaMan は `API_KEY` を設定しません。これは llama-server の実行方法（キーなし）と一致しており、前面に自身のプロキシと認証が配置されます。
3. **ディスク上の GGUF の再利用。** `setup.py` には `--gguf-dir` がありますが（`setup.py:2954`）、entrypoint はこれを転送しません。ただし、セットアップは `/data/models/<fam tag><SIZE>/<original name>`（例: `IQ3_S`, `coder-IQ1_M`; 大文字小文字を区別）にすでに存在する完全なシャードを受け入れます: 自身のテンソルディレクトリと照合して完了マークを付けます（`setup.py:3389-3405`, "#173"）。したがって、llamaMan は自身のシャードのダウンロードが完了した後にのみ、ローカルコピーをそこにバインドマウントします（`.done` マークのために読み書き可能）。シャードは Strata が固定している Hugging Face リビジョンから取得されます（`setup.py:65-70`、`core/engines/strata.py` にミラーリング）。MTP レイヤー（約 5 GB）とパックは引き続きコンテナ内で準備されます。
4. **メモリ制限 / memlock。** 0.2.x のセットアップは `/proc/meminfo` とコンテナの cgroup 制限の小さいほうを使います（`setup.py` `ram_gb`）。それより古いイメージはホストの合計である `/proc/meminfo` からしか RAM を読み取らないため、その場合、制限されたコンテナは `LOW_RAM=on` を要求する必要があります（Dockerfile のコメント `:31`、`docs/INSTALL.md:116-118`）。これがないとセットアップは RAM 内モードを選択し、コンテナが OOM キルされる可能性が高くなります。llamaMan はメモリ制限が設定されている場合は常に `LOW_RAM=on` を強制し、UI は 64 GB 未満で警告を表示します。`memlock=-1` は重要です。エンジンが GPU DMA 用にアリーナの一部をページロックし、固定できないエキスパートはより低速なホストコピーを経由するためです（`src/prefill/prefill.cpp:110`, `:207-214`）。ソースコード上、memlock 制限がないと失敗というよりは速度低下のように見えますが、**GPU なしでは検証できませんでした**。llamaMan は常にこれを設定します。

また、ソースコードより: Flash-Next パスでは、Strata は一度に1つのリクエストを処理します（`server.py:1323`）。Dockerfile は `STRATA_EXECV=1` を設定しているため、サーバーは PID 1 となり `docker stop` が届きます。ダウンロードの途中で停止したコンテナは、次回の起動時に `.part` ファイルから再開します。

## 設計上の決定事項

- **並行性は起動時、プリセットマージ時、ライブプリセット編集時、保存されたプリセット内で強制的に 1（独自パスのファミリーでは `strata_parallel`）になります。** ゲートによりサイドカープロキシが強制されるため、キューイングは Strata の内部ではなく llamaMan（`RequestGate`）内で行われます。
- **フィンガープリントによる `REINSTALL`。** Context、ビジョン、KV、Low-RAM、GPU ピニングは、ボリューム上の Strata のモデルごとの設定に記録されます。`DATA_DIR/strata_setups.json` は各モデルが最後に正常に稼働した設定を記憶し（データボリュームとセットアップタグをキーとする）、異なる場合にのみ `REINSTALL=1` が送信されます。不明なフィンガープリント（llamaMan 経由の初回起動、または手動でセットアップされたボリューム）も再インストールされます。これにはファイルを再利用する1回のセットアップパスのコストがかかります。独自パスのファミリーのフィンガープリントにはソースファイルのパス、サイズ、更新時刻も含まれ、そのセットアップはトークナイザーを再構築するため、同じサイズの別のファインチューンが前のものとともに提供されることはありません。
- **Inkling-2-Mini のフィンガープリントには `strata_parallel` も含まれます。** セットアップがスロットごとの領域を確保してエキスパートを配置するためです。
- **ノードあたり Strata モデルごとに1つのアクティブインスタンス。** 1つのモデルの2つのインスタンスが同じファイルに対してセットアップを実行することを防ぎます。
- **llamaMan がそのモデルをダウンロードしている間は起動が拒否されます。** コンテナがボリュームに2回目のダウンロードを行うのを防ぐためです。
- **事前ダウンロードされたシャードは更新チェックの出所確認をスキップします。** 固定されたファイルがリポジトリの `main` に「更新」されてはならないためです。
- **仮想モデルは実行可能な場合にのみ一覧表示されます**（**Strata engine**, Settings → Node & limits かつ NVIDIA または ROCm GPU）: `/api/models`、`/api/tags`、`/v1/models`、および名前解決。更新スキャンとクラスタモデルスナップショットはファイルのみのままです。ピアは `snapshot.system.engines`（`system` の下にネストされているため、古いピアは無視します）からエンジンの利用可能性を学習します。
- **ロード段階** はコンテナログの最後の 64 KB から取得されます: セットアップの `=== Step N ===` ヘッダー、ダウンロードの `\r` 進捗行、サーバーの "loading the model"。これはベストエフォートであり、取得できない場合は段階行の非表示にグレースフルにフォールバックします。
- **vLLM (#53)** は別の `Engine` となります: 独自のイメージ、コマンド、ポート（`internal_port`）、ヘルスセマンティクス、起動フィールド。両方のエンジンがポート 8080 を使用すると想定している箇所（`resolve_llama_endpoint` の呼び出し元）は、その際にパラメータ化する必要があります。

## GPU なしでは未検証の項目

- 実際の Strata の起動、初回実行のダウンロード、パックビルド、ロード、およびチャット。上記はすべて上流のソースコードと Docker をモックした単体テストに対して確認されており、Strata コンテナは実機で実行されていません。
- 実際の初回起動時の正確なログ形式。段階パーサーは `setup.py` の `step()` / `download()` の出力とサーバーの起動出力を追跡します。
- `memlock=-1` がない場合の挙動、およびコンテナ制限下で `LOW_RAM=on` の場合に実際に使用される RAM。
- 使用中の Docker バージョンでのネストされたバインドマウント（`/data` の名前付きボリューム上の `/data/models/<tag>`）。Docker はネストされたマウントをサポートしていますが、ここでは実機テストされていません。

## 既知の制限事項

- AMD: イメージは手動で選択します（gfx アーキテクチャの検出はまだありません）。セットアップ前にイメージがカードに合っているかは確認されず、共有データボリューム上で別バリアントのイメージが作成した run config も検出されません。
- ビジョンエンコーダ（mmproj）は常に Strata 自身によってボリュームにダウンロードされます。
- Strata 独自の Web UI（`/`, `/settings`, `/load`, `/unload`）はインスタンスポート経由でアクセス可能ですが、llamaMan はこれを使用または管理しません。アイドル時のアンロード機能は使用されず、代わりに llamaMan のスリープがコンテナを停止します。
- セットアップに記録されている設定を変更すると、次回の起動時に Strata のセットアップパスが再実行されます（ファイルは再利用されます）。
- 初回起動は HTTP クライアント自身のタイムアウト（Open WebUI など）よりも長くかかる場合があります。llamaMan は **Strata load timeout** (Settings → Node & limits) まで待機し続けますが、クライアントが先に諦める可能性があります。事前にダウンロードするか、サービスを提供する前に UI から一度起動してください。
- カタログ（ファミリー、サイズ、固定リビジョン、ファイル名）は Strata の `setup.py` のミラーです。上流で新しいファミリーやサイズが追加された場合は、`core/engines/strata.py` で対応する編集が必要です。

## 手動検証チェックリスト (NVIDIA ホスト)

前提条件: NVIDIA ドライバ 580+、動作する `docker run --gpus all`、推奨 64 GB RAM、約 150 GB の空きディスク容量。

1. **ビルド:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`。オプションで `--build-arg CUDA_ARCHITECTURES=<your arch>` を追加。またはステップ2の後、Settings → Docker Images → *Manage Strata images* → **Pull repo & build latest**。このノードの GPU 世代向けにのみビルドされます。
2. **有効化:** **Settings → Node & limits** で **Strata engine** をオンにします（再起動は不要）。
   - `GET /api/engines` で strata の `available: true` とそのモデル（組み込みリストに12個）が表示されること。
   - Settings → Docker Images → *Manage Strata images* で `strata:latest` が **local** として表示されること。
3. **ゲーティング:** NVIDIA GPU も ROCm GPU もないノード（または **GPU type** `intel` / `vulkan` (Settings → Node & limits)）では Strata モデルは一覧表示されず、`/strata/qwen-IQ2_XS` に対する `POST /api/instances` は理由とともに 400 を返すこと。
4. **UI からの起動:** `strata/qwen-IQ2_XS` を選択。
   - llama.cpp 専用フィールドが非表示になり、Strata セクションが表示され、Max Concurrent が 1 に固定されること。
   - 32g のメモリ制限を設定し、64 GB 未満の警告が表示されることを確認。再度クリアする。
   - 起動。
5. **初回実行（コンテナ内ダウンロード）:**
   - インスタンスカードに *setting up → downloading NN% → preparing pack → loading* と表示されること。
   - Logs ボタンで Strata のセットアップ出力がストリーミングされること。
   - カードが **healthy** になり、`docker inspect` で `Ulimits: memlock -1`、環境変数、`/data` ボリュームが表示されること。
6. **チャット:**
   - Ollama プロキシ経由: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - `:42069` 上の `/v1/chat/completions` 経由、およびインスタンスポートへ直接。
   - `model: "qwen3.8-flash-next-iq2_xs"` も試行。
   - 2つのリクエストを同時に送信: 2つ目はキューイングされること（カードに 1/1 active · 1 queued と表示）。
7. **アイドルスリープと復帰:**
   - Idle Timeout を 1分に設定（コールドスタート警告が表示されます）。1分後、インスタンスは **sleeping** になり、コンテナは削除されること。
   - 次のリクエストで復帰し（数分）、応答が返ること。
   - ログにセットアップパスがないこと（`=== Step` 行なし。`docker inspect` に `REINSTALL` なし）。
8. **設定変更:**
   - コンテキストを 65536 に変更して再起動。
   - `docker inspect` に `REINSTALL=1` が表示され、ログにダウンロードなしのセットアップパスが表示されること。
   - 次回の再起動時、`REINSTALL` が再びなくなること。
9. **事前ダウンロードパス:**
   - 別のモデル（例: `strata/qwen-Q2_0`）を選択し、*Pre-download with llamaMan* をクリック。
   - Downloads タブに固定リビジョンのダウンロードが表示されること。
   - ダウンロード中の起動は拒否されること。
   - 完了後に起動: `docker inspect` で `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0` が表示され、ログにシャードのダウンロードがないこと（MTP レイヤーとパックのみ）。
10. **停止 / 削除:** インスタンスを停止。コンテナが削除され、Remove でカードが消去されること。
11. **Strata インスタンスが実行中の状態で llamaMan を再起動:**
    - 再アタッチされること（状態の復元）、または状態が失われた場合は引き取られること: `state.json` から削除して再起動。
    - カードに Strata バッジと `strata/qwen-IQ2_XS` が表示されること。
    - リクエストが引き続き機能すること。
12. **ベアメタルモード:**
    - `python app.py`（`LLAMAMAN_IN_DOCKER=false`）で llamaMan を実行し、ステップ 4〜6 を繰り返す。
    - llamaMan は `LLAMA_HOST_ADDR` 上の公開ポートに接続すること。
13. **クラスタ:**
    - Strata を実行できないピア（NVIDIA GPU も ROCm GPU もない）を追加。Strata モデルは、対応ノードがターゲットノードの場合にのみ表示されること。
    - 他のノードの UI から対応ピア上で起動できること。
14. **llama.cpp への影響なし:** 以前と同様に GGUF モデルを起動。
    - コマンドライン（`docker inspect` Args）がアップグレード前と一致すること。
    - アップグレード前に保存されたプリセットが変更なしでロードおよび起動できること。
