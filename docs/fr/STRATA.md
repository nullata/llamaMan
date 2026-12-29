# Moteur Strata

> **Remarque :** ceci est une traduction et peut être en retard sur la [version anglaise](../en/STRATA.md), qui fait foi.

*(opt-in, NVIDIA ou AMD)* [Strata](https://github.com/Niko1221/Strata) fait tourner la famille mixture-of-experts Qwen3.8-Flash-Next (et ses variantes Coder, Swift 1.5 et Unsloth), Qwen3.6-35B-A3B et Inkling-2-Mini sur des GPUs NVIDIA ou AMD (ROCm) grand public plus la RAM système. llamaMan peut lancer, surveiller, proxyser, endormir/réveiller et stopper des instances Strata à côté de celles de llama.cpp. Le comportement de llama.cpp ne change pas : la couche moteur (`core/engines/`) garde le lancement llama.cpp identique octet pour octet (testé par snapshots).

## Sommaire

- [Premiers pas](#getting-started) · [Qwen3.6-35B-A3B et fine-tunes](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash et Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Limites et comportement](#limits-and-behaviour) · [Notes de conception et vérification](#design-notes-and-verification)

<a id="getting-started"></a>
## Premiers pas

**1. Obtenir une image.** Pour AMD, voir [AMD (ROCm)](#amd-rocm) plus bas. Pour NVIDIA (l'hôte a besoin du pilote NVIDIA **580+**, c'est-à-dire CUDA 13, et du NVIDIA Container Toolkit). Après avoir activé Strata (étape 2), soit tirer par nom une image de confiance dans **Settings → Docker Images** (moteur *Strata* dans la ligne de pull), soit utiliser **Pull repo & build latest**, qui télécharge le dépôt dans `STRATA_SRC_DIR` et construit **Built image name** via le socket Docker pour les générations GPU du node (lues depuis le pilote ; toutes celles prises en charge si cela échoue), ou la construire à la main :

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

Upstream publie une image ROCm par famille de GPU. Tirez celle de votre carte dans **Settings → Docker Images** (moteur *Strata*), ou définissez-la comme **Default Strata image** :

| Carte | Image |
|---|---|
| Série RX 9000, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| Série RX 7000 (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- Le node doit tourner en mode ROCm : détecté via une carte AMD, ou **GPU type** `rocm` (Settings → Node & limits). Avec **GPU type** `vulkan` Strata est refusé, car le mode Vulkan ne transmet pas `/dev/kfd`. Mettez aussi **GPU type** `rocm` quand un iGPU Intel est à côté de la carte AMD.
- *Pull repo & build latest* est masqué sur les nodes AMD : le Dockerfile du dépôt ne compile que le moteur CUDA.
- Une image contient une famille de GPU, donc un node avec des cartes de deux familles (p. ex. RX 7900 XTX + RX 9070) doit avoir **GPU Devices** épinglé sur une seule famille.
- Les RX 6000 (RDNA 2) et le 780M n'ont pas d'image publiée et ne sont pas pris en charge.
- Pas encore vérifié sur du matériel AMD ; merci de signaler ce qui fonctionne.

**2. Activez-le** sur le nœud llamaMan : activez **Strata engine** dans **Settings → Node & limits**. Settings → Docker Images affiche alors la carte Strata : les images Strata téléchargées, celle construite (commits téléchargé et construit, le bouton de build) et leur mise à jour automatique. Le formulaire de lancement propose Strata dès que l'une d'elles est sur le nœud.

**3. Lancement.** La bibliothèque de modèles gagne une entrée virtuelle par famille × taille : `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(expérimental)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Chacune est sa propre instance et son propre conteneur, donc changer de modèle fonctionne comme avec llama.cpp : lancer ou réveiller une autre instance, avec les règles habituelles d'[éviction](MODELS.md#model-eviction) (une instance Strata est un modèle de chat). Les entrées apparaissent aussi dans `/api/tags` et `/v1/models`, et les requêtes peuvent utiliser l'id (`strata/qwen-IQ2_XS`, n'importe quelle casse, `:tag` ignoré) ou le propre nom servi de Strata (`qwen3.8-flash-next-iq2_xs`).

Le formulaire de lancement masque les champs propres à llama.cpp (GPU layers, MoE, threads, parallel, types KV, flash attention, spec decoding, mmproj, DRY, extra args) et montre **Image Input** (no / GPU / CPU), **KV Cache** (défaut Strata int8, `int8`, `q4_0`, `k8v4`) et **Low-RAM Mode** (auto / on / off). L'API rejette les champs propres à llama.cpp définis pour un modèle Strata.

La liste déroulante **Inference Engine** propose Strata pour un fichier que Strata peut exécuter (l'un de ses fichiers de modèle ou un fine-tune de Qwen3.6-35B-A3B, marqué *Strata* dans la bibliothèque) sur un node qui peut l'exécuter et dispose de son image. Sans modèle sélectionné, il est proposé librement, et le bouton **Models** à côté ouvre le catalogue, prêt à télécharger. Strata est grisé tant qu'un modèle qu'il ne peut pas exécuter est sélectionné - cliquez à nouveau sur ce modèle pour le désélectionner (le formulaire de lancement revient à son état sans modèle) et l'option se libère. Un fichier `.strata` d'Inkling-2-Mini apparaît aussi dans la bibliothèque, et Strata est son seul moteur : le sélectionner choisit Strata et grise llama.cpp.

**Premier démarrage.** Sur les familles Flash-Next, Strata télécharge ~58-111 GB, prépare son « pack » et récupère sa couche MTP avant que le serveur n'ouvre son port ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) est plus petit et saute la couche MTP) ; les démarrages suivants vont directement au chargement (1-3 minutes). La carte d'instance affiche *setting up → downloading (avec %) → preparing pack → loading* parsé depuis le log du conteneur, et le bouton Logs streame le log. Deux façons de télécharger :

- **Laisser Strata télécharger** dans son volume `/data` (défaut).
- **Pré-télécharger avec llamaMan** (bouton dans la section Strata, ou `POST /api/engines/strata/download`) : une entrée ordinaire dans l'onglet Downloads (progression, pause/reprise, retry, jetons HF, plafonds de vitesse) qui récupère les shards depuis la révision Hugging Face épinglée par Strata vers `MODELS_DIR/strata/<tag>/`. Une fois terminés, ils sont bind-mountés dans le conteneur et le setup de Strata les utilise au lieu de télécharger. Un lancement est refusé pendant que ce téléchargement est en cours. La couche MTP (~5 GB) et le pack restent préparés par Strata au premier démarrage.

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B et fine-tunes

Qwen3.6-35B-A3B possède son propre chemin de moteur dans Strata et se compose d'un unique fichier GGUF, sans pack ni couche MTP séparée.

| Taille | Téléchargement | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Les fine-tunes fonctionnent.** Tout GGUF unique dans la bibliothèque de modèles peut tourner sur Strata si son nom se termine par l'une de ces tailles et que son nom contient `35B-A3B` ou que l'architecture du fichier est `qwen35moe`. llamaMan le monte sous le nom publié, et Strata avertit d'un build différent mais ne le refuse pas. Les clients s'adressent à lui sous le nom `strata/qwen36-<size>`, `qwen3.6-35b-a3b-<size>`, ou via un nom de groupe de files, et non par le propre nom du fine-tune.

- **Requêtes à la fois.** Le champ **Requests at Once** du formulaire de lancement (`strata_parallel`, 1 à 8, 1 par défaut) définit combien de requêtes tournent ensemble, et Max Concurrent suit cette valeur. Chaque slot supplémentaire retire environ 1.5 GB de VRAM à 32K de contexte aux experts, et sur des cartes 12 ou 16 GB en mode hybride plus de slots ralentissent chaque requête. Le modifier ne nécessite pas de nouveau setup.
- **Le contexte** est limité à 262144 tokens, la longueur entraînée du modèle.
- **Les images sont désactivées pour l'instant.** Son encodeur d'image n'est pas encore téléchargé ni monté.
- **Un seul GPU.** Strata n'utilise que le premier GPU sur ce chemin. KV Cache, Low-RAM Mode et Layer Split ne s'appliquent pas et sont masqués.
- **Changer de fichier relance le setup.** Deux fichiers de même taille partagent un même id de modèle, une config d'exécution et un tokenizer sur le volume. Lancer un fichier différent exécute le setup et reconstruit le tokenizer, et ils ne peuvent pas tourner côte à côte sur un même node.
- **Images plus anciennes.** Si le moteur de l'image ne possède pas cette famille, le setup s'arrête et la carte d'instance invite à mettre à jour l'image.

## Inkling-2-Mini

Strata exécute Inkling-2-Mini de Thinking Machines (26.4B-A3.4B) avec un moteur à lui (`strata-inkling`, dans `shapes/inkling2` de l'image). Chaque taille est un fichier, monté sous son nom publié comme Qwen3.6-35B-A3B. llamaMan liste les tailles que liste le `setup.py` de l'image (`INKLING_FAMILIES`) :

| Tailles | Source | Téléchargement |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Les builds `.strata` propres à Strata (`strata-engine/Inkling-2-Mini-Strata`), avec le drafter DSpark intégré | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Les GGUF d'Unsloth (`unsloth/Inkling-2-Mini-GGUF`, au commit que Strata épingle) | 7.8-22.9 GB |

Téléchargez une taille depuis le catalogue **Models**, puis lancez-la depuis la bibliothèque de modèles. Les fichiers `.strata` y apparaissent avec un badge *STRATA* et ne tournent que sur Strata. Les clients l'adressent comme `strata/inkling-2-mini-<size>` ou `inkling-2-mini-<size>`.

- **Requêtes à la fois :** de 1 à 64. Le setup place les experts avec de la place pour autant de slots, donc le changer relance le setup.
- **Contexte :** jusqu'à 1M tokens (menu du setup : 8K-256K).
- **Images :** le setup télécharge le lecteur `Inkling-2-Mini-Vision.strata` (0.64 GB) dans le volume de données la première fois que les images sont activées. Les fichiers `mmproj` d'Unsloth sont des projecteurs llama.cpp, que le moteur de Strata ne sait pas lire.
- **Le drafting est désactivé sur les tailles GGUF.** llamaMan ne télécharge que le fichier du modèle, et le setup ne fait du drafting que si un fichier de drafter DSpark se trouve à côté. Les builds `.strata` portent leur drafter dans le fichier.
- KV Cache, Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

## Qwen4-35B-A3B

Strata exécute Qwen4-35B-A3B de Qwen sur un moteur qui lui est propre (`strata-q4-lite`, Strata 0.2.26 et suivants). llamaMan liste les builds que liste le `setup.py` de l'image (`QWEN4_FAMILIES`) :

| Build | Pour | Téléchargement | RAM |
|---|---|---|---|
| `Compact` | une carte de 12-16 Go | 23.5 GB | 24 GB |
| `Balanced` | une carte de 24 Go | 34.7 GB | 35 GB |
| `Ultra` | une carte de 32 Go ou plus | 40.1 GB | 40 GB |

Chaque build est un fichier `.strata`, et le setup lit aussi les fichiers à côté : la table PLE (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11,5 Go), le sidecar MTP, le fichier Loop et le tokenizer. Télécharger un build depuis le catalogue **Models** les récupère tous dans `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` en un seul téléchargement (les tailles ci-dessus les incluent), et llamaMan monte ce dossier. La table PLE n'apparaît pas dans la bibliothèque de modèles. Un fichier de build dont le dossier n'a pas l'un d'eux est refusé au lancement. Les clients l'appellent `strata/qwen4-35b-a3b-<build>` ou `qwen4-35b-a3b-<build>`.

- **KV Cache** (`strata_kv`) : int8 (par défaut), k8v4 (environ 23 % plus petit) ou q4_0 (environ 45 % plus petit). Un format plus petit réduit aussi chaque conversation dans le Conversation Cache, pour des réponses un peu moins exactes.
- **Drafting** (`strata_mtp`) : auto (le moteur décide selon la carte), on ou off.
- **Loop** (`strata_loop`) : désactivé par défaut. Le modèle passe deux fois sur chaque mot : plus lent, mais de meilleures réponses avec beaucoup moins de réflexion. MTP est désactivé tant que Loop est activé.
- Changer l'un des trois relance le setup. Chacun a aussi **Image default**, la valeur par défaut du formulaire : llamaMan ne passe aucun flag et le setup de l'image choisit (les valeurs par défaut indiquées ici).
- **Thinking** (`thinking_override`, le réglage de llamaMan pour tous les modèles) propose les niveaux de ce modèle : off / low / high / x-high. Un changement s'applique dès la requête suivante, sans setup. Un Thinking Effort (`strata_effort`) enregistré par une version antérieure est conservé comme niveau de Thinking.
- **Une requête à la fois.** **Contexte :** jusqu'à 512K tokens.
- **Les images sont désactivées.** Le moteur ne lit pas encore les images avec les builds `.strata`.
- **Les builds GGUF d'Unsloth** (`UD-Q4_K_XL` 36,2 Go, `UD-IQ4_XS` 32,0 Go, `UD-IQ3_XXS` 28,7 Go, les deux shards de chacun) se téléchargent depuis le catalogue ou se lancent depuis la bibliothèque. Au premier lancement, le setup les prépare pour le moteur et écrit environ 20-27 Go (une vue trunk, un pack et le drafter MTP, récupéré depuis le dépôt de Qwen) dans `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` ; les lancements suivants les réutilisent. Vos fichiers sont seulement vérifiés, jamais modifiés. Contexte jusqu'à 1M tokens ; pas de Loop (son fichier n'est pas dans le dépôt d'Unsloth).
- **Builds d'autres dépôts** (23, de 23,1 à 60,0 Go) : les fichiers GSQ-RCO d'ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), les versions abliterated de `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` et `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, les versions Swift d'ukisai (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) et les versions Uncensored d'AtomicChat (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). Un téléchargement récupère le premier fichier du build depuis son dépôt, au commit que Strata fixe, et sa table de mots depuis le dépôt d'Unsloth. La table est enregistrée à côté du premier fichier sous `<file>-00002-of-00002.gguf`, la bibliothèque montre donc un seul modèle, et llamaMan la monte sous le nom propre de la table pour le setup. Chaque build garde sa propre copie de la table (11,5 à 21,8 Go). Le setup les prépare comme ceux d'Unsloth.
- **Pas encore listés :** la table PLE Q8_0. Le log de llamaMan nomme les familles qu'une image liste et que llamaMan ne prend pas en charge.
- Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash et Ling-3.2-Air

Strata exécute Hy4.1-Flash de Tencent et Ling-3.2-Air d'inclusionAI (104B-A7.4B) sur des moteurs dédiés. llamaMan liste les builds que liste le `setup.py` de l'image (`HY4_FAMILIES`, `LING32_FAMILIES`) :

| Modèle | Build | Téléchargement |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172,8 à 197,1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127,8 à 170,0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93,6 à 124,3 GB |
| Ling-3.2-Air | `SQ-96` | 88,7 GB |

Chaque famille range ses builds dans un dossier, `MODELS_DIR/strata/hy4-flash/` ou `MODELS_DIR/strata/ling-3.2-air/`, et llamaMan monte ce dossier. Les clients les appellent `strata/hy4-flash-<build>` et `strata/ling-3.2-air-SQ-96`.

- **Hy4.1-Flash** (Strata 0.2.44 et plus récent) : un téléchargement par build récupère chacun de ses fichiers depuis son propre dépôt : le fichier du modèle (en deux parties pour les builds d'AngelSlim et de Xylolabs) depuis `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` ou `Xylolabs/Hy4.1-flash-GGUF`, le drafter DFly2.1 depuis `strata-engine/Hy4.1-Flash-Strata` (celui d'un build GSQ-RCO depuis le dépôt d'ISTA-DASLab) et le lecteur d'images depuis le dépôt d'ISTA-DASLab. Un build GSQ-RCO lit aussi depuis le SSD, pendant qu'il répond, le fichier Engram de 126,7 Go (`Hy4.1-flash-Engram-BF16.gguf`) ; les builds GSQ-RCO le partagent, donc un build suivant le conserve. Les builds d'AngelSlim ont la même deuxième partie (63,4 Go), ceux de Xylolabs aussi (35,6 Go), mais chaque build télécharge sa propre copie : setup ne lit dans le dossier que les fichiers du build. Contexte jusqu'à 1M tokens. Les images fonctionnent (`strata_vision`). **Drafting** (`strata_mtp`) : auto ou off.
- **Les builds de Hy4.0** (`SQ-64`, `SQ-96`, `SQ-128`, fichiers `.strata`) sont désormais les `legacy_models` de la table. Setup les exécute toujours, donc un nœud qui en a déjà un le garde dans la liste, avec son fichier Engram (`Hy4-Flash-Engram-Q8.strata`) ; ils ne sont plus proposés au téléchargement. Contexte jusqu'à 128K tokens ; images désactivées.
- Le fichier du modèle **Ling-3.2-Air** est stocké sur Hugging Face en deux parties. Le téléchargement récupère une partie à la fois, l'ajoute au fichier puis la supprime : le disque a besoin d'environ 130 Go au maximum. Le sidecar MTP et le fichier Vision sont inclus. Contexte jusqu'à 256K tokens ; les images fonctionnent (`strata_vision`).
  - **Thinking** (`strata_thinking`) : désactivé par défaut. Une requête peut quand même demander l'inverse.
  - **Drafting** (`strata_mtp`) : auto (le moteur décide), on ou off.
  - **Memory Tier** (`strata_tier`) : auto, A (tout en mémoire vidéo, une carte d'environ 88 Go), B (les experts les plus utilisés en mémoire vidéo, le reste en RAM) ou C (une partie en RAM, le reste lu depuis le SSD, lent).
  - Modifier l'un des trois relance le setup. Chacun a aussi **Image default**, la valeur par défaut du formulaire : llamaMan ne passe aucun flag et le setup de l'image choisit (les valeurs par défaut indiquées ici).
- **Une requête à la fois.** Les fichiers Engram, MTP et Vision n'apparaissent pas dans la bibliothèque de modèles, et un build dont le dossier n'en a pas un est refusé au lancement.
- KV Cache, Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata exécute Muse-Glimmer 1.5 30B de Meta, un modèle dense qui lit aussi les images, sur un moteur à lui (`strata-glimmer`, Strata 0.2.44 et suivants). llamaMan liste chaque build que liste le `setup.py` de l'image (`GLIMMER_FAMILIES`), y compris les builds étendus. Chaque build est un GGUF de l'un de ces dépôts, au commit que Strata fixe :

| Builds | Dépôt |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | les dépôts CHiPS-Abliterated de Kujirachan |

- **Un téléchargement par build** récupère le fichier du modèle, le drafter DFlash-2 (environ 1,6 Go) et le lecteur d'images (environ 2 Go), chacun depuis son propre dépôt (le drafter d'un build Unsloth vient du dépôt d'ISTA-DASLab). Avec les trois, un build fait environ 14 à 59 Go.
- Tous les builds sont dans `MODELS_DIR/strata/glimmer/`, que llamaMan monte ; un deuxième build garde le drafter et le lecteur d'images déjà présents. Les clients les appellent `strata/glimmer-<build>`.
- Contexte jusqu'à 1M tokens. Les images fonctionnent (`strata_vision`).
- **Requests at Once** (`strata_parallel`) : de 1 à 64. Setup prévoit la mémoire pour elles, donc un nouveau nombre relance setup.
- **Drafting** (`strata_mtp`) : auto (le moteur décide), on ou off.
- **Thinking** propose les niveaux de Glimmer : low, medium, high et xhigh (le défaut de Strata). Il n'y a pas d'off : Strata le prend comme low.
- KV Cache, Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata exécute NemoChonk-Nano-95B-A7B de Mistral AI (Mistral 5 Nano), qui lit aussi les images, sur un moteur à lui (`strata-nemochonk`, Strata 0.2.44 et suivants). llamaMan liste les builds que liste le `setup.py` de l'image (`NEMOCHONK_FAMILIES`) :

| Builds | Dépôt | Téléchargement |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31,0 à 42,8 Go |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53,6 Go, 41,0 Go |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53,6 Go, 41,0 Go |

- **Un téléchargement par build** récupère le fichier du modèle depuis son dépôt et, depuis `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`, le lecteur d'images (environ 1,7 Go), le drafter DMTP5 (environ 1,1 Go) et les fichiers du tokenizer, rangés dans `tokenizer/` dans le dossier, comme dans le dépôt. Le dépôt d'un build CHiPS garde son fichier sous le nom du build officiel ; llamaMan l'enregistre sous son propre nom, il ne remplace donc jamais le build officiel.
- Tous les builds sont dans `MODELS_DIR/strata/nemochonk/`, que llamaMan monte ; un deuxième build garde les fichiers déjà présents. Les clients les appellent `strata/nemochonk-<build>`.
- Le dépôt officiel est suivi sur `main` ; les dépôts GSQ-RCO et CHiPS sont aux commits que Strata fixe.
- Contexte jusqu'à 1M tokens. Les images fonctionnent (`strata_vision`). Une requête à la fois.
- **Drafting** (`strata_mtp`) : auto (le moteur décide), on ou off.
- **Thinking** propose low, high et xhigh ; Strata lit xhigh comme le max de NemoChonk.
- Les GGUF de la communauté que la table liste aussi ne sont pas proposés.
- KV Cache, Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata exécute DeepSeek-V4.1-Flash-1214, qui lit aussi les images, sur un moteur à lui (`strata-dsv41`, Strata 0.2.44 et suivants). llamaMan liste les builds que liste le `setup.py` de l'image (`DSV41_FAMILIES`) :

| Builds | Dépôt | Téléchargement |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223,5 à 258,4 Go avec l'Engram IQ4_NL |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315,9 à 350,9 Go avec l'Engram MXFP8 |

- **Un téléchargement par build** récupère ses cinq parties, le drafter DSpark-3 (environ 8,5 Go) et le lecteur d'images depuis `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, plus la table Engram dans le format choisi à côté du bouton Download : IQ4_NL (un GGUF d'environ 111 Go, par défaut) ou MXFP8 (les deux derniers safetensors de `deepseek-ai/DeepSeek-V4.1-Flash-1214`, environ 203 Go). Setup prend celui qui est dans le dossier ; un seul suffit pour démarrer.
- Tous les builds sont dans `MODELS_DIR/strata/deepseek41/`, que llamaMan monte ; un deuxième build garde les fichiers déjà présents, l'Engram aussi. Les clients les appellent `strata/deepseek41-<build>` ; Strata les sert sous `deepseek-v4.1-flash-<build>`.
- Les deux dépôts sont suivis sur `main`.
- Contexte jusqu'à 1M tokens. Les images fonctionnent (`strata_vision`). Jusqu'à 8 requêtes à la fois (`strata_parallel`) ; setup prévoit sa mémoire pour elles, un nouveau nombre relance donc la configuration.
- **Drafting** (`strata_mtp`) : auto (le moteur décide) ou off.
- **Thinking** propose low, medium, high et xhigh ; Strata lit xhigh comme le max de DeepSeek.
- KV Cache, Low-RAM Mode, Layer Split et Skip Rarely Used Experts ne s'appliquent pas et sont masqués.

<a id="limits-and-behaviour"></a>
## Limites et comportement

- **Une requête à la fois** (sauf [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) et [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent est forcé à 1 ; les requêtes suivantes patientent dans la gate de llamaMan (Max Queue Depth, puis 429).
- **RAM.** Strata charge 32-62 GB en RAM (`--ulimit memlock=-1` est toujours défini). Une **System Memory Limit** force le mode Low-RAM (le setup de 0.2.x voit la limite du conteneur, mais les images plus anciennes ne lisent que la RAM de l'hôte) ; l'UI avertit sous ~64 GB. Depuis 0.2.17, le setup laisse 17 GB libres au lieu de 24 pour le budget RAM d'Unsloth UD-Q4_K_XL / UD-IQ4_XS, et llamaMan déplace une fois, au démarrage suivant, les budgets configurés sous 0.2.16 vers la nouvelle règle.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) est désactivé par défaut depuis Strata 0.2.17. Choisir un rang (7 correspond au « On » de Strata) décode plus vite, mais les réponses diffèrent légèrement du modèle complet. La valeur est écrite dans la run config du modèle à chaque démarrage, donc la changer ne demande pas de nouveau setup. Non proposé pour Qwen3.6-35B-A3B.
- **Conversation Cache** (`--conversation-cache-mib`) et **Conversations Kept** (`--conversation-cache-slots`). Quand une autre requête arrive entre deux tours d'une conversation, Strata met la conversation de côté en RAM pour que son tour suivant reprenne au lieu de relire tout le prompt. Strata dimensionne lui-même cette RAM (40 % de ce qui est libre après le chargement, 8 Go au plus), et une conversation qui ne tient pas est abandonnée : une conversation Qwen4-35B-A3B de 54K tokens demande environ 1,1 Go. Vide laisse le choix à Strata (4 conversations) ; un Conversation Cache de 0 le désactive. Les deux sont écrits dans les `user_args` de la run config à chaque démarrage, donc les changer ne demande pas de setup. Un moteur qui n'a pas l'option démarre sans elle, et le log de démarrage le signale.
- **Nouveau pin du Coder (0.2.17).** Strata épingle désormais un nouveau shard 1 IQ1_M pour le modèle Coder, de même taille que l'ancien. Un Coder téléchargé plus tôt par llamaMan continue de fonctionner, mais setup le signale comme « not the published file » et sert les anciens poids. Pour passer au nouveau build, supprimez le dossier du modèle sous `MODELS_DIR/strata/`, téléchargez-le à nouveau et relancez.
- **Les réglages sont intégrés au setup de Strata.** Context / image input / KV / Low-RAM / GPU pinning sont enregistrés par modèle sur le volume de données. llamaMan se souvient des réglages avec lesquels chaque modèle est devenu healthy pour la dernière fois et ne passe `REINSTALL=1` que quand ils changent (les fichiers sont réutilisés).
- **L'idle timeout** fonctionne (le sommeil stoppe le conteneur ; la requête suivante le réveille), mais un cold start prend des minutes et la requête qui réveille attend (**Strata load timeout**, Settings → Node & limits).
- **Une instance par modèle Strata par node** (les instances d'un même modèle partagent son setup sur le volume).
- **NVIDIA ou AMD (ROCm) uniquement.** L'option est indisponible, avec la raison, sur les nodes Intel / Vulkan / CPU et quand **Strata engine** (Settings → Node & limits) est désactivé. Dans un cluster chaque node annonce ses moteurs, donc seuls les nodes capables proposent des modèles Strata.
- llamaMan en bare-metal atteint Strata de la même façon que llama-server (port publié sur `LLAMA_HOST_ADDR`).

---

<a id="design-notes-and-verification"></a>
# Notes de conception et vérification

Cette page couvre le fonctionnement de l'intégration, ce dont elle dépend côté upstream, ses limites, et comment la vérifier sur un vrai hôte
NVIDIA.

Les références upstream pointent vers le commit Strata `99f3dbd` (2026-10-03).

## Comment ça s'intègre

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- Le moteur d'une instance est `config["engine"]`. Une valeur manquante signifie llama.cpp, donc chaque ligne
  d'instance, préréglage et étiquette de conteneur existants garde sa signification. Les configs llama.cpp ne sont jamais estampillées de la clé, car cela
  changerait l'étiquette `llamaman.config` du conteneur. `tests/fixtures/llamacpp_container_spec.json` contient les
  kwargs `containers.run` d'avant le refactor pour 9 configs × 5 fabricants GPU, et `tests/test_engines.py` vérifie qu'ils
  sont inchangés.
- Aucune migration de stockage n'est nécessaire. Préréglages et instances sont des blobs JSON dans les deux backends (`presets.json` /
  `state.json`, et les colonnes TEXT `data` de MariaDB), donc `engine` et `strata_*` sont des clés additives.
- Chaque modèle Strata est une entrée virtuelle, `/strata/<family>-<SIZE>` (id `strata/<family>-<SIZE>`), et est sa propre
  instance et son propre conteneur. Changer de modèle, éviction, sommeil et réveil fonctionnent comme pour les fichiers GGUF.
- `_run_container` prend le `container_spec()` du moteur et ajoute les périphériques GPU que le moteur demande. Un conteneur
  Strata reçoit :

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images) (sinon l'image construite, puis une image Strata tirée) |
  | command | aucune (l'entrypoint ne lit que des variables d'environnement) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (familles Flash-Next ; écrit dans le `env` de la run config sous `STRATA_ROUTE_TAIL_SKIP`), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept ; écrits dans les `user_args` de la run config par `CONV_CACHE_SCRIPT`), `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`? (familles avec chemin propre uniquement ; requêtes à la fois ; le setup d'Inkling-2-Mini le reçoit aussi en `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | `device_requests` NVIDIA, ou sur AMD `/dev/kfd` + `/dev/dri`, les GID render/video de l'hôte et `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)) |
  | mounts | volume de données → `/data` ; logs ; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>` (`<family>-<SIZE>` pour non-qwen ; le dossier de shards sensible à la casse de setup.py) (rw), quand llamaMan détient des shards complets, et il en va de même pour un modèle à fichier unique lancé depuis la bibliothèque, quel que soit son nom |
  | mem_limit | depuis System Memory Limit (force `LOW_RAM=on`) |
  | network / ports / labels | comme pour llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

## Réponses aux questions ouvertes

1. **Préparation.** `/health` répond `{"status": "ok", ..., "service": "strata"}` avant la gate de clé API
   (`serve/server.py:2172`). Le port HTTP ne s'ouvre qu'après le chargement du modèle : `serve()` tourne à
   `server.py:3008`, après le démarrage du moteur à `:2925`. Pendant que Strata télécharge ou charge, les connexions sont
   refusées, donc le health check existant de llamaMan (`status == "ok"`) n'a besoin d'aucun cas particulier. `/v1/models` renvoie une liste vide
   tant que le modèle est déchargé en mode lazy (`server.py:2190`), ce n'est donc pas un bon signal de préparation.
   `/v1/status` exige la clé API quand une est définie.
2. **Réglages.** Tout est passé en variable d'environnement lue par `docker-entrypoint.sh` : `HOST`, `PORT`, `API_KEY`,
   `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION` (`:14-24`). Les arguments de commande sont ignorés,
   car l'entrypoint reconstruit `$@` (`:42`, `:65`). Le GPU pinning utilise la numérotation conteneur : le runtime NVIDIA (ou `ROCR_VISIBLE_DEVICES` sur AMD)
   renumérote les GPUs hôtes que llamaMan attache, donc l'hôte `1,3` devient `GPUS=0,1`. llamaMan ne définit pas `API_KEY`, ce qui
   correspond à sa façon de faire tourner llama-server (pas de clé) ; son propre proxy et son auth sont devant.
3. **Réutiliser des GGUF sur disque.** `setup.py` a `--gguf-dir` (`setup.py:2954`), mais l'entrypoint ne le transmet jamais.
   Setup accepte cependant des shards complets déjà placés sous `/data/models/<fam tag><SIZE>/<original name>` (p. ex. `IQ3_S`, `coder-IQ1_M`; sensible à la casse) : il vérifie chacun
   contre son propre répertoire de tenseurs et le marque terminé (`setup.py:3389-3405`, « #173 »). llamaMan bind-monte donc
   sa copie là (lecture-écriture, pour les marques `.done`), et seulement une fois son propre téléchargement de ces shards
   terminé. Les shards sont récupérés depuis les révisions Hugging Face que Strata épingle (`setup.py:65-70`,
   reproduites dans `core/engines/strata.py`). La couche MTP (~5 GB) et le pack restent préparés dans le conteneur.
4. **Limite mémoire / memlock.** Le setup de 0.2.x prend le plus petit de `/proc/meminfo` et de la limite cgroup du conteneur
   (`setup.py` `ram_gb`). Les images plus anciennes ne lisent que `/proc/meminfo`, qui est le total de l'hôte, donc là un conteneur
   plafonné doit demander `LOW_RAM=on` (commentaire du Dockerfile à `:31`, `docs/INSTALL.md:116-118`). Sans cela, setup choisit
   le mode in-RAM et le conteneur sera probablement tué par OOM. llamaMan force `LOW_RAM=on` dès qu'une limite mémoire est
   définie, et l'UI avertit sous 64 GB. `memlock=-1` compte car le moteur verrouille en mémoire (page-lock) une partie de son arena pour le DMA GPU,
   et les experts qu'il ne peut pas épingler passent par des copies hôte plus lentes
   (`src/prefill/prefill.cpp:110`, `:207-214`). D'après le source, une limite memlock manquante ressemble à un ralentissement
   plutôt qu'à une panne, mais **je n'ai pas pu vérifier sans GPU**. llamaMan la définit toujours.

Également d'après le source : sur le chemin Flash-Next, Strata sert une requête à la fois (`server.py:1323`). Le Dockerfile définit `STRATA_EXECV=1`,
donc le serveur est PID 1 et `docker stop` l'atteint. Un conteneur stoppé en plein téléchargement reprend depuis ses fichiers
`.part` au démarrage suivant.

## Décisions de conception

- **La concurrence est forcée à 1** (à `strata_parallel` sur une famille avec chemin propre) au lancement, à la fusion de préréglage, aux modifications live de préréglage et dans les préréglages
  sauvegardés. La gate force le proxy sidecar, donc la mise en file se passe dans llamaMan (`RequestGate`), pas dans Strata.
- **`REINSTALL` par fingerprint.** Context, vision, KV, Low-RAM et GPU pinning sont enregistrés dans la config par modèle de
  Strata sur le volume. `DATA_DIR/strata_setups.json` se souvient des réglages avec lesquels chaque modèle est devenu healthy pour la dernière fois,
  indexés par volume de données et tag de setup, et `REINSTALL=1` n'est envoyé que quand ils diffèrent. Un fingerprint inconnu
  (premier lancement via llamaMan, ou un volume configuré à la main) réinstalle aussi. Cela coûte une passe de setup qui réutilise les fichiers.
  L'empreinte d'une famille avec chemin propre contient également le chemin, la taille et l'heure de modification du fichier source, et son setup
  reconstruit le tokenizer, de sorte qu'un fine-tune différent de même taille ne soit pas servi avec celui du précédent.
- **Inkling-2-Mini garde aussi `strata_parallel` dans son fingerprint**, car son setup place les experts avec de la place pour chaque slot.
- **Une instance active par modèle Strata par node.** Deux instances d'un même modèle exécuteraient le setup sur les mêmes fichiers.
- **Un lancement est refusé pendant que llamaMan télécharge encore ce modèle**, pour que le conteneur ne le télécharge pas une
  deuxième fois dans son volume.
- **Les shards pré-téléchargés court-circuitent la provenance du check de mise à jour.** Un fichier épinglé ne doit pas être « mis à jour » vers le `main` du dépôt.
- **Les modèles virtuels ne sont listés que là où ils peuvent tourner** (**Strata engine**, Settings → Node & limits plus un GPU NVIDIA ou ROCm) : dans `/api/models`,
  `/api/tags`, `/v1/models` et la résolution de noms. Les scans de mise à jour et le snapshot de modèles du cluster restent uniquement basés sur les fichiers. Les peers
  apprennent la disponibilité des moteurs depuis `snapshot.system.engines` (imbriqué sous `system`, donc les peers plus anciens l'ignorent).
- **L'étape de chargement** vient des 64 derniers Ko du log du conteneur : les en-têtes `=== Step N ===` du setup, la ligne de
  progression `\r` du téléchargement, et le « loading the model » du serveur. C'est best-effort : en cas d'échec, aucune ligne d'étape n'est affichée.
- **vLLM (#53)** serait un autre `Engine` : sa propre image, commande, port (`internal_port`), sémantique de health et
  champs de lancement. Les endroits qui supposent que les deux moteurs utilisent le port 8080 (les appelants de `resolve_llama_endpoint`)
  sont ceux à paramétrer alors.

## Non vérifié sans GPU

- Un vrai lancement Strata, le téléchargement de premier démarrage, la construction du pack, le chargement et le chat. Tout ce qui précède a été vérifié contre le
  source upstream et avec des tests unitaires qui mockent Docker ; aucun conteneur Strata n'a tourné.
- Le format de log exact d'un vrai premier démarrage. Le parseur d'étapes suit la sortie `step()` / `download()` de `setup.py`
  et les affichages de démarrage du serveur.
- Le comportement sans `memlock=-1`, et la RAM réellement utilisée sous `LOW_RAM=on` avec une limite de conteneur.
- Le bind mount imbriqué (`/data/models/<tag>` par-dessus un volume nommé dans `/data`) sur les versions de Docker utilisées. Docker
  supporte les mounts imbriqués, mais cela n'a pas été exécuté ici.

## Limitations connues

- AMD : l'image est choisie à la main (pas encore de détection de l'architecture gfx), rien ne vérifie avant le setup qu'elle correspond à la carte, et une run config créée par une image d'une autre variante sur un volume de données partagé n'est pas détectée.
- L'encodeur de vision (mmproj) est toujours téléchargé par Strata elle-même, dans le volume.
- La propre UI web de Strata (`/`, `/settings`, `/load`, `/unload`) est atteignable par le port de l'instance, mais llamaMan
  ne l'utilise ni ne la gère. Sa fonction d'idle-unload est inutilisée ; le sommeil de llamaMan stoppe le conteneur à la place.
- Changer un réglage enregistré dans le setup relance la passe de setup de Strata au démarrage suivant (les fichiers sont réutilisés).
- Un premier démarrage peut durer plus longtemps que le propre timeout d'un client HTTP (Open WebUI et autres). llamaMan continue d'attendre
  jusqu'à **Strata load timeout** (Settings → Node & limits), mais le client peut abandonner avant. Pré-téléchargez, ou lancez une fois depuis l'UI avant de l'exposer aux clients.
- Le catalogue (familles, tailles, révisions épinglées, noms de fichiers) est un miroir du `setup.py` de Strata. Une nouvelle
  famille ou taille upstream demande une modification correspondante dans `core/engines/strata.py`.

## Checklist de vérification manuelle (hôte NVIDIA)

Prérequis : un pilote NVIDIA 580+, un `docker run --gpus all` fonctionnel, 64 GB de RAM recommandés, et environ 150 GB de
disque libre.

1. **Build :** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Optionnellement
   ajoutez `--build-arg CUDA_ARCHITECTURES=<your arch>`. Ou, après l'étape 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** Il ne construit que pour les générations GPU de ce node.
2. **Activer :** activez **Strata engine** dans **Settings → Node & limits** (pas de redémarrage nécessaire).
   - `GET /api/engines` montre strata `available: true`, avec ses modèles (12 dans la liste intégrée).
   - Settings → Docker Images → *Manage Strata images* montre `strata:latest` comme **local**.
3. **Gating :** sur un node sans GPU NVIDIA ni ROCm (ou avec **GPU type** `intel` / `vulkan` (Settings → Node & limits)), les modèles Strata ne
   sont pas listés, et `POST /api/instances` pour `/strata/qwen-IQ2_XS` renvoie 400 avec la raison.
4. **Lancer depuis l'UI :** sélectionnez `strata/qwen-IQ2_XS`.
   - Les champs propres à llama.cpp sont masqués, la section Strata est affichée, et Max Concurrent est verrouillé à 1.
   - Définissez une limite mémoire de 32g et vérifiez que l'avertissement sous 64 GB apparaît ; retirez-la.
   - Lancez.
5. **Premier run (téléchargement conteneur) :**
   - La carte d'instance affiche *setting up → downloading NN% → preparing pack → loading*.
   - Le bouton Logs streame la sortie de setup de Strata.
   - La carte passe **healthy**, et `docker inspect` montre `Ulimits: memlock -1`, les variables d'environnement et le
     volume `/data`.
6. **Chat :**
   - Via le proxy Ollama : `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Via `/v1/chat/completions` sur `:42069`, et directement sur le port de l'instance.
   - Essayez aussi `model: "qwen3.8-flash-next-iq2_xs"`.
   - Envoyez deux requêtes à la fois : la seconde est mise en file (la carte montre 1/1 active · 1 queued).
7. **Sommeil idle et réveil :**
   - Réglez Idle Timeout à 1 min (l'avertissement de cold-start s'affiche). Après une minute l'instance est **sleeping** et son
     conteneur a disparu.
   - La requête suivante la réveille (des minutes) et reçoit une réponse.
   - Aucune passe de setup dans le log (pas de lignes `=== Step` ; `REINSTALL` absent de `docker inspect`).
8. **Changement de réglage :**
   - Changez le context à 65536 et redémarrez.
   - `docker inspect` montre `REINSTALL=1`, et le log montre une passe de setup sans téléchargement.
   - Au redémarrage suivant, `REINSTALL` est de nouveau absent.
9. **Chemin de pré-téléchargement :**
   - Choisissez un autre modèle (p. ex. `strata/qwen-Q2_0`) et cliquez *Pre-download with llamaMan*.
   - L'onglet Downloads montre le téléchargement de la révision épinglée.
   - Lancer pendant le téléchargement est refusé.
   - Une fois terminé, lancez : `docker inspect` montre `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`, et le
     log ne montre aucun téléchargement de shard (seulement la couche MTP et le pack).
10. **Stop / Remove :** stoppez l'instance. Le conteneur est supprimé, et Remove vide la carte.
11. **Redémarrer llamaMan avec une instance Strata en cours :**
    - Elle est rattachée à nouveau (restauration d'état), ou adoptée si l'état était perdu : supprimez-la de `state.json` et redémarrez.
    - La carte montre le badge Strata et `strata/qwen-IQ2_XS`.
    - Les requêtes fonctionnent toujours.
12. **Mode bare-metal :**
    - Faites tourner llamaMan avec `python app.py` (`LLAMAMAN_IN_DOCKER=false`) et répétez 4-6.
    - llamaMan atteint le port publié sur `LLAMA_HOST_ADDR`.
13. **Cluster :**
    - Ajoutez un peer qui ne peut pas faire tourner Strata (sans GPU NVIDIA ni ROCm). Les modèles Strata n'apparaissent
      pour le node capable que quand c'est le Target node.
    - Lancer sur le peer capable depuis l'UI de l'autre node fonctionne.
14. **llama.cpp inchangé :** lancez un modèle GGUF comme avant.
    - La ligne de commande (Args de `docker inspect`) correspond à celle d'avant la mise à niveau.
    - Les préréglages sauvegardés avant la mise à niveau se chargent et se lancent inchangés.
