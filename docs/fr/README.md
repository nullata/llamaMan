<p align="center">
  <img src="../llamaman-logo.svg" alt="llamaMan" width="720">
</p>

<h3 align="center">Un seul point d'accès pour tous vos modèles locaux.</h3>

<p align="center">
  Lance, endort, réveille et évince des conteneurs <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>, <a href="STRATA.md">Strata</a> et <a href="WHISPER.md">whisper.cpp</a> sur une machine ou un cluster entier,<br>derrière une seule API compatible Ollama, OpenAI et Anthropic, pilotée depuis une interface web.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <a href="#-démarrage-rapide"><b>Démarrage rapide</b></a> ·
  <a href="#-documentation"><b>Docs</b></a> ·
  <a href="https://hub.docker.com/r/nullata/llamaman"><b>Docker Hub</b></a> ·
  <a href="https://github.com/nullata/llamaMan/releases"><b>Versions</b></a>
</p>

<p align="center">
  <sub><a href="../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../de/README.md">Deutsch</a> · <b>Français</b> · <a href="../es/README.md">Español</a> · <a href="../pt-BR/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../bg/README.md">Български</a></sub>
</p>

<p align="center">
  <img src="../images/dashboard.png" alt="llamaMan dashboard" width="900">
</p>

> **Remarque :** ceci est une traduction et peut être en retard sur la [version anglaise](../../README.md), qui fait foi.

## 🦙 Présentation

llamaMan est un moteur d'orchestration pour serveurs d'inférence locaux. Il lance, endort, réveille et évince des conteneurs [llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](STRATA.md) et [whisper.cpp](WHISPER.md) sur une ou plusieurs machines, et les place tous derrière un unique endpoint compatible Ollama et OpenAI — piloté depuis une UI navigateur et une API REST. Une image Docker prête à l'emploi est publiée sur Docker Hub : **[nullata/llamaman](https://hub.docker.com/r/nullata/llamaman)**.

Il n'a ni code d'inférence ni dépendance GPU propres : les moteurs tournent en conteneurs frères via le socket Docker, donc mettre à jour llama.cpp revient à tirer une image `server` plus récente. Une requête pour un modèle qui ne tourne pas le démarre ou le réveille à la demande, et quand vous atteignez votre limite de modèles chargés simultanément, celui qui est inactif depuis le plus longtemps est évincé pour faire de la place. Avec le clustering activé, les nodes partagent leur état via une base de données commune et des heartbeats, et une requête pour un groupe de files va au membre éveillé le moins chargé, sur n'importe quel node — si sa file locale s'engorge, elle passe à un pair qui a de la capacité libre.

> La sémantique des flags llama-server fait foi du côté de llama.cpp : **[référence CLI du serveur](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)**.

## ✨ Fonctionnalités

<table>
<tr>
<td width="50%" valign="top">

**🎛️ Image GPU universelle**<br>
un seul parcours pour NVIDIA, AMD (ROCm), Intel Arc, CPU ; fabricant auto-détecté (Vulkan est opt-in via **GPU type** `vulkan` (Settings → Node & limits))

</td>
<td width="50%" valign="top">

**🔌 Proxy Ollama, OpenAI + Anthropic sur `:42069`**<br>
Open WebUI s'y branche directement ; les modèles s'auto-démarrent à la demande et sont évincés en LRU une fois **Max models loaded at once** (Settings → Node & limits) atteint

</td>
</tr>
<tr>
<td valign="top">

**📚 Bibliothèque de modèles + downloader**<br>
pulls HuggingFace avec plafonds de vitesse, reprise, auto-retry, détection de republication avec re-pull atomique

</td>
<td valign="top">

**🚀 Lancement en un clic + préréglages**<br>
chaque réglage llama.cpp (spec-decoding, MoE offload, quant KV, mmproj, entrée PDF…) est un champ UI de premier plan, avec des mises à jour live de préréglage pour les champs qui n'ont pas besoin d'un relancement

</td>
</tr>
<tr>
<td valign="top">

**📈 Surveillance d'instances**<br>
VRAM par GPU, CPU/RAM du conteneur, TTFT / débit / latence par instance

</td>
<td valign="top">

**🖼️ Entrée image, PDF & parole**<br>
modèles de vision avec `--mmproj` ; PDF rastérisés page par page ; [parole en texte](WHISPER.md) avec whisper.cpp, sur GPU ou CPU

</td>
</tr>
<tr>
<td valign="top">

**🌐 Clustering multi-nodes** <sub>opt-in</sub><br>
des nodes hétérogènes comme un seul cluster logique ; dashboard agrégé ; équilibrage de charge par file partagée

</td>
<td valign="top">

**🔐 Auth**<br>
comptes utilisateurs, clés API (jetons bearer), interrupteur d'auth par endpoint

</td>
</tr>
<tr>
<td valign="top">

**⚡ Moteur Strata** <sub>opt-in · NVIDIA ou AMD</sub><br>
lancez des instances [Strata](https://github.com/Niko1221/Strata) à côté de celles de llama.cpp

</td>
<td valign="top">

**🧠 Knowledge base + serveur MCP** <sub>opt-in · backend MariaDB</sub><br>
stockez des documents en topics, cherchez-les par le sens avec votre propre modèle d'embedding, et exposez le tout à n'importe quel client MCP — le tout en local

</td>
</tr>
</table>

## 📸 Captures d'écran

<table>
<tr>
<td width="50%"><img src="../images/models.png" alt="Models"><p align="center"><sub><b>Models</b>: bibliothèque, quantifications, capacités et téléchargements</sub></p></td>
<td width="50%"><img src="../images/launcher.png" alt="Launcher"><p align="center"><sub><b>Launcher</b>: choisir un modèle, régler chaque option de llama.cpp</sub></p></td>
</tr>
<tr>
<td><img src="../images/logging.png" alt="Logging"><p align="center"><sub><b>Logging</b>: débit, latence, tokens et conversations</sub></p></td>
<td><img src="../images/settings.png" alt="Settings"><p align="center"><sub><b>Settings</b>: matériel et limites par nœud, délais à l'échelle du cluster</sub></p></td>
</tr>
</table>

## 📋 Prérequis

- Docker avec accès à `/var/run/docker.sock`
- **Un** de :
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) pour les GPUs NVIDIA
  - Une configuration [compatible ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) pour les GPUs AMD
  - Intel Arc avec accès `/dev/dri`
  - CPU uniquement

## 🚀 Démarrage rapide

Éditez d'abord `docker-compose.yml` :

- Définissez `HOST_MODELS_DIR` / `HOST_LOGS_DIR` aux **vrais chemins hôtes** qui soutiennent vos montages de volumes (llamaMan les passe au démon Docker en spawnant les conteneurs frères).
- `LLAMAMAN_NODE_NAME` (`srv1` dans le compose d'exemple ; il n'y a **aucun défaut intégré** - l'appli refuse de démarrer sans lui) est **requis pour toute installation** - c'est la clé de partition de l'état stocké de ce déploiement. Choisissez une fois, gardez (le changer plus tard rend orphelin l'état stocké).

Démarrez :

```bash
docker compose up --build
```

llamaMan détecte le GPU et choisit l'image llama.cpp correspondante (CUDA, ROCm, SYCL ou CPU). Pour imposer une autre image, ou utiliser Vulkan, réglez-la dans **Settings → Docker Images** et **Settings → Node & limits**, sans modifier le compose.

Pour la surveillance native de la VRAM NVIDIA, décommentez aussi `deploy.resources.reservations` dans `docker-compose.yml`.

- **UI de gestion** : <http://localhost:5000> (créez l'admin sur `/setup`)
- **API compatible Ollama** : <http://localhost:42069>
- **Ports d'instances llama-server** : 8000-8020 (avec le compose d'exemple, les instances derrière le proxy de llamaMan sont joignables sur les ports hôte 18000-18020)

> **Note de sécurité :** le `/var/run/docker.sock` monté donne au conteneur le contrôle total de Docker sur l'hôte. Les implications standards d'un accès au socket Docker s'appliquent.

En bare-metal (dev, WSL) ? Voir [Exécution en bare-metal](CONFIGURATION.md#running-bare-metal).

## 🧩 Configuration compose minimale

Trois variables sont obligatoires ; tout le reste a une valeur par défaut ou se règle dans l'application :

| Variable | Description |
|---|---|
| `LLAMAMAN_NODE_NAME` | Nom unique et stable de ce déploiement : choisissez-le une fois et gardez-le |
| `HOST_MODELS_DIR` / `HOST_LOGS_DIR` | Chemins réels sur l'hôte derrière les volumes des modèles et des logs (le démon Docker les monte dans les conteneurs llama-server) |

Facultatif : `DATABASE_URL` (MariaDB au lieu de fichiers JSON), `SECRET_KEY`, et `CLUSTER_ENABLED` / `CLUSTER_SECRET` / `CLUSTER_ADVERTISE_URL` pour le clustering. Le réseau Docker et le volume d'archive sont détectés depuis le conteneur.

La limite de modèles, les timeouts, le type et les périphériques GPU, les images par défaut et les options Strata sont désormais dans **Settings → Node & limits** et **Settings → Docker Images**. Leurs anciennes variables d'environnement s'appliquent tant qu'aucune valeur n'est enregistrée dans Settings, mais sont dépréciées : l'interface et le log de démarrage listent celles encore utilisées. Référence complète : [Variables d'environnement](CONFIGURATION.md#environment-variables).

## 🏁 Votre premier modèle

1. **Obtenez un modèle.** Déposez un `.gguf` dans votre répertoire de modèles, ou ouvrez l'UI, choisissez un dépôt HuggingFace sous **Models → Download**, et laissez llamaMan le tirer.
2. **Lancez-le.** Cliquez sur **Launch** dans le tableau de bord, choisissez le modèle dans la bibliothèque et lancez-le. llamaMan lance un conteneur llama-server et l'instance apparaît avec un badge de statut. Les défauts (4096 ctx, GPU layers auto) conviennent à la plupart des modèles ; **Save Preset** retient vos réglages. Chaque champ de lancement est documenté dans [Launch settings](LAUNCH-SETTINGS.md).
3. **Créez une clé API.** Sous **API Keys**, créez-en une (`llm-xxxxxxxxxx`). Les endpoints de modèles exigent un jeton bearer par défaut.
4. **Pointez votre client dessus.** N'importe quel client OpenAI, Ollama ou Anthropic fonctionne contre `:42069` (le SDK Anthropic envoie vers `/v1/messages`). Pour Open WebUI :

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Open WebUI liste vos modèles via `/api/tags` (par racine de nom de fichier GGUF sauf si vous définissez un **Display Name**) ; en choisir un l'auto-démarre, attend qu'il soit healthy, puis relaie les requêtes. Définissez un **Display Name** par modèle pour afficher un nom convivial au lieu du nom de fichier quant brut.

> **Avertissement plafond :** La limite de modèles vaut 1 par défaut (**Settings → Node & limits**). Avec un plafond défini, la connexion Ollama évince le modèle LRU quand elle est pleine, mais la connexion OpenAI (`OPENAI_API_BASE_URLS`), comme un client Anthropic, renvoie **503** par défaut - choisissez un des deux chemins ou augmentez le plafond. Règles : [Éviction de modèles](MODELS.md#model-eviction).

Si quelque chose tourne mal, [Dépannage](#-dépannage) ci-dessous couvre les échecs de premier lancement courants.

## 🔐 Authentification

Deux types d'identifiants :

- **Cookies de session** pour l'UI (créés via `/setup` au premier lancement)
- **Clés API** pour les clients externes (`Authorization: Bearer llm-xxxxxxxxxx`), gérées sous **API Keys** dans l'UI

L'interrupteur **"Require authentication for all endpoints"** (activé par défaut) contrôle si les endpoints de service de modèles exigent un jeton bearer. Détails : [Authentication](CONFIGURATION.md#authentication-detail).

## 🏗️ Architecture

llamaMan est une petite appli Python qui ne touche jamais le code llama.cpp directement. Elle lance chaque `llama-server` comme un conteneur frère via le socket Docker, surveille la flotte, et distribue une porte d'entrée OpenAI/Ollama.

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

La vue mono-node (par défaut) n'est que la moitié haute - un conteneur llamaman, N frères `llama-server` sur le démon Docker local, pas de peers cluster, des fichiers JSON à la place de la DB partagée. Le clustering est opt-in et additif.

Le fonctionnement en profondeur - flux de requêtes, dispatch conscient des files, comportement en cas de panne, compromis de conception : [Architecture](ARCHITECTURE.md).

## 📖 Documentation

| Guide | Ce qu'il contient |
|---|---|
| [Launch settings](LAUNCH-SETTINGS.md) | Chaque champ du formulaire de lancement et son flag llama-server : ctx, cache KV, GPU layers, MoE offload, spec decoding, sampling overrides, concurrence & file d'attente, mises à jour live de préréglage, [Image & PDF input](LAUNCH-SETTINGS.md#image--pdf-input), [Anti-Loop](LAUNCH-SETTINGS.md#anti-loop), proxy par instance, idle timeout |
| [Models](MODELS.md) | Display names, mises à jour de modèles, [Modèles de décision](MODELS.md#decision-models) (`/v1/systemone`), [Éviction de modèles](MODELS.md#model-eviction), réglages de téléchargement, gestion des images Docker, archive de modèles, backup & restore, nettoyage |
| [Configuration & storage](CONFIGURATION.md) | Installations bare-metal, détails d'auth, stats GPU, enregistrement des requêtes, backends JSON vs MariaDB, [survivre à une panne DB](CONFIGURATION.md#surviving-a-database-outage-local-mirror), et la référence complète des [Variables d'environnement](CONFIGURATION.md#environment-variables) |
| [Clustering](CLUSTERING.md) | Setup multi-nodes : DB partagée, heartbeats, équilibrage de charge par file partagée, réveil sous charge, erreurs de routage |
| [Knowledge Base & MCP](KNOWLEDGE-BASE.md) | Topics, embeddings, endpoint MCP, modes d'accès |
| [Strata](STRATA.md) | Le second moteur d'inférence : setup, catalogue, limites, notes de conception |
| [Parole en texte](WHISPER.md) | whisper.cpp : modèles, réglages de lancement, images, `/v1/audio/transcriptions` et `/v1/audio/translations`, le journal des requêtes |
| [REST API](API.md) | Endpoints cœur : instances, téléchargements, préréglages, réglages, request log, particularités du corps de lancement |
| [Troubleshooting](TROUBLESHOOTING.md) | Le tableau complet symptôme → correctif |

## 🩺 Dépannage

| Symptôme | Correctif |
|---|---|
| Instance bloquée sur **starting** | Consultez les logs via le bouton Logs. Courants : OOM, faute de frappe dans le chemin du modèle, GGUF corrompu, image non tirée |
| _"Docker image not found"_ | Tirez l'image correspondante : `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (ou `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ au lancement | Vérifiez que `/var/run/docker.sock` est monté (par défaut dans `docker-compose.yml`) |
| Pas de GPU / erreur CUDA | Vérifiez que le NVIDIA Container Toolkit est installé et que `docker run --gpus all` fonctionne sur l'hôte |
| Stats GPU indisponibles | NVIDIA : décommentez le bloc `deploy.resources.reservations`. AMD/Intel : vérifiez que `/sys/class/drm:ro` est monté. Intel Arc affiche la VRAM en n/a : passez aussi `/dev/dri` au conteneur llamaMan comme périphérique (`devices:`, pas comme volume) et ajoutez la capability `PERFMON` pour les cartes de la série A ou les noyaux antérieurs à 6.18 |
| Modèle absent d'OpenWebUI | Vérifiez que `OLLAMA_BASE_URL=http://llamaman:42069`. Vérifiez que `/api/tags` renvoie des modèles |
| OpenWebUI reçoit 401 | `require_auth` est activé (défaut). Créez une clé API et définissez `OPENAI_API_KEYS` dans OpenWebUI |
| Un client OpenAI ou Anthropic reçoit 503 quand les modèles sont pleins | Plafond **Max models loaded at once** (Settings → Node & limits) atteint et les API OpenAI et Anthropic ne peuvent pas évincer par défaut. Augmentez le plafond ou activez les interrupteurs d'éviction : [Éviction de modèles](MODELS.md#model-eviction) |
| Conflit de port | Le formulaire suggère automatiquement un port libre ; ajustez si besoin |

Tableau complet : [Troubleshooting](TROUBLESHOOTING.md).

## 🙏 Crédits

Ce travail n'aurait pas été possible sans [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) et [Strata](https://github.com/Niko1221/Strata).

## 📄 Licence

llamaMan est sous [Elastic License 2.0](../../LICENSE). Vous pouvez utiliser, copier, distribuer et modifier le logiciel, sous réserve de :

- Ne pas fournir le logiciel à des tiers en tant que service hébergé / managé où le service donne aux utilisateurs l'accès à un ensemble substantiel de ses fonctionnalités.
- Ne pas supprimer ou obscurcir les mentions de licence, de droit d'auteur ou autres avis du concédant.

### Licences tierces

- **[Font Awesome Free 7.1.0](https://fontawesome.com/)** par Fonticons, Inc. - icônes (CC BY 4.0), polices (SIL OFL 1.1), et code (MIT). Le texte complet de la licence est livré dans [`static/fontawesome-free-7.1.0-web/LICENSE.txt`](../../static/fontawesome-free-7.1.0-web/LICENSE.txt).
