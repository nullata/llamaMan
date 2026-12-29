# API REST

> **Remarque :** ceci est une traduction et peut être en retard sur la [version anglaise](../en/API.md), qui fait foi.

Tous les endpoints renvoient / acceptent du JSON. Les endpoints d'administration exigent un cookie de session (connexion navigateur) ou `Authorization: Bearer <key>`. Les endpoints de service de modèles exigent aussi une clé API quand `require_auth` est activé (par défaut) : `Authorization: Bearer <key>`, ou `x-api-key: <key>` comme l'envoient les clients Anthropic. Détails d'authentification : [Authentication](CONFIGURATION.md#authentication-detail).

## Sommaire

- [Authentification et clés](#auth--keys) · [Instances](#instances) · [Téléchargements, modèles, préréglages](#downloads-models-presets) · [Erreurs de modèles sur les routes d'inférence](#model-errors-on-inference-routes) · [Réglages, système, journal des requêtes](#settings-system-request-log) · [Compatibilité Ollama, OpenAI et Anthropic](#ollama--openai-compat)

<a id="auth--keys"></a>
## Authentification et clés

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/login` | Page de connexion / authentifier |
| `GET` / `POST` | `/setup` | Configuration au premier lancement |
| `GET` | `/logout` | Terminer la session |
| `GET` / `POST` | `/api/api-keys` | Lister / créer des clés API |
| `DELETE` | `/api/api-keys/<id>` | Révoquer |

**Liste des clés** (`GET /api/api-keys`) : pour chaque clé, `id`, `name`, `prefix`, `created_at` et `last_used_on`, la date UTC (`YYYY-MM-DD`) à laquelle la clé a été acceptée pour la dernière fois, où que ce soit (API des modèles, port d'une instance, API de gestion, endpoint MCP de la base de connaissances), ou `null` si elle n'a jamais servi. Elle est enregistrée au plus une fois par jour et par clé : c'est un jour, pas une heure. La clé elle-même et son hash ne sont jamais renvoyés.

## Instances

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Lister / lancer |
| `GET` / `DELETE` | `/api/instances/<id>` | Récupérer / stopper et supprimer |
| `POST` | `/api/instances/<id>/restart` | Redémarrer une instance arrêtée/endormie |
| `DELETE` | `/api/instances/<id>/remove` | Supprimer l'enregistrement d'une instance arrêtée |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Suivre / stream SSE des logs |
| `GET` | `/api/next-port` | Obtenir le prochain port disponible du pool |
| `POST` | `/api/preview-command` | Rendre la commande `llama-server ...` équivalente pour un corps de lancement (utilisée par l'outil « Copy llama.cpp command » de l'UI ; ne lance rien) |

**Corps de lancement** (`POST /api/instances`) : les champs du formulaire de lancement, sérialisés en JSON. Voir la [Référence des paramètres de lancement](LAUNCH-SETTINGS.md#launch-settings-reference) pour chaque champ et sa valeur par défaut ; les champs à valeur énumérée (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) n'acceptent que les valeurs listées là et prennent par défaut la valeur par défaut de la référence. Les champs numériques laissés à `null` ou omis utilisent la valeur par défaut de la référence ; les champs inconnus sont ignorés. Un lancement ou redémarrage refusé à cause de l'état actuel du node (port occupé, limite de modèles atteinte, une instance par modèle, démarrage déjà en cours) renvoie `409`.

Cas limites à retenir :

- `n_gpu_layers` : `-1` = **auto** (llama.cpp estime la VRAM), `-2` = **all** (forcer chaque couche), `0` = CPU uniquement (aucun GPU attaché au conteneur), N positif = exactement N couches.
- `n_cpu_moe_layers` : `0` (par défaut) omet les deux flags MoE. `-1` émet `--cpu-moe` (tous les experts routés sur CPU). N positif émet `--n-cpu-moe N` (les experts des N premières couches sur CPU). Inerte sur les modèles denses.
- `threads` : quand défini, applique `--threads N` à llama-server **et** définit le quota CPU du conteneur à N cœurs.
- `threads_batch` : null / omis → le flag n'est pas émis et llama-server se rabat sur `--threads`.
- `flash_attn` : les anciennes valeurs `true` / `false` des configs pré-tri-state sont repliées à la lecture (`true` → `"on"`, `false` → `"off"`), donc aucune migration de stockage n'est nécessaire.
- Les valeurs quantifiées de `cache_type_v` exigent `flash_attn: "on"` - `"auto"` n'est pas une garantie ; sinon llama-server refuse de démarrer.
- `spec_draft_model` est requis quand `spec_enabled: true` et que `spec_type` est autre chose que `"draft-mtp"` - une requête sans ce champ est rejetée avec 400.
- `spec_draft_n_min` / `_p_split` / `_p_min` : null / omis omet le flag. `0` est une valeur réelle distincte de null et est transmise telle quelle.

<a id="downloads-models-presets"></a>
## Téléchargements, modèles, préréglages

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Lister / démarrer |
| `GET` / `DELETE` | `/api/downloads/<id>` | Récupérer / annuler |
| `DELETE` | `/api/downloads/<id>/remove` | Supprimer une entrée terminée/échouée |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Suivre / stream SSE |
| `GET` | `/api/models` | Modèles découverts (inclut `repo_id` quand connu ; les modèles archivés sont marqués `archived` avec `restore_path`) |
| `POST` | `/api/models/delete` | Supprimer du disque (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Lire le nombre de couches depuis les métadonnées GGUF |
| `GET` | `/api/disk-space` | Espace libre/utilisé du volume de modèles |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Récupérer / sauvegarder / supprimer un préréglage (`GET /api/presets` liste tout) |
| `GET` | `/api/engines` | Les moteurs d'inférence de ce node : disponibilité (avec raison), capacités, champs de lancement, catalogue de modèles de Strata, les modèles recommandés de whisper.cpp (chacun avec son état de téléchargement sur ce nœud) et ses langues |
| `GET` | `/api/archive` | État de l'archive (`enabled`, `available`, `reason`, `free_bytes`) et travaux de déplacement |
| `POST` | `/api/archive` | Archiver un modèle : `{"path": "/models/..."}` (déplace tout son dossier). 409 quand en cours d'utilisation |
| `POST` | `/api/archive/restore` | Restaurer un modèle archivé : `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Annuler un déplacement en file/en cours (source conservée), ou supprimer un terminé |
| `POST` | `/api/engines/strata/download` | Pré-télécharger les shards d'un modèle Strata (`{"model": "strata/qwen-IQ2_XS"}`, `hf_token_id` / `speed_limit_mbps` optionnels) |
| `POST` | `/api/engines/whisper/download` | Télécharger l'un des modèles recommandés de whisper.cpp (`{"model": "ggml-base.bin"}`, `hf_token_id` / `speed_limit_mbps` facultatifs). 409 s'il est déjà téléchargé ou a un téléchargement inachevé |

Corps de téléchargement : `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. Un `filename` vide télécharge tout le dépôt.

Les instances et les préréglages acceptent un `engine` optionnel (`llamacpp` par défaut, ou `strata` ; déduit d'un chemin de modèle `/strata/...`) plus, pour Strata, `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (vide = auto, ou la couche où commence chaque GPU suivant, p. ex. `18` ou `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (secondes entières ; vide = valeur par défaut de Strata, `0` = désactivé), `strata_conv_cache_mib` (Mo ; vide = choix de Strata, `0` = désactivé), `strata_conv_cache_slots` (`1`-`64` ; vide = valeur par défaut de Strata, 4) et `strata_route_tail_skip` (`0` = désactivé, par défaut, ou `1`-`9` ; pas pour Qwen3.6-35B-A3B ni Inkling-2-Mini). Qwen3.6-35B-A3B accepte également `strata_parallel` (`1` à `8`, `1` par défaut) et Inkling-2-Mini de `1` à `64` ; toute autre famille Strata le refuse au-delà de `1`. Un lancement depuis un fichier `.strata` d'Inkling-2-Mini prend `strata` par défaut, et `llamacpp` est refusé pour lui. Qwen4-35B-A3B prend `strata_kv` (`int8`/`q4_0`/`k8v4`, `int8` par défaut), `strata_mtp` (`auto`/`on`/`off`, `auto` par défaut) et `strata_loop` (`off`/`on`, `off` par défaut) ; un lancement depuis son fichier `.strata` prend aussi `strata` par défaut. Son `thinking_override` prend `off`/`low`/`high`/`xhigh` ; un ancien `strata_effort` est lu comme tel. Ling-3.2-Air accepte `strata_thinking` (`off`/`on`, par défaut `off`), `strata_mtp` (`auto`/`on`/`off`, par défaut `auto`) et `strata_tier` (`auto`/`A`/`B`/`C`, par défaut `auto`). Chacun accepte aussi `""`, la valeur par défaut : aucun flag, le setup de l'image choisit (les valeurs par défaut indiquées sont celles de l'image). Les chemins de modèles Strata sont virtuels : `/strata/<family>-<SIZE>`, p. ex. `PUT /api/presets/strata/qwen-IQ2_XS`. Voir [Strata](STRATA.md).

Le moteur `whisper` (whisper.cpp) prend `whisper_cpu_only` (`true`/`false`), `whisper_threads` (un nombre entier ; `0`, la valeur par défaut, vaut la moitié des cœurs du nœud) et `whisper_language` (`auto`, la valeur par défaut, ou un code de langue que connaît whisper.cpp, comme `en`). Il n'a pas besoin de `ctx_size`, et `max_concurrent` vaut toujours `1`. Un fichier de modèle whisper.cpp (`ggml-*.bin`) passe par défaut sur `whisper`, et les autres moteurs le refusent. Voir [Parole en texte](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Erreurs de modèles sur les routes d'inférence

Lorsqu'un modèle ne peut pas être servi, les routes Ollama renvoient `{"error": "<message>"}` et les routes OpenAI renvoient `{"error": {"message": "<message>", "code": "<code>"}}`. Les routes Anthropic renvoient `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, le type suivant le statut : `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) et `timeout_error` (504).

| Statut | Code | Signification |
|---|---|---|
| `429` | `group_full` | D'autres nodes hébergent le groupe et la file d'au moins un peer est pleine. Réessayer peut fonctionner. |
| `503` | `group_unavailable` | D'autres nodes hébergent le groupe, mais aucun ne peut prendre la requête. Le message nomme chaque node et la raison. |
| `503` | `group_stopped` | Chaque membre du groupe sur ce node est arrêté |
| `503` | `model_stopping` | Le membre est en cours d'arrêt |
| `503` | `wake_failed` | Le modèle n'a pas pu être réveillé |
| `503` | `wake_timeout` | Le modèle n'est pas devenu healthy à temps |
| `503` | `model_limit` | **Max models loaded at once** (Settings → Node & limits) est atteint et rien ne peut être évincé |

Un modèle simplement inconnu renvoie `model '<name>' not found`, en `500` sur les routes Ollama, `503` sur les routes OpenAI et `404` (`not_found_error`) sur les routes Anthropic, sans code. Une requête transférée qui expire sur un peer renvoie `504`. Un modèle qui a été lancé ou qui était déjà en cours de chargement mais qui ne devient jamais prêt renvoie `500`, sans code, et la requête n'essaie pas un autre membre. Quand le modèle lui-même refuse une requête, par exemple un prompt plus long que son contexte, chaque route renvoie le statut et le message du modèle.

<a id="settings-system-request-log"></a>
## Réglages, système, journal des requêtes

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Récupérer / sauvegarder les réglages globaux. Les clés par node incluent `eager_wake_enabled` et `eager_wake_polls` ; voir [Réveil sous charge](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | Utilisation CPU, nombre de cœurs, utilisation RAM |
| `GET` | `/api/gpu-info` | VRAM et utilisation par GPU (natif ; se rabat sur l'exec conteneur). Un GPU absent de **GPUs instances may use** porte `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - toujours ouvert, aucune authentification requise |
| `GET` | `/api/request-log/conversations` | Conversations récentes avec métadonnées agrégées (`limit` en query, défaut 100, max 500) |
| `GET` | `/api/request-log/conversations/<id>` | Tous les tours enregistrés d'une conversation, du plus ancien au plus récent |
| `GET` | `/api/request-log/stats` | Métriques agrégées (tokens, tokens/s moyen/crête, TTFT, latence, erreurs, comptes streamés). `inst_id` + `window_hours` optionnels |

<a id="ollama--openai-compat"></a>
## Compatibilité Ollama, OpenAI et Anthropic

Ollama : `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate auto-démarrent).
OpenAI : `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat auto-démarre). Dans un cluster, `/v1/embeddings` est routé entre les nodes comme les autres routes d'inférence.
Anthropic : `/v1/messages` (auto-démarre) et `/v1/messages/count_tokens`, routés par `model` comme les routes OpenAI, y compris dans un cluster. La clé peut venir dans `x-api-key`. Les overrides d'échantillonnage ne fixent que `temperature`, `top_p` et `top_k` ; Thinking et les limites de tokens s'appliquent comme sur le port de l'instance. Les clients Anthropic suivent l'interrupteur d'éviction de l'API OpenAI.
`/v1/models` porte les champs d'OpenAI et ceux d'Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), donc les deux SDK lisent la même liste. `/v1/models/<id>` renvoie un modèle.
Rerank : `/v1/rerank` (aussi `/rerank`, `/v1/reranking`), routé par `model` comme `/v1/embeddings` et auto-démarré. L'instance doit lancer llama-server avec `--reranking` (par ex. Extra Args `--reranking`) ; sinon, l'erreur 501 de llama-server elle-même est renvoyée.
Decision models : `/v1/systemone` (auto-démarre) - voir [Modèles de décision](MODELS.md#decision-models).
Parole en texte : `/v1/audio/transcriptions` et `/v1/audio/translations` (`multipart/form-data`, démarrage automatique), routées par `model` comme les autres routes, aussi dans un cluster. `/v1/models` liste les modèles de parole ; l'API Ollama les laisse de côté. Un modèle du mauvais type pour la route renvoie `422`, et un envoi au-delà de la limite `413`. Voir [Parole en texte](WHISPER.md#api).
Base de connaissances : `/api/kb/*` (réservé aux admins) et le point de terminaison MCP `/mcp/knowledge` - voir [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Les endpoints node-à-node du cluster utilisent `X-Cluster-Secret` - voir [Clustering](CLUSTERING.md).
