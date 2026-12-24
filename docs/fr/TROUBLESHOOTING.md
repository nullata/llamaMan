# Dépannage

> **Remarque :** ceci est une traduction et peut être en retard sur la [version anglaise](../en/TROUBLESHOOTING.md), qui fait foi.

Le tableau complet symptôme → correctif. Le [README](../../README.md#troubleshooting) garde les neuf lignes les plus courantes au premier lancement ; tout le reste est ici.

| Symptôme | Correctif |
|---|---|
| Instance bloquée en **starting** | Consultez les logs via le bouton Logs. Causes fréquentes : OOM, faute de frappe dans le chemin du modèle, GGUF corrompu, image non téléchargée |
| **starting** avec un log vide juste après le lancement | L'image Docker du modèle est encore en téléchargement ; le log se remplit dès que le conteneur démarre. **Stop** annule le lancement |
| Les requêtes d'embeddings ou de rerank reçoivent 429 ou 504 | **Max Concurrent** de l'instance les limite comme les requêtes de chat. Augmentez-le ou **Max Queue Depth**, ou mettez-le à `0` |
| _« Docker image not found »_ | Téléchargez l'image correspondante : `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (ou `server-rocm` / `server-sycl` / `server`) |
| _« Docker API error »_ au lancement | Vérifiez que `/var/run/docker.sock` est monté (par défaut dans `docker-compose.yml`) |
| Pas de GPU / erreur CUDA | Vérifiez que le NVIDIA Container Toolkit est installé et que `docker run --gpus all` fonctionne sur l'hôte |
| Pas de GPU / erreur ROCm | Vérifiez que `/dev/kfd` et `/dev/dri` existent et que votre utilisateur est dans `video`/`render` |
| Pas de GPU / erreur Intel Arc | Vérifiez que `/dev/dri` est accessible et que votre utilisateur est dans `video`/`render` |
| L'image Vulkan échoue avec _« Unable to find group render »_ | Définissez **GPU type** `vulkan` (Settings → Node & limits) pour que llamaMan attache les GIDs render/video de l'hôte numériquement (le group_add par nom échoue sur les images dont /etc/group ne contient pas d'entrée `render`) |
| Statistiques GPU indisponibles | NVIDIA : décommentez le bloc `deploy.resources.reservations`. AMD/Intel : vérifiez que `/sys/class/drm:ro` est monté. Intel Arc affiche la VRAM en n/a : passez aussi `/dev/dri` au conteneur llamaMan comme périphérique (`devices:`, pas comme volume) et ajoutez la capability `PERFMON` pour les cartes de la série A ou les noyaux antérieurs à 6.18 |
| Mauvais fabricant de GPU détecté | Définissez **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) pour forcer |
| Instance bloquée en **starting** en mode bare-metal | Le conteneur est healthy mais llamaman ne l'atteint pas. Définissez `LLAMAMAN_IN_DOCKER=false`/`true` explicitement si l'auto-détection est erronée pour votre environnement |
| Strata : _« Docker image 'strata:latest' not found »_ | Téléchargez ou construisez une image Strata dans Settings → Docker Images (ou `docker build -t strata .` dans un clone du dépôt Strata). Voir [Strata](STRATA.md) |
| Modèles Strata non listés | Définissez **Strata engine** (Settings → Node & limits) ; le node doit être NVIDIA ou AMD en mode ROCm (**GPU type** `cuda` / **GPU type** `rocm` si la détection échoue ; **GPU type** `vulkan` est refusé). `GET /api/engines` affiche la raison |
| L'option de moteur **Strata** est grisée | Un modèle que Strata ne peut pas exécuter est sélectionné dans la bibliothèque. Strata n'exécute que ses propres fichiers de modèle (y compris les fichiers `.strata` et GGUF d'Inkling-2-Mini), leurs copies renommées et les fine-tunes de Qwen3.6-35B-A3B (voir [Strata](STRATA.md#qwen36-35b-a3b-et-fine-tunes)). Cliquez à nouveau sur le modèle sélectionné pour le désélectionner, puis choisissez Strata et ouvrez sa liste **Models** pour en télécharger un |
| Instance Strata bloquée en **starting** | Normal pendant plusieurs minutes au premier lancement (téléchargement + pack). La carte affiche l'étape ; le log montre le setup de Strata. « setup failed » signifie que son setup s'est arrêté - lisez la ligne `[X]` du log |
| La carte Strata indique _"this Strata image can't run ... yet: update it"_ | Le moteur de l'image n'a pas cette famille de modèles. Récupérez ou construisez une image Strata plus récente dans Settings → Docker Images |
| Log Strata : _"... is not the published file (SHA-256 ..."_ sur un modèle Coder | Strata 0.2.17 a épinglé un nouveau shard 1 IQ1_M pour le Coder. L'ancien fichier fonctionne mais sert les anciens poids. Pour le nouveau build, supprimez le dossier du modèle sous `MODELS_DIR/strata/`, téléchargez-le à nouveau dans llamaMan et relancez |
| Le modal de statistiques est vide | Activez **Settings → App Settings → Request recording** (voir [Enregistrement des requêtes et statistiques](CONFIGURATION.md#request-recording--stats)) |
| Le lancement échoue avec une erreur GPU/CDI sur un hôte sans passthrough GPU | Mettez **GPU Layers** à `0` pour du CPU-only sans périphérique GPU attaché, ou corrigez le runtime GPU |
| Conflit de port | Le formulaire suggère automatiquement un port libre ; ajustez si besoin |
| Modèle absent d'OpenWebUI | Vérifiez `OLLAMA_BASE_URL=http://llamaman:42069`. Vérifiez que `/api/tags` renvoie des modèles |
| OpenWebUI reçoit 401 | `require_auth` est activé (par défaut). Créez une clé API et définissez `OPENAI_API_KEYS` dans OpenWebUI |
| Le client OpenAI ou Anthropic reçoit 503 quand les modèles sont pleins | Le plafond **Max models loaded at once** (Settings → Node & limits) est atteint et les API OpenAI et Anthropic ne peuvent pas évincer par défaut. Relevez le plafond ou activez les interrupteurs d'éviction : [Éviction de modèles](MODELS.md#model-eviction) |
| Conteneurs non nettoyés après un stop | llamaMan supprime les conteneurs au stop. Orphelins après un crash : `docker ps --filter name=llamaman-`, ou redémarrez llamaMan (l'adoption des orphelins s'exécute au démarrage) |
| Le client (Hermes / OpenWebUI / etc.) rapporte la fenêtre de contexte entraînée au lieu du plafond du préréglage | Passez à la 1.1.2+. `/api/ps` inclut désormais `context_length` défini au ctx runtime avec lequel l'instance a été lancée, et `model_info["<arch>.context_length"]` de `/api/show` est surchargé avec le plafond effectif |
| Un client qui interroge un nom de queue-group obtient son propre ctx par défaut (p. ex. 128k) au lieu du ctx réel du déploiement | `/api/show` et `/v1/models` répondent désormais pour un queue-group sur n'importe quel node en cluster — même sans membre local — en utilisant le ctx runtime du peer depuis l'état partagé. Les groupes multi-membres rapportent le minimum sur les membres actifs afin que la valeur annoncée soit sûre pour toute cible de dispatch. Voir [Clustering](CLUSTERING.md) |
| Une requête de groupe de files renvoie `group_full` ou `group_unavailable` | Aucun node n'a pu la prendre, et le message nomme chaque node et la raison. `group_full` peut réussir en réessayant. Sinon, vérifiez les nodes nommés : [Quand un groupe ne peut pas être servi](CLUSTERING.md#when-a-group-cant-be-served) |
| Nom de groupe de files absent de `/api/tags` et `/v1/models` | Les membres arrêtés et ceux sur des nodes hors ligne ou en lecture seule ne sont pas listés. Vérifiez que le membre tourne, ainsi que `CLUSTER_ADVERTISE_URL` sur son node : [Groupes de files d'attente](CLUSTERING.md#queue-groups) |
| Un membre endormi d'un groupe de files démarre sans qu'aucune requête ne l'atteigne | Comportement attendu quand son groupe reste saturé : [Réveil sous charge](CLUSTERING.md#waking-under-load). Mettez `eager_wake_enabled` à `false` sur ce node pour le désactiver |
| _"unknown engine 'X' (this node's version is too old)"_ au démarrage, au réveil ou au redémarrage | Les réglages du modèle nomment un moteur que le llamaMan de ce nœud n'a pas, enregistrés par un nœud d'une version plus récente. Mettez ce nœud à jour, ou lancez le modèle sur un nœud qui a ce moteur |
