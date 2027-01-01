## [2.7.2] - 2027-01-01

### Added
- **A toggle per field in Proxy-Side Sampling Overrides.** Each field has its own toggle under the main one, and only the fields switched on replace the client's values; the client's own values pass through for the rest. Before, the overrides always replaced all five. A field switched off keeps its value, dimmed and locked. #233
- **Min P and Frequency Penalty** in the sampling overrides: Min P from 0 to 1 (default 0.05), Frequency Penalty from -2 to 2 (default 0). Both llama.cpp and Strata read them. #233
- **`proxy_sampling_fields`** in the preset and launch API lists the fields switched on, for example `["temperature", "min_p"]`, next to `proxy_sampling_min_p` and `proxy_sampling_frequency_penalty`. #233
- **Docs:** the Launch settings page covers the field toggles and the two new fields, in every language. #233

### Changed
- `/v1/messages` gets only the fields switched on among Temperature, Top K and Top P. #233

### Fixed
- **A container picked up at startup takes its Repeat Penalty from the preset**, like the other sampling fields. It used to keep the value from when the container started. #233

### Notes
- No migration. Presets and instances saved before this have Temperature, Top K, Top P, Presence Penalty and Repeat Penalty switched on, and Min P and Frequency Penalty off, so they behave as before. New presets start the same way.
- In a cluster with mixed versions, nodes on 2.7.1 ignore the field toggles and apply all five fields, as before.
- On Strata, NemoChonk and Ling-3.2-Air refuse Presence and Frequency Penalty other than 0 and Repeat Penalty other than 1, and Ling-3.2-Air also refuses Min P above 0. Leave those fields off for them.


## [2.7.1] - 2026-12-30

### Added
- **Strata: Muse-Glimmer 1.5 30B.** Meta's dense model, which also reads pictures, on an engine of its own (`strata-glimmer`). llamaMan offers all 41 builds the image lists, from ISTA-DASLab, Unsloth, Meta and Kujirachan's CHiPS repos: about 14 to 59 GB each with the DFlash-2 drafter and the picture reader. Context up to 1M tokens, Requests at Once 1 to 64, Thinking from low to xhigh. #231
- **Strata: NemoChonk-Nano-95B-A7B** (Mistral 5 Nano), which also reads pictures, on an engine of its own (`strata-nemochonk`). 9 builds: Strata's Ultra and Compact, Kujirachan's CHiPS versions of them, and ISTA-DASLab's GSQ-RCO GGUFs, 31.0 to 53.6 GB. A CHiPS build is saved under its own name, so it never replaces the official one. Context up to 1M tokens, one request at a time. #231
- **Strata: DeepSeek-V4.1-Flash-1214**, which also reads pictures, on an engine of its own (`strata-dsv41`). 3 builds: GSQ-RCO IQ1_S, IQ1_M and IQ2_XXS. A list next to the Download button picks the Engram format: IQ4_NL (about 111 GB, the default; 223.5 to 258.4 GB in all) or MXFP8 (about 203 GB; 315.9 to 350.9 GB in all). The download API takes it as `engram`. Context up to 1M tokens, up to 8 requests at once. #231
- **Strata: Hy4.1-Flash.** Its 11 GGUF builds from ISTA-DASLab, AngelSlim and Xylolabs, 93.6 to 197.1 GB, with the DFly2.1 drafter and the picture reader. Context up to 1M tokens, and images work. #231
- **Strata: 23 more Qwen4-35B-A3B GGUF builds** from ISTA-DASLab, SC117, Abiray, ukisai and AtomicChat, 23.1 to 60.0 GB. A download takes the build's first file from its own repo and its word table from Unsloth's. All 30 of Qwen4's GGUF builds are now offered. #231
- **One download, several repos.** A Strata build whose files live in different repos is fetched in one job, each file from its own repo, into the family's folder. A second build of the same family keeps the shared files already there. #231
- **Docs:** the Strata guide has new sections for Muse-Glimmer, NemoChonk and DeepSeek-V4.1-Flash, and covers Hy4.1-Flash and the new Qwen4 builds, in every language. #231

### Changed
- **Hy4-Flash's `.strata` builds (SQ-64, SQ-96, SQ-128) are listed only once downloaded.** Strata 0.2.44 and later treat them as legacy: setup still runs them, but they're no longer offered for download. With an older image they're offered as before. #231
- **"MTP Drafting" is now "Drafting"** on the launch form, since it also sets the new families' drafters. #231
- The startup warnings about Strata families llamaMan doesn't support, Qwen4 builds left out and the dropped Hy4-Flash family are gone. #231

### Fixed
- **Ctrl+K in an open dialog goes to that dialog's search box.** With the Strata models list open, it jumped to the dashboard's search behind it. A dialog without a search box now keeps the focus where it is. #231

### Notes
- No migration. Saved downloads gain two optional fields (`extra_sources`, `filename_path`); older versions ignore them.
- The new families need a Strata image of 0.2.44 or later.
- Hy4.1-Flash's AngelSlim and Xylolabs builds, and Qwen4's builds from other repos, each keep their own copy of a file other builds also have: Hy4.1's second part (35.6 to 63.4 GB) and Qwen4's word table (11.5 to 21.8 GB). Setup reads only a build's own files.


## [2.7.0] - 2026-12-29

### Added
- **Speech to text with whisper.cpp.** A new engine: pick **whisper.cpp** as the **Inference Engine** and launch a whisper model like any other. Each instance runs whisper-server in its own container, on the node's image: CUDA, Vulkan (AMD), Intel, or the CPU image. **CPU Only** runs it on the CPU on a node with a GPU, with no GPU attached. #230
- **Whisper models to download.** The launch form's **Models** button lists whisper.cpp models from tiny to large-v3-turbo, quantized ones included, and downloads them. Any whisper `ggml-*.bin` file in the models folder works too, and the library lists it as **Speech to text**. #230
- **`POST /v1/audio/transcriptions` and `POST /v1/audio/translations`** on the model API take OpenAI's multipart upload and answer in `json`, `text`, `srt`, `vtt` or `verbose_json`. The first request starts the model. Requests queue, share queues and go to other nodes the way text requests do. A translation gives English text. #230
- **Largest audio upload** in **Settings → Node & limits**, 25 MB by default. A larger upload gets a 413. #230
- **Transcriptions in the request log:** the transcript, and the file's name, size and `sha256`. The audio itself is never stored, and never written to disk: llamaMan reads the upload in memory, and whisper.cpp's temp folder is in memory. #230
- **Docs:** a Speech to text page, in every language. #230

### Changed
- **A model file answers to its file name too**, such as `ggml-base.bin` or `model.gguf`, as well as to its name without the extension. #230
- Speech models are listed in `/v1/models` and left out of the Ollama API. The text routes refuse them with a 422, and the audio routes refuse text models the same way. #230

### Notes
- No storage-format or migration changes.
- In a cluster, send audio to a node on 2.7.0. Nodes on 2.6.1.8 have no audio routes, and list another node's whisper model under its file name, which 2.7.0 now accepts.


## [2.6.1.8] - 2026-12-26

### Changed
- **"Clear all logs" is now one click on the logging page.** The button moved from under the conversation list to the right end of the filters row, after the model and date filters. Reaching it no longer means scrolling past up to 200 rows. Its label dropped the word "recorded". Same confirmation, same effect. #225

### Notes
- No storage-format or migration changes.


## [2.6.1.7] - 2026-12-26

### Changed
- **A model only some engines run is sent only to nodes that have one.** In a cluster, a `.strata` model now skips nodes where Strata is off or can't run, instead of being sent there and failing. A model folder that only one engine claims will do the same once vLLM or Speaches are added. GGUF models route as before. When no node has the engine, the request is tried as before, so the node's own error says why. #223

### Notes
- No storage-format or migration changes.
- Nodes already tell their peers which engines they have, so a cluster with mixed versions works. Older nodes route as before.


## [2.6.1.6] - 2026-12-26

### Changed
- **The early-wake memory check asks the model's engine what the model needs.** Before waking a sleeping model early, llamaMan checks that it fits in free GPU memory. A model folder used to count as about 4 KB, so it always fit. It now counts its weight files, and counts them once even when a repo ships them twice. llama.cpp and Strata models are checked exactly as before. #220

### Notes
- No storage-format or migration changes.


## [2.6.1.5] - 2026-12-25

### Changed
- **Whole-repo downloads are checked before they start.** A repo that can't be listed is refused with "Could not list files in <repo>", and one that won't fit on the disk with "not enough free space … need X GB, Y GB free". Files already on disk count only for the part still to fetch. #217
- **A whole-repo download fetches one commit.** It's pinned to the commit the repo was at when it started, so Resume, Retry and an app restart fetch the same files even if the repo changes meanwhile. #217
- **A whole-repo download that fails for good deletes its files.** With automatic retry off (the default), or once its retries are used up, it deletes what it fetched and any folders it left empty. Files it didn't write, and files another download owns, stay. Retry starts over. #217
- **A finished whole-repo download leaves a note.** `.llamaman-download.json` in its folder lists the repo, the commit, its files and when it finished. #217
- **Restoring a model folder goes through the same checks.** #217
- **Engines can pick which of a repo's files to fetch.** The download API takes an optional engine for whole-repo downloads, and the download keeps to that engine's files through resume, retry and restarts. llama.cpp and Strata fetch every file, so nothing changes yet. #217

### Notes
- No migration. Saved downloads gain two optional fields; older versions ignore them.
- Single-file downloads are unchanged.
- In a cluster, a download follows the version of the node it runs on.


## [2.6.1.4] - 2026-12-25

### Changed
- **Only whole, finished model folders are listed.** A model folder isn't listed while its whole-repo download is unfinished, paused or failed, while a weight file named in its index is missing, or while Hugging Face's downloader still has `.incomplete` files in it. A model's subfolders (`text_encoder/`, `tokenizer/`), a `config.json` beside GGUF files, a `config.json` in the models folder itself and Strata's own folders no longer show up as models. #216
- **Restore follows the same rules.** Restoring a model list fetches a half-downloaded folder again. A folder that's still downloading is reported as queued under that download, and no second download starts. #216
- **Engines say which model folders they run and what they hold** (text, speech-to-text or text-to-speech). The library shows it, and the engine dropdown offers only those engines. llama.cpp and Strata claim no folders, so this shows up once vLLM or Speaches are added. #216

### Notes
- No storage-format or migration changes.
- In a cluster with mixed versions, nodes older than 2.6.1.4 still list subfolders and half-finished folder downloads from their own disks.


## [2.6.1.3] - 2026-12-25

### Changed
- **The UI takes its engine choices from the engines themselves.** The Inference Engine dropdown lists the engines the target node has, instead of two fixed entries. Engine names, badges and server labels, the launch form's fields and the Docker Images tab all follow each engine's own description, so a new engine shows up without UI changes. llama.cpp and Strata look and work as before. #215

### Notes
- No storage-format or migration changes.


## [2.6.1.2] - 2026-12-24

### Changed
- **A model set to an engine this node doesn't have is refused instead of run on llama.cpp.** Model settings are shared through the database, so a node on a newer version can save one for an engine this version lacks. Starting, waking or restarting that model now fails with "unknown engine 'X' (this node's version is too old)". Before, it ran on llama.cpp without saying so. In a cluster, a model API request that another node forwarded here is tried on a different node. Troubleshooting explains the error. #214

### Fixed
- **Folder models keep their full name.** In the cluster library, and when the model API looked a model up by name, a model folder's name was cut at its last dot, so `Qwen2.5-7B-Instruct` became `qwen2`. Now only a model file's own `.gguf` or `.strata` is dropped. #214

### Notes
- No storage-format or migration changes.
- In a cluster with mixed versions, the cluster library can list a folder model with a dot in its name twice: under the short name from older nodes and the full name from newer ones. This lasts until every node is on 2.6.1.2. No engine runs folder models yet, so routing isn't affected.
- Nodes now tell their peers that they refuse unknown engines. Nothing uses this yet.


## [2.6.1.1] - 2026-12-24

### Added
- **The release notes can page back through history.** The row at the bottom of the release notes window gained **Previous: vX** and **Newer: vX** links, so you can walk from the current release to every earlier one and back. The links follow the order of the notes themselves, so no version numbers are guessed. At the oldest release in the file, the link becomes **Earlier on GitHub**. Browsing doesn't affect the popup: it still shows once per user per version, and only for the running version. #213

### Notes
- No storage-format or migration changes.


## [2.6.1] - 2026-12-24

### Added
- **API keys show when they were last used.** Settings → API keys has a new **Last used** column: Today, Yesterday, "5 days ago" or Never, with the date on hover. A key counts as used wherever it's accepted: the model API, an instance's own port, the management API and the knowledge base MCP endpoint. A wrong key isn't counted. It shows the day, not the time: each key's date is saved at most once a day. #212
- `GET /api/api-keys` returns each key's `last_used_on` (a UTC date, `YYYY-MM-DD`), or `null` if it was never used. #212

### Notes
- On MariaDB, migration 5 adds a `last_used_on` column to the `api_keys` table. It runs by itself at startup. JSON storage needs no change.
- Keys show Never until their first use after the upgrade.
- In a cluster, nodes still on an older version keep working with the new column, but they don't record uses. A key used only through those nodes keeps its older date.


## [2.6.0] - 2026-12-24

### Added
- **Anthropic clients can use the model API.** `POST /v1/messages` and `POST /v1/messages/count_tokens` work on `:42069` and the UI port the way the OpenAI routes do: routed by `model`, starting it if needed, and across a cluster. llama.cpp and Strata answer the request themselves, so streaming, tool calls and thinking all work. Point the Anthropic SDK's base URL at llamaMan. #210
- **API keys in `x-api-key`.** The model API and each instance's own port accept the key the way the Anthropic SDK sends it, as well as `Authorization: Bearer`. #210
- **`/v1/models` answers Anthropic clients too.** Each entry also carries Anthropic's fields (`type`, `display_name`, `created_at`, `max_input_tokens`), and the list carries its paging fields. OpenAI clients get the same list as before, with these extra fields. `GET /v1/models/{id}` returns one model. #210
- **`scripts/anthropic-live-check.py`** checks a running llamaMan with the official Anthropic SDK: chat, streaming, token counting, tool calls, thinking, and the error answers. #210

### Changed
- Errors on the Anthropic routes come in Anthropic's shape, and an unknown model is a 404, so the SDK raises the right error. A 401 takes that shape too when the client sends `anthropic-version`. #210
- Sampling overrides on `/v1/messages` set `temperature`, `top_p` and `top_k`. Before, they skipped that route. Thinking and token limits apply there as they do on the instance's own port. #210
- Loop detection watches Anthropic streams and ends them with Anthropic's own events. #210
- The eviction toggle is now "Allow the OpenAI and Anthropic APIs to evict admin-launched models": Anthropic clients follow it. #210
- A wrong key on an instance's own port now gets "Invalid API key" instead of "API key required". #210

### Fixed
- **A model Strata prepares in its own folder is no longer listed twice.** Each model file mounted into that folder left an empty file under the same name, and the library listed it as a second model. Empty `.gguf` files are no longer listed. #210

### Notes
- No storage-format or migration changes.
- In a cluster, Anthropic requests forwarded to another node need that node on 2.6.0 too.


## [2.5.0.4] - 2026-12-22

### Changed
- **Strata's container scripts are now their own files.** The five scripts llamaMan runs inside Strata containers (the entrypoint, the port relay, the conversation cache settings, the catalogue dump and the cleanup) were stored as text inside the code. They now live in `core/engines/strata_scripts/`, where they're linted and checked like the rest of the code. What the containers receive is exactly the same. #205
- Dependency update: pypdf 7.4.0 → 7.4.1. #204

### Notes
- No storage-format or migration changes.


## [2.5.0.3] - 2026-12-21

### Changed
- **One request pipeline for every model API route.** The Ollama, OpenAI chat, completions (with `/completion` and System One), and embeddings and rerank routes each had their own copy of the steps between a request and the model, and the copies had drifted apart. They now share one, so a fix to one route reaches all of them. #200
- **A model that's waking up no longer holds up other models.** While a sleeping or stopped model loaded for a request, any request that needed a different model started or woken waited for that load to finish. Now it waits only until the waking model has claimed its port and slot. #200

### Fixed
Where the routes disagreed, they now behave the same. #200
- An error from the model, such as 400 for a prompt that's too long, is passed on with its status and message. The Ollama routes answered 500.
- Embeddings and rerank: when the model's server dies, queued requests move to another node that has the model, as on the other routes.
- An answer from the model that isn't JSON is passed on as an error with its status, or 502 if it claimed success, on every route.
- The instance request counter now counts embeddings, rerank, System One, and Ollama streams that produced no tokens.
- The instance's load time is recorded when embeddings or rerank wake the model.
- `"model": null`, a model that isn't a string, or a body that's a list gets a 400 "model is required" instead of a 500 crash on the Ollama and OpenAI chat routes.
- A broken PDF on the Ollama routes is refused right away instead of after the model loads.
- An unexpected error on embeddings or rerank returns a JSON 500 instead of an HTML page.

### Notes
- No storage-format or migration changes.


## [2.5.0.2] - 2026-12-19

### Fixed
- **Memory no longer grows as models come and go.** llamaMan keeps what it reads from each model file in memory so it doesn't read the file again, and it never let go of an entry, even after the file was deleted, archived or renamed. On a server that runs a long time while models change, that memory kept growing. Entries for files that are gone are now dropped when llamaMan deletes, downloads or archives a model, or the next time the file is looked up, and each cache has a size limit. #192

### Changed
- Dependency updates: pypdf 7.3.1 → 7.4.0, idna 3.21 → 3.22, urllib3 2.8.0 → 2.8.1. #198

### Notes
- No storage-format or migration changes.


## [2.5.0.1] - 2026-12-19

### Security
- **Login sessions are signed with a key unique to each install.** Without `SECRET_KEY`, every install signed its session cookies with the same key, so anyone could forge a cookie that logs in as admin. llamaMan now generates a random key on first start and keeps it in `DATA_DIR/secret_key`. A `SECRET_KEY` you set still wins. #183

### Fixed
- **Two starts at once can't take the same port or go over the model limit.** An instance claimed its port, its model-limit slot and its record only after its container started, which can take minutes while the image downloads. Two launches, or a launch and a wake, in that window could pick the same port, start the same model twice, or both fit under the limit. A start now claims all three before any Docker work. #179
- **A launch is listed as starting right away.** The instance shows up while its image downloads, and **Stop** cancels the launch. A port that's already taken fails the launch at once, not after the download. #179
- **One bad request no longer locks up an instance.** An Ollama request with `"options": null`, or with a broken PDF in `images`, failed after taking a Max Concurrent slot and never gave it back. With Max Concurrent at 1 the model stopped answering until it was restarted. `"options": null` now counts as no options, a broken PDF returns 400, and the slot is freed either way. #178
- **Other nodes see a deleted or downloaded model right away.** Deleting a model or finishing a download now republishes the node's model list to the cluster, as archiving already did. Before, other nodes listed a deleted model, or missed a new one, for up to 30 s, and a request routed to the deleted model failed. #195
- **The Ryzen 9000 desktop iGPU is named "AMD Radeon 610M"**, not "AMD GPU". An AMD chip whose revision isn't in `amdgpu.ids` now takes its device's name when every listed revision has the same one. Devices whose revisions are different cards, such as the RX 9070 family, aren't guessed. #196
- **Eager wake and the launch form count only the GPUs instances may use.** With **GPUs instances may use** set, eager wake counted free VRAM on every GPU, and the launch form's GPU layers suggestion counted the left-out GPUs too. Both now count only the GPUs the instance gets: its own **GPU Devices**, otherwise the node setting. #196

### Added
- **The dashboard shows which GPUs instances don't use.** GPUs left out of **GPUs instances may use** (Settings → Node & limits) are greyed out and labelled *not used by instances*. A **Hide unused GPUs** button appears when any GPU is left out, and each browser remembers it. #196
- **Each node's llamaMan version in the cluster views.** The node list in Settings → Cluster, the header node menu and the Dashboard's system cards show each node's version, with a warning icon when it differs from the node you're viewing. #193, #194

### Changed
- **Embedding and rerank requests follow Max Concurrent.** `/v1/embeddings` and `/v1/rerank` skipped the instance's gate, so Max Concurrent didn't apply to them, the instance could go to sleep mid-request, and other nodes saw it as idle. They now queue like chat requests. #178
- **Launch and restart refusals return 409.** A start refused because of the node's state (model limit reached, the model already has an instance, a start already in progress) returned 500. A port in use already returned 409. #179
- **Faster requests on big model libraries.** Every request scanned the models folder: about 55 ms on a library of 400 models. The scan is now cached for 3 s and refreshed when llamaMan deletes, downloads, archives or restores a model, and the Strata check per file is much cheaper. A lookup now takes about 0.2 ms. #181, #185
- **Reproducible builds.** Every Python dependency is pinned to an exact version with a checksum, so the image carries exactly the versions the tests ran against. Dependency updates arrive by pull request. #180
- **Smaller image.** 5,536 unused icon files were removed, and dev folders and logs are kept out of the image. #180

### Notes
- **Everyone is logged out once after upgrading,** because the session key changes. Set `SECRET_KEY` to choose the key yourself.
- **Clusters with a separate `DATA_DIR` per node:** each node makes its own key, so a login on one node doesn't carry over to another. Set the same `SECRET_KEY` on every node for one login across the cluster. Nodes that share a `DATA_DIR` share the key.
- `SECRET_KEY` set to the old docker-compose example value (`change-me-to-something-random`) is ignored: llamaMan logs an error and uses the generated key. The example in `docker-compose.yml` is now an empty line with a command that makes a key.
- If `DATA_DIR/secret_key` exists but can't be read, llamaMan stops at startup and says why (exit code 78). Check its permissions, and that a bind mount didn't create it as a folder. If `DATA_DIR` can't be written, the key lasts only until the next restart, and the log warns.
- Embedding and rerank instances with Max Concurrent above 0 can get 429 or 504 under bursts. Raise Max Concurrent or Max Queue Depth, or set Max Concurrent to 0 for no limit.
- Model files copied into the models folder outside llamaMan can take up to 3 s to be routable.
- Dependencies moved: pypdf 7.2.0 → 7.3.1, SQLAlchemy 2.1.9 → 2.1.10, idna 3.20 → 3.21, nvidia-ml-py 13.615.71 → 13.620.70. Everything else is the version 2.4.9.1 ran.
- No storage-format or migration changes.


## [2.4.9.1] - 2026-12-17

### Added
- **Strata: KV Cache for Qwen4-35B-A3B.** The setting was hidden for this model. It now offers int8 (the default), k8v4 (about 23% smaller) and q4_0 (about 45% smaller). A smaller format also shrinks each conversation in the Conversation Cache, so longer ones fit, for slightly less exact answers. Changing it runs setup again. #176

### Changed
- **One Thinking setting for Qwen4-35B-A3B.** The model had both Thinking and Thinking Effort, which did the same job. Thinking Effort is gone, and Thinking now offers the model's own levels: Off, Low, High and X-High. A change applies from the next request, without a setup. #176
- **Thinking also applies to the Responses API on Strata.** Requests to `/v1/responses` on a Strata instance's port that don't choose a level now get the one set in Thinking. #176

### Notes
- No storage-format or migration changes.
- A saved Thinking Effort is kept as the Thinking level, unless Thinking was already set. A saved Medium becomes High, which is how Strata already ran it.
- If a Thinking Effort was set, the model's next new launch or restart runs setup once. The model files are reused.
- API clients can keep sending `strata_effort` for Qwen4-35B-A3B. It is read as `thinking_override`.
- KV Cache is shown only when the Strata image's engine takes these formats for the model.


## [2.4.9] - 2026-12-17

### Added
- **Strata: Conversation Cache and Conversations Kept.** When another request comes in between the turns of a long conversation, Strata sets the conversation aside in RAM so its next turn continues from there. Strata sizes that RAM from what is free after the model loads (40%, at most 8 GB). A conversation that doesn't fit is dropped, and its next turn reads the whole prompt again: a 54K-token Qwen4-35B-A3B conversation needs about 1.1 GB, and reading it again took 67 s instead of 1 s. Two new launch settings in the Strata section control this: **Conversation Cache (MB)** sets that RAM (empty = Strata's choice, 0 = off), and **Conversations Kept** sets how many conversations it holds (empty = Strata's default, 4). They work for every Strata family and are written into the model's run config at every start, so changing them needs no setup. #174

### Notes
- No storage-format or migration changes.
- A setting is passed only to an engine that has the option. Otherwise the instance starts without it and the start log says so. Strata's separate Qwen4 engine for AMD has no Conversations Kept.
- Options added by hand to the run config's `user_args` are kept. Clearing a setting removes only what llamaMan wrote.
- A `skip parking (snapshot N MiB exceeds available budget)` line in the instance log means a conversation didn't fit in the Conversation Cache.


## [2.4.8.2] - 2026-12-16

### Fixed
- **GPU selection works on Intel and Vulkan.** **GPUs instances may use** in Settings → Node & limits, and an instance's **GPU Devices**, did nothing in Intel and Vulkan modes: every instance got every GPU, including a CPU's integrated GPU. With GPUs chosen, an instance now gets only those. The numbers are the ones on the dashboard's GPU tiles. A number that isn't a GPU on the node fails the launch with a message saying so. GPU Devices is no longer greyed out on Intel, and instance cards name their GPUs on Intel and Vulkan too. #171
- **AMD cards show their model name.** Cards that don't report a name themselves, such as desktop Radeons and most integrated GPUs, showed as "AMD GPU". They are now named from libdrm's list of AMD cards, which ships with llamaMan, e.g. "AMD Radeon RX 9070 XT". #172

### Notes
- No storage-format or migration changes.
- If llamaMan can't list the node's GPUs (no `/sys/class/drm` mount), a GPU choice on Intel or Vulkan isn't applied, as before, and the log says so.
- To name cards the shipped list doesn't know, mount the host's `/usr/share/libdrm` (a newer list) or its `pci.ids`, read-only. Both lines are in `docker-compose.yml`, commented out.
- An AMD card whose VRAM can't be read is now listed with 0 GB instead of being left out, so the GPU numbers after it stay the same.


## [2.4.8] - 2026-12-16

### Fixed
- **Intel Arc GPUs show their VRAM, load and name.** On Intel Arc cards the dashboard showed 0% load and 0.0 / 0.0 GB VRAM, and every card was named "Intel GPU". This now works on both Intel drivers: xe (B-series) and i915 (A-series). VRAM comes from the driver through `/dev/dri`. Load comes from the GPU's idle counter, so it shows how much of the time the GPU was awake, not engine time. Cards are named from their PCI ID, e.g. "Intel Arc Pro B50". A sleeping card isn't woken to read its stats. #170, #168
- **Eager wake works on Intel.** Eager wake saw 0 MB free on Intel cards, so it never woke anything. A card whose VRAM can't be read now counts as unknown, the same as when there are no GPU stats. #170

### Added
- **The dashboard says what's missing when an Intel card's VRAM can't be read.** Where VRAM would be, the tile shows `n/a` with an info icon. Hovering the icon says what to add: `/dev/dri` passed as a device, or the `PERFMON` capability. The log has the same message once per card. #170

### Notes
- No storage-format or migration changes.
- For Intel VRAM, pass `/dev/dri` to the llamaMan container as a device, not a volume. A-series cards, and B-series cards on kernels before 6.18, also need `cap_add: [PERFMON]`. Both lines are in `docker-compose.yml`, commented out. Load and temperature need only the existing `/sys/class/drm` mount.
- On an idle A-series card, load is read less often so the card can go to sleep. When work starts, load can take up to about 15 s to show.
- AMD and NVIDIA stats are unchanged.


## [2.4.7.8] - 2026-12-13

### Fixed
- **Waking or restarting a Strata instance keeps its settings, including the queue group.** A Strata instance's settings are saved under the GGUF it was launched from, but waking and restarting reloaded them under its Strata name (e.g. `strata/qwen-IQ3_S`). An older preset there replaced the current one, which in practice cleared the queue group, so the group name was no longer listed or routable. Saving settings while the instance runs now reaches it too. #163
- **A Strata model requested by its Strata name or served name reaches the running instance.** Every part of a split GGUF carries the Strata name, so a request for `strata/qwen-iq3_s` or `qwen3.8-flash-next-iq3_s` could resolve to part 2. The instance runs from part 1, so llamaMan didn't see it as running and refused with "model limit reached". The name now resolves to the file the instance runs, otherwise part 1. #164
- **Requests to a Strata instance work under any name llamaMan lists.** Strata only accepts its own model name and rejected the rest with "The model '…' is not loaded; currently serving '…'". That covered the file name, queue group name, `name@node` and Display Name. llamaMan now renames the request to Strata's name on the way in: on the OpenAI and Ollama routes and on the instance's own port. Request logs keep the name the client sent. llama.cpp instances are unchanged. #165

### Changed
- **A split GGUF is listed once, under part 1.** `/v1/models` and `/api/tags` no longer list `…-00002-of-…` and later parts, on this node or for other nodes. A later part's name no longer resolves to a model. The library still shows every file. #166

### Notes
- No storage-format or migration changes.
- A Strata instance whose queue group was already cleared gets it back on its next wake or restart, or when its Model settings are saved.
- OpenAI-route responses from a Strata instance carry Strata's model name, not the name in the request.


## [2.4.7.4] - 2026-12-09

### Added
- **KV Unified in the launch form.** A new **KV Unified** setting under Parallel Slots maps to llama-server's `--kv-unified`. **On** shares one KV cache across all slots, so one request can use the whole context while the other slots are idle. **Off** gives each slot its own share. **Auto** (the default) passes nothing and lets llama.cpp decide: on when Parallel Slots is empty, off when it is set. A `--kv-unified` or `--no-kv-unified` in Extra Args wins. The choice is saved in presets and kept on restart. #161

### Notes
- No storage-format or migration changes.
- Existing instances and presets load as Auto, so their launches don't change.
- Strata ignores the setting; it is hidden there, and an API launch that sets On or Off is refused.


## [2.4.7.3] - 2026-12-09

### Changed
- **A stopped instance gives its port back, and gets one again when it starts.** Running, starting and sleeping instances keep their ports. A stopped one returns its port to the pool for other instances. When it starts again it takes its old port if that is still free, otherwise the next free one. Ports are checked against llamaMan's own records as well as the OS, so two instances can no longer end up on the same port in Docker mode. A stopped instance's port listener comes back on its new port too. #160
- **Starting a stopped instance counts against the model limit.** Like a new launch, it needs a slot under **Settings → Node & limits → Max models loaded at once**. A request through the model API evicts an idle model to make room, as a new launch does, and other starts are refused while the limit is full. Waking a sleeping instance still needs no new slot, and models with **Exclude from Max Models** on are never counted. #160
- **A model that fails to wake says why.** "failed to wake model" now gives the reason, for example the model limit is reached or no port is free in the pool. #160

### Added
- **Docs: Ports and how clients connect.** A new section in ARCHITECTURE.md covers the model API and the names a model can be requested by, what happens to a model's own port, and what counts against the model limit. #160

### Notes
- No storage-format or migration changes.
- A client that connects to a model's own port directly should expect the port to change after a stop. The model API on `:42069` and `:5000` is the stable way in.


## [2.4.7.2] - 2026-12-08

### Added
- **A split GGUF whose missing part is a shared n-gram (PLE) table launches with no setup.** When a model is missing a part on disk and a PLE table from the same repository has been downloaded, the launch form fills it into a new **PLE Table** field (BF16 first), passed with `--ple`. Change or clear the field to pick another table or none; launches without the form (auto-launch, presets saved before this) pair it the same way. This covers ISTA-DASLab's Qwen4-35B-A3B builds, which ship file 1 of 2 and keep file 2 in `ngram/`. Your own `--ple` or `--shard` in Extra Args wins, and complete models are left alone. The model's details in the library name the table, and the table's details list the models that use it.

### Changed
- **PLE tables are recognised by their content, not their name.** A GGUF that holds only the `per_layer_token_embd.weight` tensor, which is what llama.cpp's `--ple` loads, is a PLE table wherever it is and whatever it is called.

### Notes
- No storage-format or migration changes.
- Keep the model's original `…-00001-of-00002.gguf` name: llama.cpp refuses a renamed first part even with `--ple`.
- Strata doesn't run ISTA-DASLab's Qwen4-35B-A3B builds; use llama.cpp.


## [2.4.7.1] - 2026-12-07

### Fixed
- **A model on another node can be archived and restored from this one.** With the library's node picker on another node, Archive and Restore used to send the request to the node you were logged into, which refused with "… does not exist". They now go to the node you are browsing, like Delete does. That node's archived models are listed so you can restore them, and its moves show in Downloads under its name, with Cancel and Remove working through it.

### Notes
- No storage-format or migration changes.
- A node shows the archive buttons to other nodes only once it runs 2.4.7.1 or later. Until then the buttons are hidden for it.
- Archived models on other nodes are never offered for launch, download or request routing.


## [2.4.7] - 2026-12-07

### Fixed
- **A split GGUF can be downloaded when the repo doesn't have all its parts.** Some repos keep one part elsewhere. ISTA-DASLab's Qwen4-35B-A3B builds, for example, ship only file 1 of 2, and file 2 is an n-gram (PLE) table that every build shares, stored in `ngram/`. The download used to fail with "Missing multipart shard in repo". It now fetches the parts the repo has and warns which are missing. #154

### Added
- **PLE tables are marked in the model library.** A GGUF with "ngram" or "ple" in its name, or in an `ngram/` or `ple/` folder, is shown as a **PLE table**. It isn't offered as a model to launch, pair with a projector or advertise to other nodes. Its details panel shows the `--ple <path>` line to put in the model's **Extra Args**. #154

### Notes
- No storage-format or migration changes.
- Loading a PLE table with `--ple` needs a llama.cpp image from November 9, 2026 or later. The default `server-cuda` image picks it up on the next pull.
- PLE tables are recognised by their file or folder name only.
- **Not tested end to end:** downloading the ISTA repo and launching it with `--ple`.


## [2.4.6] - 2026-12-06

### Added
- **Strata runs Qwen4-35B-A3B.** Its `.strata` builds can be downloaded from the Models catalogue, and the download brings the files setup needs along with the model. Context goes up to 512K tokens. Thinking effort, MTP drafting and Loop can be set at launch. #149
- **Strata runs Unsloth's Qwen4-35B-A3B GGUF builds** (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS). You can launch them from files already in the library or download them from the catalogue. The first launch prepares about 20-27 GB of files in `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, and later launches reuse them. Context goes up to 1M tokens. These builds have no Loop option and no image input yet. #149
- **Strata runs Hy4-Flash and Ling-3.2-Air.** Every Hy4-Flash build shares one 67.6 GB Engram file, which the first download fetches. Ling-3.2-Air's model is published in two parts, which the download joins into one file; image input works, and thinking, MTP drafting and memory tier can be set at launch. #149
- **Every node can list every node's models.** Settings → Cluster has two new switches, both off by default. #150
  - **Advertise remote node models** lists the models of all reachable nodes to API clients. A request for one of them goes to the node that has it, and that node starts, wakes or evicts under its own model limit.
  - **Advertise hosted node tag** lists every model as `name@node`. A request with a tag goes only to that node. Names without a tag keep working.

### Changed
- **Strata's launch choices default to the image's own.** This covers thinking effort, thinking, MTP drafting, Loop and memory tier: each now starts on "Image default", and llamaMan leaves the choice to the image's setup. A request can still ask for its own thinking level. #149

### Fixed
- **A request for a model that only another node has no longer launches a similar-named local model.** With remote models not advertised, the request is refused with a message naming the node that has it. #150

### Notes
- No storage-format or migration changes. Both cluster switches are off by default, so existing clusters behave as before.
- **Hy4-Flash and Ling-3.2-Air have not been tested on real hardware yet.**
- The Qwen4 GGUF builds need about 20-27 GB free under `MODELS_DIR` for the files the first launch prepares. Removing the model from the library doesn't delete them.


## [2.4.4.1] - 2026-12-04

### Fixed
- **A model on another node can be pulled to this one from the Models page.** The redesign moved the Models page to the new library table and lost the one-click download for models that exist only on other nodes: their rows and their details panel offered only "Show <node>'s models". The panel's footer now also has a **Download to <node>** button next to it, where the node is the one picked in the page's node picker - the same one-click the launcher's model list has offered all along. #147


## [2.4.4] - 2026-12-04

### Added
- **Token limits per model.** The launcher's Model tab has two optional limits next to Thinking, for llama.cpp and Strata: a **Thinking Budget** (how many tokens the thinking part may use) and a **Max Response** (how long a reply may be). Blank = no limit. A **Limit Mode** picks how they treat a request that sets its own value: **Fill** (default) only fills what the request left out - a client that names its own value keeps it; **Cap** makes them ceilings - a request asking for more is lowered to them, an unlimited one (Ollama's `num_predict: -1`) included, and a ceiling never raises a request's value. The budget is always kept under the response cap, and it does nothing while Thinking is Off. It works on the instance's own port and on the model API, on every route: OpenAI chat, raw completions (cap only - a raw prompt has no thinking), Anthropic `/v1/messages`, Ollama and `/v1/responses`. It's saved in the preset, and a change applies to a running instance from its next request. #144

### Changed
- **An instance with a token limit runs behind llamaman's proxy on its port,** like one with a Thinking setting or sampling overrides. An instance launched without the proxy needs a relaunch for a limit to apply on its own port; the model API applies it straight away. #144

### Notes
- No storage-format or migration changes. Presets without limits behave as before.
- llama.cpp honours a per-request thinking budget only from build b9982 (July 2026); older llama-server builds ignore it silently. The response cap works on all builds. The field's tooltip says the same.


## [2.4.3] - 2026-12-03

### Added
- **Thinking setting per model.** The launcher's Model tab has a **Thinking** setting for llama.cpp and Strata: Pass through (default), Off, Low, Medium or High. It applies to requests that don't choose for themselves: a client that turns thinking on or off, or names an effort, keeps its choice. Off turns thinking off for models whose template supports it (Qwen3 style, Strata); a level sets `reasoning_effort`. It works on the instance's own port, including Strata's Anthropic `/v1/messages`, and on the model API. It's saved in the preset, and a change applies to a running instance from its next request. #142

### Changed
- **Ollama requests' `think` is passed on.** `/api/chat` and `/api/generate` used to drop it; `think: false`, `true` or a level now reaches the model.
- **An instance with a Thinking setting runs behind llamaman's proxy on its port,** like one with sampling overrides. An instance launched without the proxy needs a relaunch for a new setting to apply on its own port; the model API applies it straight away.

### Notes
- No storage-format or migration changes. Presets without the setting pass thinking through as before.


## [2.4.2.5] - 2026-12-02

### Changed
- **Download rows show their own progress.** A multipart download's bar in the downloads list has one segment per file, and the separate progress window is gone. Pause, Resume, Cancel, Retry and Remove spin until the download reaches the new state.

### Fixed
- **An idle model is no longer put to sleep while it's answering.** The idle timeout counted from when the last request started, so a generation that ran longer than the timeout had its container stopped partway through. It now counts from when the last request ended, and a model with a request still running is never slept. A request that arrives just as the model is being slept either keeps it awake or wakes it again. #138
- **A request right after a model goes to sleep wakes it.** For up to about 10 seconds while the old container stopped, a request got "failed to wake model", or on a bare-metal install left the model stopped so later requests didn't wake it either. The wake now waits for the old container to finish stopping. #138
- **A queue group's context is reported correctly on every node.** Asked for a queue group's name, `/api/show` on a node with an idle file whose name contains that name (`humanizer-12b-Q8_0` for group `humanizer-12b`) described that file instead, with its trained context (262,144), while the request itself went to the group running at 60,000. Clients that size their context from `/api/show` now get the group's. A file named exactly the request still describes itself. #140
- **Starting a download no longer shows an error.** The download started, but the form showed "Cannot access 'body' before initialization" and didn't close or reset.
- **The same file can't be downloaded twice at once.** A download of a file into the same folder is refused while one is pending, downloading or paused on that node.
- **Launcher help tooltips are no longer cut off.** A tooltip on a field near the edge of the launcher opened past it and was clipped; it now opens toward the inside.

### Notes
- No storage-format or migration changes.


## [2.4.2.2] - 2026-12-02

### Added
- **Spinners on slow instance actions.** Wake/Restart, Stop and Remove on an instance card spin until the instance gets there (Ready, Stopped, or gone from the list), not just until the request returns. This matters most on a remote node or a model that takes minutes to load. Stop stays available while a woken model loads. Launch spins while its request runs. #136

### Changed
- **Instance cards no longer flicker.** The dashboard updates cards in place instead of rebuilding them every poll, so animations, hover and focus survive a refresh.
- **One Save per Docker Images card.** Each engine card has a single Save button for its fields and auto-update setting, instead of one per group. #134
- **Strata and Strata local are separate cards.** In **Settings → Docker Images**, **Strata** covers the pulled images (default image, web hosts, unused data, auto-update), and **Strata local** covers the image built from the Strata repository (build, image name, repository, branch). #135
- **The release notes of a patch release include its base release.** This window shows 2.4.2 below the 2.4.2.2 notes.

### Fixed
- **Model settings on a Strata instance card opens the model it was launched from.** It opened the instance's virtual `/strata/<name>` path, so the display name, preset and proxy sampling overrides of the source GGUF were missing.

### Notes
- No storage-format or migration changes.


## [2.4.2] - 2026-12-01

### Added
- **A redesigned UI.** The management UI is rebuilt as an app shell: a header with the current view and a node menu, a collapsible left rail (Operate / Library / Admin), separate views with their own links (`#/dashboard`, `#/models`, `#/settings/<section>`, `#/logging`) and a light theme next to the dark one, remembered per browser. #100
- **Redesigned dashboard.** A strip of systems (CPU and RAM per node), a GPU grid with node tags, and the instances, each section collapsible with a live summary. Instance cards show status, engine, throughput / TTFT / requests / load time, container CPU and RAM, the GPUs in use, slots in use and requests waiting, and the web UI link; the dot blinks while a request is being served. Each system card can filter the page to that node or stop all its instances (with confirmation). Ctrl+K searches systems, GPUs and instances. The separate Instances page is gone; old links land on the dashboard.
- **New Models page.** The library as a sortable table (model, engine, quant, capability, size) with search, favorites / vision / archived filters and a node picker in a cluster, a details drawer (source, pairing, saved preset, file details, archive, delete), and the downloads with progress, speed and ETA. Multipart GGUFs are listed once, at the first part, with the total size; deleting one deletes every part.
- **Launcher.** Replaces the Launch page: an overlay with the library on the left, grouped by repository, and the settings in tabs (Model, Server, GPU, Sampling, Speculative, Vision). It opens from the dashboard, instance cards, downloads and the Models page.
- **Redesigned Settings.** A section list (General, Models, Access, Integrations) and rows with a label, help text and the control; number fields show their unit. Docker Images has one card per engine. Hugging Face tokens, API keys and cluster nodes are tables.
- **Logging** is a view inside the app (`/logging` redirects): overview tiles, a searchable conversation list with model and day filters, and a detail drawer with j/k navigation. It refreshes every 3 s while open.
- **Settings in the app instead of environment variables.** The model limit, idle timeout, health / load / request / Strata timeouts, PDF concurrency, the cluster offline window, GPU type and devices, the Strata switch, the default llama.cpp and Strata images, the built image name and the Strata repository / branch / web hosts are set in **Settings → Node & limits** and **Settings → Docker Images**. Node settings (model limit, GPU, Strata, images) are per node, with a node picker that saves to the chosen node through the cluster proxy; the rest apply to all nodes. GPU type takes effect without a restart. #124
- **mmproj pairing.** A projector downloaded from the same repository as a model is paired with it and listed under it; a **Pair with** menu overrides or removes the pairing. The launch form lists paired projectors first and fills in the path when there is exactly one. llama.cpp only. #126
- **Loop Count for looped models.** Models whose GGUF has `<arch>.loop.count` or `<arch>.num_loops` get a Loop Count field, passed as `--override-kv` with the key read from the file. Blank leaves the command unchanged, and an override of the same key in Extra Args wins. llama.cpp only. #127
- **Release notes in the app.** The running version's notes open once per user per version after login, and the **Release notes** link in the rail reopens them. They ship in the image, so this works offline. #125
- **Stop all instances on a node.** `POST /api/instances/stop-all`, used by the dashboard's per-system button; peers are reached through the cluster proxy. #100
- **Startup banner.** The log opens with the version, node, storage (database host and name, never credentials), cluster and ports.
- **The Docker network is detected.** Instances join the network llamaMan's own container is on, so `LLAMA_NETWORK` is only needed to pick another one; a set network the container isn't on is reported at startup. #124
- **Published-port check.** The startup log warns when `PORT_RANGE_START`-`END` isn't published by the container: instances behind llamaMan's proxy listen there, inside the llamaMan container. #124

### Changed
- **New logo.** A cleaner logo replaces the old wordmark in the header, the login page, the release notes and the docs.
- **The archive turns on by mounting `/archive`.** `ARCHIVE_DIR` is only needed for another path. #124
- **The compose file needs three variables.** `LLAMAMAN_NODE_NAME`, `HOST_MODELS_DIR` and `HOST_LOGS_DIR`; everything else has a default or is set in the app. It also lists the Docker Hub and ghcr.io images as an alternative to building. #124
- **Docs.** A restyled README with screenshots, a "Minimum compose config" section and a "Moved to Settings" table in the configuration guide; the Docker Hub page matches. English and all eight translations. #124

### Fixed
- **Same-named downloads from different repositories no longer collide.** Download folders were named from the filename alone, so two repositories' `mmproj.gguf` shared a path and the second download resumed into, or skipped, the first. Folders now carry the source repository (`<file>--<owner>--<repo>`), and cancelling or removing a download deletes only its own files. #126
- **The instance port mapping in the compose file and Docker Hub docs.** The container side must be the public range (`18000-18020:8000-8020`). #124
- **A pairing change shows on peer dashboards right away** instead of snapping back for up to about 40 seconds.
- **The Dockerfile no longer sets `LLAMA_NETWORK`** and other defaults, which stopped the network from being detected. #124

### Notes
- **Deprecated environment variables.** `LLAMAMAN_MAX_MODELS`, `GPU_TYPE`, `LLAMA_GPU_DEVICES`, `STRATA_ENABLED`, `LLAMA_IMAGE`, `STRATA_IMAGE`, `STRATA_BUILD_IMAGE`, `LLAMAMAN_IDLE_TIMEOUT`, `HEALTH_CHECK_TIMEOUT`, `MODEL_LOAD_TIMEOUT`, `REQUEST_TIMEOUT`, `STRATA_LOAD_TIMEOUT`, `LLAMAMAN_PDF_MAX_CONCURRENT`, `CLUSTER_NODE_ONLINE_WINDOW_S`, `STRATA_REPO`, `STRATA_REPO_REF` and `STRATA_WEB_HOSTS` still apply until the value is saved in Settings; after that the saved value wins and the variable is ignored. Settings and the startup log list any still in use.
- **Mixed-version clusters.** A peer on an older llamaMan has no runtime settings; picking it in Node & limits says it needs an update.
- **Existing downloads keep their paths.** Only new downloads use the repository-named folders.
- No migration: the new settings live in the existing settings store, on both backends.


## [2.3.4] - 2026-11-27

### Added
- **Deleting a model removes its Strata data.** A Strata setup prepares a pack (tens of GB for a Flash-Next model) plus a run config on the Strata data volume, and neither Strata nor deleting the GGUF in llamaMan used to clean them up. Deleting a model's files now removes its setup too - unless another copy is still in the library or an instance is using it - and files a model family shares (the vision encoder, the MTP and DFlash2 drafters) go only when no remaining setup uses them. **Settings → Docker Images → Strata data → Find unused Strata data** lists what older deletions left behind, with sizes, and removes it on confirm. The work runs in a short-lived container of the Strata image, since the volume isn't mounted in llamaMan; a setup whose model Strata downloaded onto the volume itself is never counted as unused. #121

### Fixed
- **A network blip no longer freezes download auto-retry.** The background poller watches each download's process and auto-retries a failed one (Settings → Download Settings, off by default, up to N attempts each). The retry path reads its settings from the database first - and when the same blip that killed a download briefly made a shared database unreachable, the error escaped the poller and killed its thread: downloads on that node stayed stuck at "downloading" forever, never retried, while the node still looked online. The failure is now logged and the exit handling is retried on the next tick, so the download resumes or fails properly once storage recovers. #122
- **Downloads always show which node they belong to.** In a cluster, the Downloads tab lists downloads from every node, but the node badge could disappear: it was appended after the name inside the name element, and long GGUF shard names (the ellipsized ones) scrolled it out of view, making local and peer downloads look identical. The badge now sits beside the status, so every row reads name / node / status. #123

### Notes
- No storage-format or migration changes.


## [2.3.1] - 2026-11-26

### Added
- **Strata: Inkling-2-Mini.** Strata runs Thinking Machines' Inkling-2-Mini (26.4B-A3.4B) on an engine of its own (`strata-inkling`). llamaMan offers every size the image lists: Strata's own `.strata` builds (`SQ-20`, `SQ-15`, `SQ-10`, 10.5-19.3 GB, drafter built in) and Unsloth's GGUFs (`UD-Q8_K_XL` down to `UD-IQ1_S`, 7.8-22.9 GB), each checked by size and SHA-256. Clients address it as `strata/inkling-2-mini-<size>` or `inkling-2-mini-<size>`. Requests at Once runs 1 to 64 (setup sizes the expert placement for that many slots, so changing it runs setup again), context up to 1M tokens, and images work via the 0.64 GB `Inkling-2-Mini-Vision.strata` reader setup downloads the first time images are on. GGUF sizes draft only when a DSpark drafter file sits next to the model. KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden. #120
- **`.strata` builds in the model library.** Strata's `.strata` files of Inkling-2-Mini are now listed in the library next to GGUFs, so you can launch straight from a downloaded file instead of only through the virtual `/strata/...` path. Only catalogue-known build files are listed - the Vision reader and unknown `.strata` files stay out. Selecting one picks Strata automatically and refuses llama.cpp ("llama.cpp can't read this file"), and a preset remembers it the same way. #120

### Changed
- **Requests at Once is capped per family.** The field's maximum now follows the family: 1-8 on Qwen3.6-35B-A3B (as before), 1-64 on Inkling-2-Mini. Tooltips explain that Qwen3.6 applies it at every start while Inkling sets up again to plan for it. #120
- **Docs.** The Strata guide has a new Inkling-2-Mini section (sizes, limits, vision, drafting), the API docs cover Inkling's `strata_parallel` range and the `.strata` launch default, and Troubleshooting mentions `.strata` files. English and all eight translations. #120

### Notes
- **Needs a recent Strata image.** Inkling-2-Mini is listed and run only by images whose `setup.py` has the family; an older image doesn't offer it, and an attempt to run it says to update the image.
- **Changing Requests at Once on Inkling-2-Mini runs setup again**, since setup plans the expert placement for that many slots.
- No storage-format or migration changes.


## [2.3.0] - 2026-11-25

### Added
- **Click a selected model again to deselect it.** In the model library, clicking the already-selected model clears the selection and returns the launch form to its no-model state. This unlocks the Strata engine picker: with nothing selected, Strata is offered freely and its **Models** button opens the catalogue, so you can browse and download Strata models without one already in the library. Previously the Strata option was greyed out while a model it can't run was selected, and the catalogue button only appeared with Strata already picked - a page reload was the only way in. #118
- **The launch form refuses an empty model path.** Launch and Quick Launch now say "Select a model first" instead of sending an empty path, now that the form can legitimately hold no model. #118

### Changed
- **The Strata engine option stays selectable with no model selected.** The dropdown no longer disables it with "Select a model first"; the greyed-out reason now appears only for a model Strata can't run, and points at the deselect gesture. Node-level checks (Strata unavailable, image not built) are unchanged. #118
- **Selecting a Strata-capable model keeps Strata picked.** If you chose Strata deliberately (e.g. from the catalogue flow) and then select a file it can run, the engine no longer flips back to llama.cpp. #118
- **Toasts sit below the nav at any window width.** The toast container was pinned at a hand-computed 80px from the top; it now tracks the header's measured bottom edge (on load, resize, and whenever the header's own content changes height), so toasts can't cover the nav links even if the header wraps. #119
- **Docs.** The Strata guide explains when the Inference Engine dropdown offers Strata, the Models catalogue button and the deselect gesture; Troubleshooting gains a row for the greyed-out Strata option. The README and Docker Hub intro now lead with llamaMan as an orchestration engine for local inference servers (launch/sleep/wake/evict, one Ollama/OpenAI endpoint, queue-group load balancing across clustered nodes); Docker Hub mentions Strata for the first time. English and all eight translations. #118

### Notes
- UI-only changes; no storage-format or migration changes.
- Deselecting resets the whole launch form, including a loaded preset and unsaved edits on top of it. Clicking the model again re-selects it and reloads the saved preset.


## [2.2.9] - 2026-11-20

### Added
- **Strata: "Skip Rarely Used Experts".** A new launch option (`STRATA_ROUTE_TAIL_SKIP`, ranks 1-9, default Off) for the Flash-Next families. Picking a rank skips the experts that every token in a step routes only at that rank or lower: faster decode (about +29% on an RTX 5090), at the cost of answers that differ slightly from the full model. Rank 7 is Strata's "On" setting. It is written into the model's run config at every start, so changing it needs no re-setup — and setting it back to Off undoes an earlier rank. Not offered for Qwen3.6-35B-A3B, which keeps Strata's own setting. Off is Strata's default since 0.2.17.

### Changed
- **RAM budgets follow Strata 0.2.17's new rule.** Its setup now leaves 17 GB free instead of 0.2.16's 24 GB for the Unsloth UD-Q4_K_XL / UD-IQ4_XS RAM budget. The container entry script calls Strata's `ram_budget_move` once per install folder at start, so budgets set up under 0.2.16 are moved to the new rule without touching Control. The call is guarded, so images older than 0.2.17 (which lack the module) are unaffected.
- **The Coder GGUF is re-pinned for 0.2.17.** Strata now pins a new IQ1_M shard 1 for `Qwen3.8-Flash-Next-GSQ-RCO-Coder` (same size as the old one). A Coder download llamaMan made earlier keeps working and serves the old weights, but setup reports it as "not the published file". To move to the new build, delete that model's folder under `MODELS_DIR/strata/`, download it again and relaunch.
- **Low-RAM comments clarified; the safeguard is unchanged.** 0.2.x setup now takes the smaller of `/proc/meminfo` and the container's cgroup limit, so it can see a memory limit itself. llamaMan still forces `LOW_RAM=on` whenever a System Memory Limit is set, because images before 0.2 read only the host's RAM and would pick the in-RAM mode in a capped container. The UI tooltip and warning text say the same.
- **Docs.** The Strata guide covers the new option, the RAM-budget move and the Coder re-pin caveat, and `ROUTE_TAIL_SKIP` is in the container env-var table.

### Notes
- The new option and the RAM-budget move take effect with a Strata 0.2.17 image; older images ignore them.
- No storage-format or migration changes.

## [2.2.8] - 2026-11-19

### Added
- **Strata runs on AMD GPUs (ROCm).** Strata is now offered on ROCm nodes as well as NVIDIA ones. Its containers get `/dev/kfd` and `/dev/dri`, the host's render/video groups and `ROCR_VISIBLE_DEVICES`, as llama.cpp's do. GPU pinning works as on NVIDIA: host GPUs `1,3` are `GPUS=0,1` inside the container. Pull the upstream image for your card in Settings → Docker Images, or set it as `STRATA_IMAGE`: `ghcr.io/niko1221/strata:latest-rocm-gfx120x` (RX 9000, Radeon AI PRO R9700), `…-rocm-gfx110x` (RX 7000) or `…-rocm-gfx1151` (Strix Halo). NVIDIA launches are unchanged. #117
- **Rerank on the main proxy port.** `/v1/rerank`, `/v1/reranking` and `/rerank` route by `model` like `/v1/embeddings`: cluster dispatch, auto-start and wake, request log, then forwarded to the instance's `/v1/rerank`. This lets Open WebUI's hybrid search use a llamaMan-managed reranker such as `bge-reranker-v2-m3`. Start the instance with `--reranking` in Extra Args. If it wasn't, llama-server's own `501` comes back to the client. TEI-style requests (`texts` instead of `documents`) get llama-server's list response unchanged. The three paths also count against the instance's request limit on its own port. #116

### Changed
- **Strata's "Pull repo & build latest" is hidden on AMD, Intel and Vulkan nodes.** The repository's Dockerfile builds the CUDA engine only. `POST /api/images/strata/build` now returns `400` on those nodes, and the auto-update re-pulls pulled Strata images there but never rebuilds. A node whose GPU vendor can't be detected still builds, as before. #117
- **Clearer refusal on unsupported nodes.** Strata's reason now reads "needs an NVIDIA or AMD (ROCm) GPU". On a Vulkan node it adds a hint to set `GPU_TYPE=rocm`, because Vulkan mode doesn't pass `/dev/kfd`. #117
- **Docs.** The Strata guide has a new AMD (ROCm) section with the image for each card family. The README, configuration and API docs cover AMD and the rerank routes, in English and all eight translations.

### Fixed
- **`/v1/embeddings` no longer crashes on a non-JSON reply.** A plain-text error from the instance (e.g. an older llama-server's `404`) is returned as a JSON error with its status instead of a `500` from llamaMan. #116

### Notes
- **AMD support has not been tested on AMD hardware yet.** Please report what works and what doesn't on #117.
- **The Strata image is chosen by hand on AMD.** llamaMan doesn't detect the card's gfx architecture yet, and nothing checks that the image matches the card before setup. A wrong image fails during setup or at engine start.
- **One image holds one GPU family.** A node with cards from two families (e.g. RX 7900 XTX + RX 9070) needs **GPU Devices** pinned to one family. RX 6000 (RDNA 2) and the 780M have no published image and aren't supported.
- **The node must run in ROCm mode.** It's detected from an AMD card, or set with `GPU_TYPE=rocm`. Set it explicitly when an Intel iGPU sits next to the AMD card.
- **Changing the image flavor on a shared data volume isn't detected.** If one Strata data volume is used with images for different cards or vendors, an old run config can point at an engine the new image doesn't have. Relaunch with a changed setting (e.g. context) to force a new setup.
- **Upgrade the AMD node itself to get Strata there.** Availability is decided by the node that runs the instance, so an older AMD node still refuses Strata. Other nodes need no upgrade to launch on it.
- **Rerank across a cluster needs 2.2.8 on the target node.** An older peer in a rerank group returns `404` for forwarded rerank requests.
- No storage-format or migration changes.
