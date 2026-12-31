# Changelog

## 0.15.6

If an auto-update gets killed halfway, the next Claude Code session repairs the install. The updater used to delete and reinstall CEMS on every check, up to every 5 minutes, even with nothing new. One of those runs was killed on 2026-12-23, and `cems`, `cems-mcp`, `cems-observer` and `cems-server` were gone until someone noticed 8 days later.

- `cems update` skips the reinstall when the installed commit is already GitHub's latest and all commands exist.
- The Claude Code SessionStart hook spots broken or partly missing links in `~/.local/bin`, reinstalls CEMS, redeploys the hooks and writes `REPAIR` to `~/.cems/update.log`. `CEMS_AUTO_UPDATE=0` turns this off too.
- Auto-updates now run from your home folder. Started from a project with its own `.cems/credentials`, they rewrote that file and skipped the new hooks.

## 0.15.5

Session summaries, observation reflection and dedup work again. OpenRouter removed `google/gemini-2.5-flash` on 2026-12-02, so all three failed with a 404. They now use `google/gemini-3.5-flash-lite`, which costs the same and does not spend hidden reasoning tokens (`gemini-3.7-flash` did, and it cut the dedup JSON off at 200 tokens).

- Every OpenRouter model is now an env var: `CEMS_SUMMARY_MODEL`, `CEMS_DEDUP_MODEL`, `CEMS_REFLECTION_MODEL` and `CEMS_DISTILLATION_MODEL` (distillation and orphan topic assignment). They only apply on OpenRouter; other hosts keep using `CEMS_LLM_MODEL`.
- `docker-compose.coolify.yml` passes all six model vars to the server. Before, `CEMS_LLM_MODEL` and `CEMS_AGENTIC_MODEL` set in Coolify never reached the container.

## 0.15.4

Agentic search costs about 3x less. One memory call now does the work of the three role agents (direct seeker, inference engine, temporal navigator), so a search makes 2 LLM calls instead of 4. On 40 queries graded by Claude Haiku 5.5, the merged call scored 0.97 against 1.01 for the three agents, with 0% unusable answers against 5%, and median latency fell from 1.9s to 1.2s.

- `queries_used` in the agentic response is now at most 2, and `degraded_agents` names the memory call `memory_seeker`.
- Search agents are told to output only the JSON array. Before, some answers came back as prose and failed to parse.
- The relation builder job works with pgvector 0.5 and newer, which returns a `Vector` object where older versions returned an array.
- New `scripts/experiments/agentic_cost_eval.py` replays real queries against a real memory dump and compares search shapes and models on quality, latency and cost.

## 0.15.3

Agentic search costs about 5x less. The three search agents now share one cached prompt prefix: the memory dump goes first, oldest memory first, with an explicit cache marker on OpenRouter. The role and the question go after it. In a test with a 130K-token dump, a search fell from $0.034 to $0.006, and median agent latency fell from 2.7s to 1.0s. Recall is unchanged because the model is unchanged.

- New `cache_system` option on `OpenRouterClient.complete()`. It applies only on OpenRouter, so other OpenAI-compatible endpoints get the plain system prompt.
- The agentic eval has a new `--stride N` option. The dataset is grouped by question type, so `--stride 10` samples every type.

## 0.15.2

The dashboard sidebar now shows the server version (for example `CEMS v0.15.2`) under the Logout button, so you can tell which release a server runs.

## 0.15.1

New memories without a `scope` now use the server's `CEMS_DEFAULT_SCOPE` (default `personal`, so nothing changes unless you set it). Set it to `shared` on a single-team server. The MCP tools, the CLI and the Python client now leave `scope` out unless you pass one. The old unused `static/dashboard/` files are gone.

## 0.15.0

New dashboard and memory filters. The `/wiki` dashboard has a new dark look, a sidebar that stays put, a list plus reader for memories, and a filter bar for person, channel, project, tag and category. Filters live in the URL, so you can share a filtered view.

- `GET /api/memory/list` takes a repeatable `tag` (all must match) and `source_ref_prefix`. Filters now also apply when `q` is set.
- New `GET /api/memory/facets?field=tag|source_ref|category&prefix=` returns value counts with the same visibility as the list.
- Search results in the list endpoint now carry their `id` and metadata. Before, `id` came back empty.
- An unknown `scope` value on the list endpoint now means "own plus shared". Before, it skipped the ownership filter.

## 0.14.3

Fixes a server crash loop on fresh images. SQLAlchemy 2.1 maps a bare `postgresql://` URL to the psycopg (v3) driver, which CEMS doesn't ship, so the server died on boot with `ModuleNotFoundError: No module named 'psycopg'`. The sync engine now asks for `postgresql+psycopg2://` explicitly.

## 0.14.2

Reliability release for `/api/memory/search`. A slow LLM provider used to stall searches for 20 to 36 seconds and block other requests on the same worker. Now the optional LLM steps have a time limit, and search falls back to the original query when they run out of time.

### Behavior changes

- **The request flags now really turn LLM steps off.** A request with `enable_query_synthesis=false` gets no query synthesis, and a request with `enable_hyde=false` gets no HyDE. This holds for temporal, preference and aggregation queries too, which previously forced these steps. The HTTP API already defaults both flags to `false`, so default API searches now skip LLM rewriting. Clients that want enriched search must send `true`. Server settings work as before when the request allows the step: `CEMS_ENABLE_FORCED_SYNTHESIS` (default `true`) still forces expansion past `CEMS_ENABLE_QUERY_SYNTHESIS=false`, and the CPU preset still turns it off.
- **Agentic search reports failures.** If no agent completes, `mode=agentic` returns an HTTP 500 error instead of a successful "no memories found". Causes include provider errors, timeouts, no free capacity and empty completions. If some agents succeed, the response includes `partial: true` and `degraded_agents`. An agent that returns an explicit `[]` still means no match.
- Aggregation detection now matches whole phrases only. For example, "call the CEMS system" no longer matches "all the".

### Time limits and fallback

- The optional LLM steps in a search (auto-mode intent, decomposition, synthesis, HyDE) share a total time limit of **2s** per request. They run outside the event loop. Each provider call has a 2s timeout, makes no retries and returns at most 512 tokens.
- If a step times out, fails, has no API key or finds no free capacity, search continues with the original query. Relevance filtering, project ranking, scope and metadata still apply. The logs record the stage, reason and elapsed time for each skipped or failed step. The HTTP response shape for non-agentic search does not change.
- Each process runs at most **4** optional-step LLM calls at once, with no queue. If a request times out or is cancelled while its call is still running, that call keeps its slot until it finishes, so stalled calls cannot pile up.
- Agentic search uses its own process-wide pool of 8 calls and keeps its 10s limit per agent. When the pool is full, requests fail immediately instead of waiting.
- Embedding and database errors still fail the search. They are logged as `Search transport failure`.

### Scope

- The 2s limit covers only the optional LLM steps, not the whole request. Embedding and database time are not included.
- The limits apply per process.
- Maintenance and background jobs keep using the shared client with the SDK's default timeout and retries.
- All of this works with any OpenAI-compatible endpoint. The bounded client keeps the configured base URL, key and model, and still sends OpenRouter-only headers and routing only to openrouter.ai.

### Configuration

New settings. Invalid values (zero, negative, NaN or infinity) fail when the config loads.

| Variable | Default | Meaning |
|---|---|---|
| `CEMS_RETRIEVAL_LLM_BUDGET_SECONDS` | `2.0` | Total time for the optional LLM steps in one search |
| `CEMS_RETRIEVAL_LLM_TIMEOUT_SECONDS` | `2.0` | Provider timeout per call, with no retries |
| `CEMS_RETRIEVAL_LLM_MAX_TOKENS` | `512` | Maximum response tokens for each rewrite |
| `CEMS_RETRIEVAL_LLM_MAX_CONCURRENCY` | `4` | Maximum concurrent optional-step LLM calls per process |

`deploy/docker-compose.yml` passes the budget and timeout settings to the server. On a local GPU model (Ollama), raise them if synthesis keeps timing out.
