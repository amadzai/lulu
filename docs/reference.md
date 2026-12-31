# Reference

- [Settings](#settings)
- [Environment variables](#environment-variables)
- [Commands](#commands)
- [Files](#files)
- [API](#api)

## Settings

Settings live in `settings.yaml` in the Instance folder. lulu reads them at startup and stops with a message if a key is unknown, missing or invalid. For a complete file, see the [sample](../examples/sample-owner/settings.yaml).

### Identity and replies

| Key | Default | Meaning |
| --- | --- | --- |
| `owner_name` | required | The person the assistant answers questions about. |
| `assistant_name` | required | What the assistant calls itself. |
| `personality` | none | How the assistant talks, in your own words, such as "You are a cheerful parrot. Keep it casual." It changes the tone, not the facts. When unset, the assistant is friendly and plain. |
| `contact.label` | required | Text of the contact link. |
| `contact.url` | required | Where the contact link goes. `mailto:` works. The assistant gives the link only for questions about hiring, working with or contacting the Owner. |
| `suggested_questions` | `[]` | Questions for the UI to offer. |
| `decline_message` | required | The reply to an off-topic message or an injection attempt. |
| `resting_message` | required | The reply once the daily budget is used up. |
| `decline_topics` | `[]` | Topics to decline even when they are about the Owner. |

### Knowledge base and answers

| Key | Default | Meaning |
| --- | --- | --- |
| `knowledge_base` | `notes` | Folder of Notes, inside the Instance folder. |
| `context_mode` | `auto` | `auto` chooses by size, `stuff` forces Stuffing, `rag` forces Retrieval. |
| `stuffing_threshold_tokens` | `50000` | With `auto`, lulu uses Retrieval from this estimated size up. |
| `retrieval_k` | `4` | Chunks per question with Retrieval. |
| `prompt_caching` | `true` | Caches the prompt with Stuffing. Only affects the `anthropic` provider. |

### Protection

| Key | Default | Meaning |
| --- | --- | --- |
| `allowed_origins` | `[]` | Sites that may use the chat, such as `https://example.com`: lower case, no path or trailing slash. When empty, lulu doesn't check the site, but browsers don't let pages on other origins read the replies. |
| `client_ip_header` | none | Header that holds the Visitor's IP address. Set it only behind a proxy that overwrites it, or Visitors can fake their address. |
| `turnstile.site_key` | none | Turns on Cloudflare Turnstile. Needs `TURNSTILE_SECRET_KEY`. |

### Limits

| Key | Default | Meaning |
| --- | --- | --- |
| `limits.message_chars` | `500` | Longest Visitor message, in characters. |
| `limits.turns` | `6` | Most turns that reach the model, counted from the latest. If the oldest of those is from the assistant, it is dropped too, so a UI should send full history and let lulu cut it. |
| `limits.max_tokens` | `1000` | Most tokens the model may write per call, thinking included. |
| `limits.messages_per_minute` | `10` | Requests per IP address per minute, or per /64 network for IPv6. A request that fails a later check usually counts too. |
| `limits.daily_budget_usd` | `1` | Model spend per UTC day, in dollars, before the chat rests. |

lulu works out spend from `prices`, not from your provider's bill. A request that has started always finishes, so the total can end slightly over the budget. Set a spending limit with your provider too.

### Logging

| Key | Default | Meaning |
| --- | --- | --- |
| `message_logging` | `off` | Which messages to save, with their replies: `off`, `unanswered` (kinds `unknown` and `declined`) or `all`. |
| `log_retention_days` | `30` | Days until logs and saved messages are deleted, at most 3650. |
| `langsmith_tracing` | `false` | Sends whole conversations to LangSmith. Needs `LANGSMITH_API_KEY`. |

lulu always logs the time, kind, guard result, Context mode, tokens, cost and duration of each request. That log, in the data folder, holds no message text and no IP address. The terminal output is separate: it shows the IP address each request came from, which is the proxy's if you run behind one. If you save messages or turn on tracing, tell your Visitors, because `/config` doesn't.

### Model

| Key | Default | Meaning |
| --- | --- | --- |
| `model.provider` | `anthropic` | A provider name that LangChain knows. |
| `model.name` | `claude-haiku-5-5` | The provider's model ID. It must have an entry in `prices`. |
| `model.effort` | none | How much the model thinks: `low`, `medium`, `high`, `xhigh` or `max`. When unset, the provider decides. Not every model accepts it. |

#### Use another provider

lulu has only been run with Anthropic, so treat this as untested. For OpenRouter, for example:

1. Install the provider's LangChain package: `uv add langchain-openrouter`.
2. Put your key for that provider in `MODEL_API_KEY`.
3. In `settings.yaml`, set `model.provider` to `openrouter`, `model.name` to the provider's model ID, and add that ID to [`prices`](#prices). Remove `model.effort` unless you know the model accepts it.
4. [Run the eval](eval.md). The model must support structured output, which the input guard uses.

Prompt caching is only switched on for `anthropic`, so Stuffing can cost more elsewhere, even with Claude models.

### Prices

`prices` is required. It maps each model ID to what it costs, in dollars per million tokens:

| Key | Default | Meaning |
| --- | --- | --- |
| `input_per_mtok` | required | Input that is not cached. |
| `output_per_mtok` | required | Output. |
| `cache_write_per_mtok` | required | Input written to the cache. Use the input price if your model has no separate one. |
| `cache_read_per_mtok` | required | Input read from the cache. Same rule. |
| `long_prompt` | none | The same four prices for longer prompts, plus `above_tokens`, the size above which they apply to the whole call. |

## Environment variables

Secrets come only from the environment.

| Variable | Needed |
| --- | --- |
| `MODEL_API_KEY` | Always. The API key of the provider in `model.provider`. |
| `TURNSTILE_SECRET_KEY` | With `turnstile`. |
| `LANGSMITH_API_KEY` | With `langsmith_tracing`. |

With Docker Compose, put them in a `.env` file next to `compose.yaml`. Every variable in that file reaches lulu. Compose mounts the folder in `LULU_INSTANCE_DIR`, by default the sample.

## Commands

| Command | What it does | Options |
| --- | --- | --- |
| `lulu serve` | Runs the API. | `--instance`, `--cache`, `--data`, `--host`, `--port` |
| `lulu index` | Prints the estimated size and the Context mode. With Retrieval, it also updates the search index. | `--instance`, `--cache` |
| `lulu eval` | Runs the [eval](eval.md). | `--instance`, `--cache` |
| `lulu export` | Prints saved messages. | `--data` |

| Option | Environment variable | Default | Meaning |
| --- | --- | --- | --- |
| `--instance` | `LULU_INSTANCE` | `instance` | Instance folder. |
| `--cache` | `LULU_CACHE` | `cache` | Search index and embedding model. Safe to delete. |
| `--data` | `LULU_DATA` | `data` | Logs, saved messages and the budget counter. |
| `--host` | none | `127.0.0.1` | Address to listen on. |
| `--port` | none | `8000` | Port to listen on. |

Run one `lulu serve` process per Instance. The rate limit and part of the budget count live in its memory.

## Files

| Path in the Instance folder | Holds |
| --- | --- |
| `settings.yaml` | The settings above. |
| `notes/` | Notes: every `.md` file, in subfolders too. |
| `eval.yaml` | The [eval questions](eval.md#question-set). Only `lulu eval` reads it. |

A Note can start with YAML frontmatter. lulu reads two keys and ignores the rest:

| Key | Default | Meaning |
| --- | --- | --- |
| `title` | the file name | The Note's name. |
| `url` | none | A link the assistant can give when it mentions the Note. |

## API

### `GET /config`

The settings a chat UI needs. It never returns secrets.

```json
{
  "assistant_name": "Pip",
  "owner_name": "Test Owner",
  "suggested_questions": ["What does Test Owner work on?"],
  "contact": {"label": "Email Test Owner", "url": "mailto:owner@example.com"},
  "limits": {"message_chars": 500, "turns": 6},
  "turnstile_site_key": "your-site-key"
}
```

`turnstile_site_key` is there only when Turnstile is on.

### `POST /chat`

Send the conversation so far, oldest turn first. lulu doesn't remember earlier requests, so the UI keeps the conversation.

```json
{
  "turns": [
    {"role": "visitor", "content": "What is Harbour?"},
    {"role": "assistant", "content": "Harbour is a rate limiter for Go services."},
    {"role": "visitor", "content": "Where does it keep its counters?"}
  ]
}
```

- `role` is `visitor` or `assistant`, and the last turn must be from the `visitor`.
- `content` can't be empty. Very long assistant turns are cut.

| Header | Needed | Meaning |
| --- | --- | --- |
| `Content-Type` | always | `application/json` |
| `X-Turnstile-Token` | when Turnstile is on | A new token for every request. [Cloudflare's tokens](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/) are for single use and expire after 5 minutes. |
| `X-Conversation-ID` | no | Groups the saved messages of one conversation when `message_logging` is `all`. 1 to 64 letters, digits, hyphens or underscores. |

#### Events

The reply is a stream of [Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) with status 200. The browser's `EventSource` can't send a POST, so read the stream from `fetch`.

```
event: text
data: {"text": "It keeps them in "}

event: text
data: {"text": "Redis."}

event: done
data: {"kind": "answered"}
```

- `text` holds the next piece of the reply. Join the pieces and show them as markdown. The model wrote them, so sanitise the HTML you make from them.
- `done` comes once, last. If the stream ends without it, the connection broke.
- Ignore lines that start with `:`. They keep a slow connection open.

| `kind` | Meaning |
| --- | --- |
| `answered` | A normal answer. |
| `unknown` | The Notes don't hold the answer. The UI can offer `contact` from `/config` here. |
| `declined` | Off-topic or an injection attempt. The text is `decline_message`, and the event also has `suggested_questions`. |
| `rate_limited` | Too many messages in the last minute. The text asks the Visitor to wait. |
| `resting` | The daily budget is used up until the next UTC day. Close to the limit it can also be brief, because running requests reserve their highest possible cost. The text is `resting_message`. |
| `error` | Something failed. The text ends with an apology, sometimes after part of an answer. |

Every kind comes with text to show, so a UI can treat them all alike.

#### Errors

A rejected request gets one of these statuses and no stream. The body is `{"detail": "..."}`, except for a body over 256 KB, which gets plain text.

| Status | Cause |
| --- | --- |
| 403 | The site is not in `allowed_origins`, or the Turnstile check failed. A page on a site that isn't allowed sees only a network error, because the browser blocks the request first. |
| 413 | A Visitor message is longer than `limits.message_chars`, or the body is over 256 KB. |
| 422 | The body is not valid, or the conversation ID isn't while `message_logging` is `all`. |
| 503 | Cloudflare could not check the Turnstile token. |
