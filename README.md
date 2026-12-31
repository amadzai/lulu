<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-dark.png">
  <img src="docs/assets/lockup-light.png" alt="lulu" width="420">
</picture>

**A personal chatbot that switches from stuffing to RAG.**

[How it switches](#stuffing-or-rag) • [Features](#features) • [Quick start](#quick-start) • [Make it yours](#make-it-yours) • [Documentation](#documentation)

</div>

lulu is a self-hosted chat API that answers questions about one person: you. You write markdown notes about your work, and visitors to your site ask about them. When your notes don't hold the answer, lulu says so. When someone asks about hiring or reaching you, it gives your contact link.

> [!NOTE]
> lulu is the API only. You bring the chat UI, and the [API reference](docs/reference.md#api) has what you need to build one.

## Stuffing or RAG

There are two ways to give a model your notes:

- **Stuffing** puts all of them in every prompt. Nothing gets missed by a search, but long notes cost more.
- **Retrieval** (RAG) searches them and sends only the best matches. The prompt stays small, but the search can miss something.

lulu measures your notes when it starts and picks for you: Stuffing while they are small, Retrieval once they pass a threshold you can change. [How lulu works](docs/how-it-works.md) explains the choice and shows how both scored.

## Features

- **Plain markdown:** a folder of notes is the only source of facts.
- **Hybrid search:** Retrieval merges vector and keyword search. Both run inside lulu, with no database server.
- **Input guard:** off-topic questions and attempts to change the rules get a fixed reply.
- **Cost control:** a daily budget, a rate limit per visitor and length limits.
- **Bot protection:** an allowed-sites check and optional Cloudflare Turnstile.
- **Private by default:** messages are not saved unless you turn it on.
- **Eval:** your own questions, scored with both Stuffing and Retrieval.

## Quick start

This runs lulu with the notes of a made-up person, Test Owner. You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an [Anthropic API key](https://platform.claude.com/settings/keys).

1. Get the code and install it:

   ```sh
   git clone https://github.com/amadzai/lulu.git
   cd lulu
   uv sync
   ```

2. Start lulu:

   ```sh
   export MODEL_API_KEY=...
   uv run lulu serve --instance examples/sample-owner
   ```

3. In a second terminal, ask a question:

   ```sh
   curl -N http://localhost:8000/chat \
     -H 'Content-Type: application/json' \
     -d '{"turns": [{"role": "visitor", "content": "What does Test Owner work on?"}]}'
   ```

The answer arrives in pieces as `text` events, and the last event says how it ended:

```
event: done
data: {"kind": "answered"}
```

If the kind is `error`, the terminal that runs lulu shows why.

### With Docker

Docker Compose runs the same sample, so you don't need uv. In the `lulu` folder, copy the example file and add your key as `MODEL_API_KEY`. Git ignores `.env`, so your key stays out of the repo.

```sh
cp .env.example .env
```

Then start it, and ask the same question as in step 3:

```sh
docker compose up --build
```

The build downloads the embedding model from Hugging Face. If it stops with `429 Too Many Requests`, Hugging Face is limiting your network: try again later, or use the steps above, which don't download the model while your notes are small.

## Make it yours

1. Copy the sample. Git ignores the `instance` folder, so your notes stay out of the repo.

   ```sh
   cp -r examples/sample-owner instance
   ```

2. Replace the files in `instance/notes` with your own. Any `.md` file counts, in subfolders too. A note can start with a title and a link, both optional:

   ```markdown
   ---
   title: Harbour
   url: https://example.com/harbour
   ---

   Harbour is a rate limiter for Go services.
   ```

3. Edit `instance/settings.yaml`: names, contact link, suggested questions and the fixed replies. Add your site to `allowed_origins` so that its pages can call lulu. The reference lists [every setting](docs/reference.md#settings).

4. Start it:

   ```sh
   uv run lulu serve
   ```

   Or with Docker:

   ```sh
   LULU_INSTANCE_DIR=./instance docker compose up --build
   ```

5. Write your own questions in `instance/eval.yaml` and [run the eval](docs/eval.md) to check the answers.

> [!IMPORTANT]
> Visitors can get lulu to repeat anything in your notes. Write down only what you would publish, and keep API keys in environment variables.

Before you put lulu online, turn on the protection described in the [deploy guide](docs/deploy.md#settings-for-a-public-instance).

## Commands

Put `uv run` in front of each one.

| Command | What it does |
| --- | --- |
| `lulu serve` | Runs the chat API. |
| `lulu index` | Shows the size of your notes and whether lulu uses Stuffing or Retrieval. |
| `lulu eval` | Asks the real model your eval questions. This costs money. |
| `lulu export` | Prints saved messages. |

## Documentation

- [How lulu works](docs/how-it-works.md): what happens to a question, the switch, search, caching and eval results.
- [Reference](docs/reference.md): every setting, command option and API event.
- [Eval](docs/eval.md): write questions about yourself and score the answers.
- [Deploy to Fly.io](docs/deploy.md): put lulu on your own subdomain.
- [Glossary](GLOSSARY.md): the words this project uses, such as Owner, Visitor and Note.
