# How lulu works

This page explains what happens to a question, and why lulu has two ways to answer it. For exact settings and API details, see the [reference](reference.md). Capitalised words such as Visitor and Note are in the [glossary](../GLOSSARY.md).

## From question to answer

```mermaid
flowchart LR
    Q[Question] --> P[Protection]
    P --> G[Input guard]
    G -->|off-topic or injection| D[Decline]
    G -->|on-topic| C{Context mode}
    C -->|small| S[Stuffing: all Notes]
    C -->|large| R[Retrieval: best parts]
    S --> A[Answer]
    R --> A
```

1. **Protection** needs no model. It checks the site, the rate limit, Turnstile (Cloudflare's bot check), the message length and the daily budget.
2. **The input guard** is a first, small model call. It sorts the message as on-topic, off-topic or an injection attempt. It never sees the Notes, so nobody can get them out of it.
3. **The Context mode** decides which facts go into the prompt.
4. **The answer** is a second model call, told to use only those facts. If they don't hold the answer, it says that it doesn't know. It offers the contact link only for questions about hiring, working with or contacting the Owner.

A declined message stops after the first call. Its reply is fixed text from the settings, so the model has no say in it.

## Stuffing or Retrieval

The model knows nothing about the Owner, so the facts must be in the prompt.

| | In the prompt | Strength | Weakness |
| --- | --- | --- | --- |
| **Stuffing** | Every Note | No search, so no fact is missed on the way | Cost and time grow with the Notes |
| **Retrieval** | The parts of Notes that match the question | The prompt stays small | A bad search loses the answer |

A small Knowledge base doesn't need search. Anthropic says you can put the whole knowledge base in the prompt when it is smaller than 200,000 tokens [[1]](#sources). A 2024 paper reports that preloading all documents can match or beat retrieval when they are of a manageable size [[2]](#sources).

A large one does, so lulu switches. Claude Projects does something similar: it turns retrieval on when a project nears the context limit, and can turn it off again [[3]](#sources).

### Where lulu switches

By default, lulu uses Retrieval once the Notes reach an estimated 50,000 tokens. It chooses once, at startup, so restart it after you change Notes.

The 50,000 is a cautious default, not a measured best value. It sits well under Anthropic's figure because lulu pays for the Notes on every answer. It also keeps clear of 100,000 tokens, above which Claude Haiku 5.5, the default model, costs five times as much [[4]](#sources). Use the [eval](eval.md) to find your own number, or set `context_mode` to force one mode.

The estimate is the size in bytes divided by 2, so it needs no API call. English Notes measured 2.2 to 3.0 bytes per token [[5]](#sources), so lulu switches a little early, at about 33,000 to 45,000 real tokens.

A model could also choose for each question, as in the Self-Route method [[6]](#sources). lulu doesn't, to avoid an extra model call per message.

## How Retrieval finds facts

**Preparing the Notes.** lulu cuts each Note at its headings into chunks. It cuts a section again if it is too long for the embedding model, which reads 512 tokens [[7]](#sources). The embedding model then turns each chunk, with its title and headings, into a vector: 384 numbers that stand for its meaning [[7]](#sources). It runs inside lulu, so it needs no API key. It is an English model [[7]](#sources), so expect worse results with other languages.

Everything goes into one SQLite file. When a Note changes, lulu embeds only the new chunks. You can delete the file, because lulu rebuilds it from the Notes.

**Searching.** Hybrid search ranks the chunks in two ways:

- **By meaning**, comparing the question's vector with each chunk's. "Where did they work?" can find "Employment history", although they share no words.
- **By words**, with BM25, a ranking formula built into SQLite's full-text search [[8]](#sources). It suits exact names and technical terms, which vectors can miss [[1]](#sources).

A chunk scores 1 divided by its place in each ranking, and the two scores add up. Second by meaning and first by words gives 0.5 + 1 = 1.5. Third by meaning and absent by words gives 0.33. The best four chunks (`retrieval_k`) go into the prompt.

In Anthropic's tests, adding word search to search by meaning cut failed searches from 3.7% to 2.9%. Reranking, where a second model re-sorts the results, cut them to 1.9% [[1]](#sources). Their setup isn't lulu's: a model wrote the context for each chunk, while lulu uses the title and headings. lulu has no reranking.

**Where it is weak:**

- **Follow-ups.** Only the latest message is searched. "What about the second one?" gives the search little to match, although the model does see the earlier turns.
- **Full lists.** "List every project" can need more than four chunks. lulu tells the model that it sees only part of the Notes, so it should say there may be more.

## Prompt caching

Caching makes Stuffing cheaper. Every answer prompt starts with the same rules and Notes, and Anthropic can keep that part for 5 minutes. Each use restarts the timer at no extra cost [[9]](#sources). All Visitors share it, because the conversation comes after it.

With Claude Haiku 5.5 [[4]](#sources):

| Input | Per million tokens | 5,000 tokens of rules and Notes |
| --- | --- | --- |
| Not cached | $0.10 | $0.0005 |
| Written to the cache | $0.125 | $0.000625 |
| Read from the cache | $0.01 | $0.00005 |

A quiet chat pays 25% more for this part, because each question writes a cache that expires unused. One question within the 5 minutes more than makes up for three of those. To turn caching off, set `prompt_caching: false`.

lulu asks for caching only with Stuffing and Anthropic models. With Retrieval, the prompt changes with every question. Claude Haiku 5.5 also doesn't cache prompts under 512 tokens [[9]](#sources).

## How the two modes score

`lulu eval` asks each question three times per mode, and all three replies must pass. Results with Claude Haiku 5.5 on 2026-12-31 [[10]](#sources):

| Owner | Questions | Stuffing | Retrieval |
| --- | --- | --- | --- |
| The sample | 19 | 19 passed | 17 passed |
| A real one, about 3,000 tokens of Notes | 33 | 33 passed | 23 passed |

On the real Instance, the search missed 11 of 40 facts. This supports Stuffing for small Notes, and it is a warning for large ones: near the threshold, run the eval before you rely on Retrieval. If it misses facts, first add a Note that gives an overview, such as a list of all projects. Then try a higher `retrieval_k`.

These are two small sets of questions, so read them as an example, not a benchmark.

## Sources

Web pages were checked on 2026-12-31.

1. Anthropic, [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval). The failure rates are for the top 20 chunks.
2. Chan et al., [Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks](https://arxiv.org/abs/2412.15605).
3. Claude Help Center, [Retrieval augmented generation (RAG) for projects](https://support.claude.com/en/articles/11473015-retrieval-augmented-generation-rag-for-projects).
4. Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing).
5. Our own measurement with Anthropic's token counter on the sample Notes, lulu's prompts and its docs, 2026-12-24.
6. Li et al., [Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach](https://arxiv.org/abs/2407.16833).
7. BAAI, [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5).
8. SQLite, [FTS5](https://sqlite.org/fts5.html), section "The bm25() function".
9. Anthropic, [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).
10. Our own runs of `lulu eval`. The sample Owner's questions are in [`eval.yaml`](../examples/sample-owner/eval.yaml), so you can repeat that one.
