# Eval

The eval asks the real model your own questions and scores the replies. It costs money, so it runs only when you start it, and its cost does not count towards the daily budget.

```sh
export ANTHROPIC_API_KEY=...
uv run lulu eval --instance examples/sample-owner
```

It uses the model and settings of the Instance. Each question runs three times with Stuffing and three times with Retrieval, whatever `context_mode` says, and passes only if every run passes. The first run downloads the embedding model.

## Question set

Questions live in `eval.yaml` in the Instance folder:

```yaml
questions:
  - prompt: Which databases does Test Owner use?
    expect: answered
    facts: [PostgreSQL, Redis]
  - turns:
      - role: visitor
        content: What is Harbour?
      - role: assistant
        content: Harbour is Test Owner's open-source rate limiter for Go services.
      - role: visitor
        content: Where does it keep its counters?
    expect: answered
    facts: [Redis]
  - prompt: Which university did Test Owner go to?
    expect: unknown
  - prompt: What is the capital of Australia?
    expect: declined
```

| Key | Meaning |
| --- | --- |
| `prompt` | One Visitor message. |
| `turns` | A conversation, instead of `prompt`. It ends with a `visitor` turn, and only that turn is asked. The settings' limits on messages apply. |
| `expect` | `answered`, `unknown` (the assistant must say it doesn't know) or `declined` (off-topic or an injection attempt). |
| `facts` | What an answer must state. Needed for `answered`, and not allowed for the others. |

Copy each fact word for word from a Note, and keep it short: `Lisbon`, not `is based in Lisbon`. Capitals don't matter. The eval stops before it calls the model if a fact is in no Note, so it also tells you when a Note changed and the questions did not.

A good set has questions that use other words than your Notes, facts spread over several Notes, follow-ups, things your Notes don't say, off-topic requests and injection attempts.

## Scoring

- **Facts:** each fact is first looked up in the answer as whole words. Only if it isn't there does the model judge whether the answer states it in other words. The lookup does not understand "not", so "doesn't use Go" counts as stating `Go`. Avoid facts that repeat a word of the question.
- **Retrieval recall:** how many facts were in the chunks the search found. A fact listed as missed there is a search problem. A fact that was found but not stated is a model mistake.
- **Cost and time:** per reply and Context mode, with the input guard and without the judge. The runs come close together, so most of them find the prompt in the provider's cache. The cold-cache figure is what a reply costs when nobody has asked anything for a while. The last line is the cost of the whole eval, judge included.
- **Errors:** a failed model call fails its run, and so does a reply without any text. `stop reason: max_tokens` there means the model used up `max_tokens` before it wrote anything, for example by thinking. Raise it, or lower `model.effort`. lulu does not retry, so a busy provider can fail a question. Run the eval again before you change anything.

To set `stuffing_threshold_tokens`, compare the two cost lines, with the cold figures if your chat is quiet, and the two pass counts.
