# lulu

A self-hosted chatbot that answers Visitors' questions about one Owner, from the Owner's own notes.

## People

**Owner**:
The one person a lulu instance answers questions about, and who runs that instance.
_Avoid_: User, subject, persona

**Visitor**:
Someone chatting with an Owner's lulu instance.
_Avoid_: User, client

## Facts

**Knowledge base**:
The Owner's folder of Notes; the only source of facts the bot may use.
_Avoid_: Corpus, vault, kb

**Note**:
One markdown file in the Knowledge base.
_Avoid_: Document, page

## Answering

**Context mode**:
How a reply gets its facts from the Knowledge base: Stuffing or Retrieval.
_Avoid_: RAG mode

**Stuffing**:
The Context mode where the whole Knowledge base goes into the prompt.
_Avoid_: CAG, full context, long context

**Retrieval**:
The Context mode where only the chunks found by search go into the prompt.
_Avoid_: RAG mode

**Hybrid search**:
The Retrieval search method that merges vector and keyword (BM25) results. Names a search method only, never the choice between Stuffing and Retrieval.
_Avoid_: Hybrid RAG, hybrid mode

**Input guard**:
The check every Visitor message passes before any answer, sorting it as on-topic, off-topic or an injection attempt.
_Avoid_: Filter, moderation

**Decline**:
The fixed reply, set by the Owner, that an off-topic message or an injection attempt gets instead of an answer.
_Avoid_: Refusal, rejection

**Unknown answer**:
A reply that says the assistant does not know, because the Knowledge base does not hold the answer.
_Avoid_: Fallback, no-answer

**Resting**:
What the chat does once the day's spend reaches the Owner's daily budget: it gives a fixed reply, without calling the model, until the next UTC day.
_Avoid_: Offline, paused

## Running

**Instance**:
One running lulu, configured for one Owner from that Owner's settings, Knowledge base and eval questions.
_Avoid_: Tenant, deployment, bot
