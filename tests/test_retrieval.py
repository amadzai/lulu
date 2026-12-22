import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lulu.settings import SettingsError

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel, RecordingFakeEmbeddings
from .sse import ask

HARBOUR = "Which limits does the Harbour rate limiter support?"


@pytest.fixture
def embeddings() -> RecordingFakeEmbeddings:
    return RecordingFakeEmbeddings()


@pytest.fixture
def model() -> RecordingFakeChatModel:
    return RecordingFakeChatModel(replies=["An answer."] * 5)


def rag_client(
    instance: Path,
    model: RecordingFakeChatModel,
    embeddings: RecordingFakeEmbeddings,
    k: int = 1,
    **settings: Any,
) -> TestClient:
    """A client with forced Retrieval. Its index lives beside the Instance, so it survives."""
    change_settings(instance, context_mode="rag", retrieval_k=k, **settings)
    return make_client(model, instance, embeddings=embeddings, cache_dir=instance.parent / "cache")


def prompt_for(client: TestClient, model: RecordingFakeChatModel, question: str) -> str:
    """The answer prompt the model got for this question."""
    ask(client, [{"role": "visitor", "content": question}])
    return str(model.calls[-1][0].content)


def write_buried(note: Path, term: str) -> None:
    """A Note with the term among so many other words that the vectors rank it last."""
    filler = " ".join(f"filler{number}" for number in range(150))
    note.write_text(f"# Buried\n\n{filler} {term} {filler}\n")


def test_forced_retrieval_sends_only_the_matching_chunk(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    client = rag_client(instance, model, embeddings)

    prompt = prompt_for(client, model, HARBOUR)

    assert "token-bucket" in prompt
    for unrelated in ["film cameras", "Tidewater Logistics", "Brightloom", "Kubernetes"]:
        assert unrelated not in prompt


def test_k_sets_how_many_chunks_reach_the_model(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    client = rag_client(instance, model, embeddings, k=3)

    assert prompt_for(client, model, HARBOUR).count("</note>") == 3


def test_a_chunk_carries_its_note_title_heading_path_and_url(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "jobs.md").write_text(
        "---\ntitle: Career\nurl: https://example.com/cv\n---\n"
        "# Jobs\n\n## Acme\n\n### Dates\n\n2015 to 2018, zookeeper.\n\n## Other\n\nNothing.\n"
    )
    client = rag_client(instance, model, embeddings)

    prompt = prompt_for(client, model, "Career jobs at Acme dates")  # words only in the headings

    assert (
        '<note title="Career" section="Jobs &gt; Acme &gt; Dates" url="https://example.com/cv">\n'
        "2015 to 2018, zookeeper.\n</note>"
    ) in prompt


def test_a_retrieved_chunk_is_passed_whole(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    section = "\n".join(f"- telescope number {number}" for number in range(50))
    (instance / "notes" / "hobby.md").write_text(f"# Astronomy\n\n{section}\n")
    client = rag_client(instance, model, embeddings)

    assert section in prompt_for(client, model, "Astronomy telescope number")


@pytest.mark.parametrize("separator", ["\n\n", "\n", ". ", " "])
def test_a_long_section_is_split_without_losing_text(
    instance: Path,
    model: RecordingFakeChatModel,
    embeddings: RecordingFakeEmbeddings,
    separator: str,
) -> None:
    facts = [f"telescope{number}" for number in range(400)]
    (instance / "notes" / "hobby.md").write_text(f"# Astronomy\n\n{separator.join(facts)}\n")

    one_chunk = prompt_for(rag_client(instance, model, embeddings), model, "telescope399")
    all_chunks = prompt_for(rag_client(instance, model, embeddings, k=99), model, "telescope399")

    assert "telescope399" in one_chunk
    assert "telescope0" not in one_chunk
    assert set(facts) <= set(re.findall(r"telescope\d+", all_chunks))


@pytest.mark.parametrize(
    "code",
    [
        "```sh\n# install the zeppelin\nmake zeppelin\n```",
        "```install the zeppelin```",  # inline code, although it starts like a code block
        "- ```sh\n  # install the zeppelin\n  ```",
    ],
)
def test_code_does_not_disturb_the_headings_around_it(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings, code: str
) -> None:
    (instance / "notes" / "setup.md").write_text(f"# Setup\n\n{code}\n\n## Later\n\nRest.\n")
    client = rag_client(instance, model, embeddings)

    prompt = prompt_for(client, model, "install the zeppelin setup")

    assert f'section="Setup">\n{code}\n</note>' in prompt


def test_underlined_headings_count_as_headings(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "jobs.md").write_text("Career\n===\n\nAcme\n---\n\nZookeeper.\n")
    client = rag_client(instance, model, embeddings)

    prompt = prompt_for(client, model, "Career Acme zookeeper")

    assert 'section="Career &gt; Acme">\nZookeeper.\n</note>' in prompt


def test_a_heading_without_text_is_still_found(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "talks.md").write_text("# Talks\n\n## Zeppelin conference\n\n## Other\n")
    client = rag_client(instance, model, embeddings)

    assert "Zeppelin conference" in prompt_for(client, model, "Zeppelin conference talks")


def test_a_note_without_headings_is_found(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "pets.md").write_text("A parrot called Zeppelin.\n")
    client = rag_client(instance, model, embeddings)

    assert "A parrot called Zeppelin." in prompt_for(client, model, "parrot called Zeppelin")


def test_retrieval_searches_with_the_latest_turn(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    client = rag_client(instance, model, embeddings)

    ask(
        client,
        [
            {"role": "visitor", "content": "Does Test Owner restore old film cameras?"},
            {"role": "assistant", "content": "Yes, they restore old film cameras."},
            {"role": "visitor", "content": HARBOUR},
        ],
    )

    prompt = str(model.calls[-1][0].content)
    assert "token-bucket" in prompt
    assert "film cameras" not in prompt


def test_an_exact_term_finds_its_note_when_the_vectors_miss_it(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    write_buried(instance / "notes" / "errors.md", "ERR-4012")
    client = rag_client(instance, model, embeddings, k=2)
    question = "What did Test Owner do about ERR-4012?"

    assert "ERR-4012" in prompt_for(client, model, question)


@pytest.mark.parametrize("question", ["Where is it from?", 'Where is it from? 🎉 "* ('])
def test_a_chunk_only_the_vectors_find_still_comes_back(
    instance: Path,
    model: RecordingFakeChatModel,
    embeddings: RecordingFakeEmbeddings,
    question: str,
) -> None:
    (instance / "notes" / "origin.md").write_text("# Origin\n\nWhere it is from: a barn.\n")
    client = rag_client(instance, model, embeddings)

    assert "from: a barn" in prompt_for(client, model, question)


@pytest.mark.parametrize("question", ["What of Harbour's?", "Is it Python/Harbour?"])
def test_a_name_joined_to_other_text_is_still_an_exact_term(
    instance: Path,
    model: RecordingFakeChatModel,
    embeddings: RecordingFakeEmbeddings,
    question: str,
) -> None:
    filler = "it is what of " * 50  # what the vectors prefer for these questions
    for number in range(3):
        (instance / "notes" / f"filler{number}.md").write_text(f"# Filler {number}\n\n{filler}\n")
    client = rag_client(instance, model, embeddings, k=2)

    assert "token-bucket" in prompt_for(client, model, question)


def test_the_vectors_best_chunk_keeps_its_place_beside_keyword_matches(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "origin.md").write_text("# Origin\n\nWhere it is from: a barn.\n")
    for name in ["one", "two"]:
        write_buried(instance / "notes" / f"{name}.md", "zeppelin")
    client = rag_client(instance, model, embeddings, k=2)

    prompt = prompt_for(client, model, "Where is it from, the zeppelin?")

    assert "from: a barn" in prompt
    assert "zeppelin" in prompt


def test_a_version_is_matched_as_a_whole(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    (instance / "notes" / "origin.md").write_text("# Origin\n\nWhere it is from: a barn.\n")
    # Every word of "v2.1" is in the first Note too, and more often.
    (instance / "notes" / "a.md").write_text("# Release\n\nBuild v2.3 has 1 fix, 1 test.\n")
    (instance / "notes" / "b.md").write_text("# Release\n\nBuild v2.1 has 3 fix, 3 test.\n")
    client = rag_client(instance, model, embeddings, k=2)

    assert "Build v2.1 has" in prompt_for(client, model, "Where is it from, v2.1?")


def test_an_exact_term_is_found_beside_notes_the_vectors_cannot_tell_apart(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    for number in range(4):
        same_text = (
            f"---\nurl: https://example.com/{number}\ntitle: Copy\n---\nTest Owner did it.\n"
        )
        (instance / "notes" / f"copy{number}.md").write_text(same_text)
    write_buried(instance / "notes" / "errors.md", "ERR-4012")
    client = rag_client(instance, model, embeddings, k=2)

    assert "ERR-4012" in prompt_for(client, model, "What did Test Owner do about ERR-4012?")


def test_a_name_with_accents_is_found_however_they_are_encoded(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    write_buried(instance / "notes" / "people.md", "Jos\u00e9phine")
    client = rag_client(instance, model, embeddings, k=2)

    # e followed by a combining accent, as some systems send it
    assert "phine" in prompt_for(client, model, "Did Test Owner meet Jose\u0301phine?")


def test_reindexing_embeds_only_the_edited_note(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    rag_client(instance, model, embeddings)
    assert len(embeddings.embedded) == 5  # one per section with text in the sample Notes
    after_edit = RecordingFakeEmbeddings()
    (instance / "notes" / "stack.md").write_text("# Stack\n\nTest Owner now writes Zig.\n")

    client = rag_client(instance, model, after_edit)

    [embedded] = after_edit.embedded
    assert "Zig" in embedded
    assert "now writes Zig" in prompt_for(client, model, "What does Test Owner's stack use, Zig?")
    everything = prompt_for(
        rag_client(instance, model, RecordingFakeEmbeddings(), k=99), model, "stack"
    )
    assert "Kubernetes" not in everything  # the old version of the Note is gone


def test_reindexing_unchanged_notes_adds_nothing_twice(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    rag_client(instance, model, embeddings)

    client = rag_client(instance, model, embeddings, k=99)

    assert prompt_for(client, model, HARBOUR).count("</note>") == 5


def test_reindexing_removes_a_deleted_note(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    rag_client(instance, model, embeddings)
    (instance / "notes" / "projects" / "harbour.md").unlink()

    client = rag_client(instance, model, embeddings, k=99)

    prompt = prompt_for(client, model, HARBOUR)
    assert "token-bucket" not in prompt
    assert "Kubernetes" in prompt


def test_reindexing_keeps_the_keywords_in_step_with_the_notes(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    edited, deleted = instance / "notes" / "edited.md", instance / "notes" / "deleted.md"
    write_buried(edited, "nothing")
    deleted.write_text("# ERR-4012\n\nERR-4012 is ERR-4012.\n")
    assert "ERR-4012 is" in prompt_for(rag_client(instance, model, embeddings), model, "ERR-4012")
    write_buried(edited, "ERR-4012")
    deleted.unlink()

    client = rag_client(instance, model, embeddings)

    assert "filler1 " in prompt_for(client, model, "What is it about ERR-4012?")


def test_an_index_file_without_keywords_gets_them_on_the_next_update(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    write_buried(instance / "notes" / "errors.md", "ERR-4012")
    rag_client(instance, model, embeddings)
    with closing(sqlite3.connect(instance.parent / "cache" / "index.db")) as db, db:
        # As in files from before Hybrid search: chunks, but no keywords for them.
        db.execute("DELETE FROM keyword WHERE hash IN (SELECT hash FROM chunk)")
    embeddings.embedded.clear()

    client = rag_client(instance, model, embeddings, k=2)

    assert "ERR-4012" in prompt_for(client, model, "What did Test Owner do about ERR-4012?")
    assert embeddings.embedded == []


def test_stuffing_builds_no_search_index(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    cache_dir = instance.parent / "cache"

    make_client(model, instance, embeddings=embeddings, cache_dir=cache_dir)

    assert embeddings.embedded == []
    assert not cache_dir.exists()


def test_a_damaged_index_stops_startup_with_a_clear_message(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    cache_dir = instance.parent / "cache"
    cache_dir.mkdir()
    (cache_dir / "index.db").write_text("not a database" * 100)

    with pytest.raises(SettingsError, match="Cannot build the search index at .*index.db"):
        rag_client(instance, model, embeddings)
