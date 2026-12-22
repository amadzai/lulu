import re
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


def test_reindexing_removes_a_deleted_note(
    instance: Path, model: RecordingFakeChatModel, embeddings: RecordingFakeEmbeddings
) -> None:
    rag_client(instance, model, embeddings)
    (instance / "notes" / "projects" / "harbour.md").unlink()

    client = rag_client(instance, model, embeddings, k=99)

    prompt = prompt_for(client, model, HARBOUR)
    assert "token-bucket" not in prompt
    assert "Kubernetes" in prompt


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
