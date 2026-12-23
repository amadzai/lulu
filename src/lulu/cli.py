"""Command line: `lulu serve`, `lulu index`, `lulu eval` and `lulu export`."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import uvicorn

from .answering.context_mode import choose_context_mode
from .answering.prompt import format_knowledge_base
from .api.app import DEFAULT_CACHE, create_app
from .evaluation.evaluate import evaluate
from .knowledge.notes import load_knowledge_base
from .knowledge.search_index import build_search_index
from .settings import SettingsError, load_settings
from .storage.export import format_messages
from .storage.store import STORE_FILE, SqliteStore

INSTANCE_ENV = "LULU_INSTANCE"
DEFAULT_INSTANCE = "instance"
DATA_ENV = "LULU_DATA"
DEFAULT_DATA = "data"
CACHE_ENV = "LULU_CACHE"


def _add_folder(
    parser: argparse.ArgumentParser, flag: str, env: str, default: str, use: str
) -> None:
    parser.add_argument(
        flag,
        type=Path,
        default=Path(os.environ.get(env, default)),
        help=f"{use} (default: ${env} or ./{default})",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lulu")
    commands = parser.add_subparsers(required=True)
    serve = commands.add_parser("serve", help="run the chat API")
    serve.set_defaults(run=_serve)
    index = commands.add_parser(
        "index", help="report the Context mode, and build the search index if it needs one"
    )
    index.set_defaults(run=_index)
    evaluation = commands.add_parser(
        "eval", help="ask the real model the Instance's eval questions; this costs money"
    )
    evaluation.set_defaults(run=_eval)
    export = commands.add_parser("export", help="print the saved messages")
    export.set_defaults(run=_export)
    for command in (serve, index, evaluation):
        _add_folder(command, "--instance", INSTANCE_ENV, DEFAULT_INSTANCE, "Instance folder")
        _add_folder(
            command,
            "--cache",
            CACHE_ENV,
            DEFAULT_CACHE,
            "folder for the search index and the embedding model; safe to delete",
        )
    for command in (serve, export):
        _add_folder(
            command, "--data", DATA_ENV, DEFAULT_DATA, "folder for logs and the budget counter"
        )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def _serve(args: argparse.Namespace) -> None:
    app = create_app(args.instance, SqliteStore(args.data / STORE_FILE), cache_dir=args.cache)
    uvicorn.run(app, host=args.host, port=args.port)


def _index(args: argparse.Namespace) -> None:
    settings = load_settings(args.instance)
    notes = load_knowledge_base(args.instance / settings.knowledge_base)
    choice = choose_context_mode(settings, format_knowledge_base(notes))
    print(f"{len(notes)} Notes. {choice}")
    if choice.mode == "stuff":
        print("No search index is needed.")
        return
    _, report = build_search_index(notes, args.cache)
    print(f"Search index: {report}.")


def _eval(args: argparse.Namespace) -> None:
    print("Asking the model. This can take a few minutes.", file=sys.stderr)
    print(asyncio.run(evaluate(args.instance, args.cache)))


def _export(args: argparse.Namespace) -> None:
    path = args.data / STORE_FILE
    if not path.exists():
        raise SettingsError(f"No store at {path}. Set --data to the folder the server uses.")
    print(format_messages(SqliteStore(path).saved_messages()))


def main() -> None:
    args = _parse_args()
    try:
        args.run(args)
    except SettingsError as error:
        sys.exit(f"lulu: {error}")
