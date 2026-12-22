"""Command line: `lulu serve` runs the HTTP API for one Instance."""

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .settings import SettingsError
from .store import STORE_FILE, SqliteStore

INSTANCE_ENV = "LULU_INSTANCE"
DEFAULT_INSTANCE = "instance"
DATA_ENV = "LULU_DATA"
DEFAULT_DATA = "data"


def main() -> None:
    parser = argparse.ArgumentParser(prog="lulu")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the chat API")
    serve.add_argument(
        "--instance",
        type=Path,
        default=Path(os.environ.get(INSTANCE_ENV, DEFAULT_INSTANCE)),
        help=f"Instance folder (default: ${INSTANCE_ENV} or ./{DEFAULT_INSTANCE})",
    )
    serve.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get(DATA_ENV, DEFAULT_DATA)),
        help=f"folder for logs and the budget counter (default: ${DATA_ENV} or ./{DEFAULT_DATA})",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    try:
        app = create_app(args.instance, SqliteStore(args.data / STORE_FILE))
    except SettingsError as error:
        sys.exit(f"lulu cannot start: {error}")
    uvicorn.run(app, host=args.host, port=args.port)
