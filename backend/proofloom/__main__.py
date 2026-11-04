"""Run the API server: ``python -m proofloom [--reload] [--host H] [--port P]``.

Always uses a SelectorEventLoop, because psycopg's async mode cannot run on the
ProactorEventLoop that Windows uses by default. With plain uvicorn, pass the
equivalent flag yourself: ``--loop proofloom.database.session:selector_loop_factory``.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m proofloom")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = parser.parse_args()

    uvicorn.run(
        "proofloom.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=["proofloom"] if args.reload else None,
        loop="proofloom.database.session:selector_loop_factory",
        proxy_headers=False,
        log_config=None,  # our JSON logging is configured by create_app()
    )


if __name__ == "__main__":
    main()
