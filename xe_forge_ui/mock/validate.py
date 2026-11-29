"""Parse a command line exactly as X-Forge would, then stop: nothing is captured or optimized.

Run with X-Forge's own interpreter and its ``src`` on ``PYTHONPATH``:

    python validate.py run -o DIR --framework vllm --model M ...

X-Forge's ``frontend.cli.main`` calls ``_use_agent(a)`` once every flag is parsed and every
refusal (``--rows`` with vision, ``--prompt`` with text, ...) has been checked, in each of its
commands, before any work starts. Replacing that one function with one that raises stops it
there, so the mock is held to X-Forge's real parser and checks, not a copy of them. Kernel mode
(no command) parses with ``x_forge.cli._parse_args``.

Prints the parsed namespace as JSON on success. X-Forge's own usage error is passed through
unchanged (argparse exits 2 with its message on stderr).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


class _Parsed(Exception):
    pass


def _stop(a):
    raise _Parsed(a)


def parse(argv: list[str]) -> dict:
    from x_forge import load_env

    load_env()  # exits, as X-Forge does, when an XE_FORGE_* variable is still set
    from x_forge.frontend import cli as frontend

    if argv and argv[0] in frontend.COMMANDS:
        frontend._use_agent = _stop
        try:
            frontend.main(argv)
        except _Parsed as stopped:
            a = stopped.args[0]
        else:
            raise SystemExit(f"validate: x-forge {argv[0]} returned before its arguments were checked")
        command = argv[0]
    else:
        from x_forge import cli as kernel

        sys.argv = ["x-forge", *argv]
        _, a = kernel._parse_args()
        command = "kernel"
    out = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    out["command"] = command
    return out


if __name__ == "__main__":
    print(json.dumps(parse(sys.argv[1:]), default=str))
