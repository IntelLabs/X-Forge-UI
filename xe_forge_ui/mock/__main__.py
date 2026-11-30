"""Serve the UI against a mocked X-Forge: ``python -m xe_forge_ui.mock [--port 8766]``.

Everything lives under ``--home`` (default ``/tmp/xe-forge-ui-mock-$USER``): settings, runs,
cache and kernel repositories. Your own settings and runs are not touched. Start a model run,
a video run or a kernel run from the page and every stage plays out, a few seconds each.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m xe_forge_ui.mock", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path,
                    default=Path(f"/tmp/xe-forge-ui-mock-{os.environ.get('USER', 'user')}"))
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--step-seconds", type=float, default=2.0, help="pause between stages")
    ap.add_argument("--no-validate", action="store_true",
                    help="skip parsing each command line with X-Forge's own parser")
    args = ap.parse_args(argv)

    home = args.home.resolve()
    os.environ["X_FORGE_UI_HOME"] = str(home)  # before config reads it
    os.environ.pop("XE_FORGE_UI_HOME", None)

    from .. import cli, config
    from . import forge_python, make_root, real_root, settings_for

    real = real_root()
    validate_with = None if args.no_validate else forge_python(real)
    root = make_root(home / "x-forge", real, validate_with)
    if not config.config_path().exists():
        config.save(settings_for(root, home, args.step_seconds))
    from . import install_metrics

    lib = install_metrics(home)
    print(f"Metrics Library: {lib}" if lib else
          "Metrics Library: not installed (no build tools or no network); a run builds it if it can")
    print(f"Mocked X-Forge at {root}" + (f" (src from {real})" if real else " (stub src)"))
    print("Command lines are checked by X-Forge's own parser" if validate_with and real else
          "Command lines are not checked: no X-Forge interpreter found")
    cli.main(["--x-forge-root", str(root), "--host", args.host, "--port", str(args.port)])


if __name__ == "__main__":
    main()
