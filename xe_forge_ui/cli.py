"""``xe-forge-ui`` / ``python -m xe_forge_ui``: serve the UI."""

from __future__ import annotations

import argparse
import secrets

from . import config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="xe-forge-ui", description=__doc__)
    ap.add_argument("--xe-forge-root", "--x-forge-root", dest="xe_forge_root",
                    help="X-Forge checkout (default: saved setting, $X_FORGE_ROOT, or the "
                    "current directory)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="Bind address. The UI launches jobs: keep it on localhost and use "
                         "ssh -L to reach it from another machine")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--save", action="store_true",
                    help="Persist --xe-forge-root into the settings file")
    args = ap.parse_args(argv)

    settings = config.load(args.xe_forge_root)
    from . import detect

    changed, _ = detect.autoconfigure(settings)
    if args.save or changed:
        config.save(settings)

    import uvicorn

    from .app import create_app

    print(f"X-Forge root: {settings.root}")
    print(f"Runs launched from the UI go to: {settings.runs_path}")
    token = secrets.token_urlsafe(24)  # new each start; never written to disk
    hosts = {"localhost", "127.0.0.1", args.host}
    app = create_app(settings, token=token, allowed_hosts=hosts, cookie=f"xf_ui_{args.port}")
    print(f"Open http://{args.host}:{args.port}/api/login?token={token}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
