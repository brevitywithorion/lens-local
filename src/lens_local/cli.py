"""Command line interface for lens-local."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from lens_local import __version__
from lens_local.connectors import CONNECTORS, get_connector, list_connectors, oauth_config_for
from lens_local.embedder import create_embedder
from lens_local.index import LocalVectorIndex, ProfileMismatchError
from lens_local.models import MODEL_PROFILES
from lens_local.oauth import TokenStore, run_loopback_pkce_flow

DEFAULT_DB = Path(os.environ.get("LENS_LOCAL_DB", str(Path.home() / ".local" / "share" / "lens-local" / "index.db")))
PROFILES = tuple(MODEL_PROFILES.keys())


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing variables."""
    env_path = path or Path.cwd() / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value


def _print(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lens-local",
        description="100% local natural-language photo search. Your photos never leave your computer.",
    )
    parser.add_argument("--version", action="version", version=f"lens-local {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conn = sub.add_parser("connectors", help="List available photo source connectors.")
    p_conn.add_argument("--json", action="store_true")

    p_auth = sub.add_parser("auth", help="Authorize a cloud connector with OAuth 2.0 PKCE.")
    p_auth.add_argument("connector", choices=sorted(CONNECTORS))
    p_auth.add_argument("--status", action="store_true", help="Show whether a token is stored.")
    p_auth.add_argument("--revoke", action="store_true", help="Delete the locally stored token.")
    p_auth.add_argument("--token-store", default=None, help="Path to the local token file.")
    p_auth.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically.")
    p_auth.add_argument("--port", type=int, default=0, help="Loopback callback port (0 picks a free port).")
    p_auth.add_argument("--json", action="store_true")

    p_index = sub.add_parser("index", help="Index photos from a source into the local vector index.")
    p_index.add_argument("--source", required=True, choices=sorted(CONNECTORS))
    p_index.add_argument("--path", default=None, help="Folder path (local, apple-photos) or remote folder (dropbox path, Drive folder id).")
    p_index.add_argument("--takeout-path", default=None, help="Google Takeout folder for offline Google Photos import.")
    p_index.add_argument("--profile", choices=PROFILES, default="fast")
    p_index.add_argument("--db", default=str(DEFAULT_DB))
    p_index.add_argument("--cache-dir", default=None)
    p_index.add_argument("--token-store", default=None)
    p_index.add_argument("--rebuild", action="store_true", help="Clear the index and rebuild it.")
    p_index.add_argument("--json", action="store_true")

    p_search = sub.add_parser("search", help="Search indexed photos with a plain-English query.")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--source", default=None, choices=sorted(CONNECTORS))
    p_search.add_argument("--profile", default=None, choices=PROFILES, help="Defaults to the profile recorded in the index.")
    p_search.add_argument("--db", default=str(DEFAULT_DB))
    p_search.add_argument("--json", action="store_true")

    p_status = sub.add_parser("status", help="Show index location, profile, and photo counts.")
    p_status.add_argument("--db", default=str(DEFAULT_DB))
    p_status.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Open the local web gallery (read-only) in your browser.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Interface to bind (default 127.0.0.1).")
    p_serve.add_argument(
        "--port", type=int, default=None, help="Port to listen on (default 8080, or $PORT when set)."
    )
    p_serve.add_argument("--db", default=None, help="Index database (default: the local index, or ./demo.db with --demo).")
    p_serve.add_argument("--profile", default=None, choices=PROFILES, help="Must match the profile recorded in the index.")
    p_serve.add_argument("--demo", action="store_true", help="Serve the bundled read-only showcase demo.")
    p_serve.add_argument("--demo-dir", default=None, help="Folder with demo photos and manifest.json (default ./demo_photos).")
    p_serve.add_argument("--no-preload", action="store_true", help="Do not load the search model until the first search.")
    return parser


def cmd_connectors(args: argparse.Namespace) -> int:
    infos = list_connectors()
    if args.json:
        _print([i.to_dict() for i in infos], True)
        return 0
    print(f"{'CONNECTOR':<15} {'AUTH':<6} DESCRIPTION")
    for i in infos:
        print(f"{i.name:<15} {'yes' if i.requires_auth else 'no':<6} {i.description}")
    return 0


def cmd_auth(args: argparse.Namespace) -> int:
    info = CONNECTORS[args.connector]
    store = TokenStore(args.token_store)
    if not info.requires_auth:
        msg = {"connector": args.connector, "requires_auth": False, "message": "This connector reads local files and needs no authorization."}
        if args.json:
            _print(msg, True)
        else:
            print(msg["message"])
        return 0
    provider = info.auth_provider or args.connector
    if args.revoke:
        removed = store.delete(provider)
        msg = {"connector": provider, "revoked": removed, "token_store": str(store.path)}
        if args.json:
            _print(msg, True)
        else:
            print(f"Removed local token for {provider}." if removed else f"No stored token for {provider}.")
        return 0
    if args.status:
        token = store.get(provider)
        msg = {
            "connector": provider,
            "authorized": bool(token and token.get("access_token")),
            "has_refresh_token": bool(token and token.get("refresh_token")),
            "expires_at": token.get("expires_at") if token else None,
            "token_store": str(store.path),
        }
        if args.json:
            _print(msg, True)
        else:
            print(f"{provider}: {'authorized' if msg['authorized'] else 'not authorized'} (tokens: {store.path})")
        return 0
    config = oauth_config_for(provider)
    tokens = run_loopback_pkce_flow(config, store, port=args.port, open_browser=not args.no_browser)
    print(f"Authorized {provider}. Token saved locally to {store.path} with 0600 permissions.")
    return 0 if tokens else 1


def cmd_index(args: argparse.Namespace) -> int:
    token_store = TokenStore(args.token_store) if args.token_store else None
    connector = get_connector(
        args.source,
        path=args.path,
        takeout_path=args.takeout_path,
        cache_dir=args.cache_dir,
        token_store=token_store,
    )
    if args.source == "google-photos" and not args.takeout_path:
        connector.on_picker_url = lambda url: print(
            f"Open this Google Photos Picker link in your browser and select photos: {url}",
            file=sys.stderr,
        )
    items = list(connector.list_items())
    index = LocalVectorIndex(args.db)
    if args.rebuild:
        index.clear()
    recorded = index.get_recorded_profile()
    if recorded is not None and recorded != args.profile:
        raise ProfileMismatchError(
            f"Index at '{index.db_path}' was built with profile '{recorded}', "
            f"not '{args.profile}'. Pass --profile {recorded} or --rebuild."
        )
    embedder = create_embedder(args.profile)
    stats = index.index_items(items, embedder, rebuild=False)
    payload = {
        "source": args.source,
        "found": len(items),
        "indexed": stats.indexed_new,
        "skipped": stats.skipped_unchanged,
        "total_photos": stats.total_photos,
        "profile": stats.profile,
        "model_id": stats.model_id,
        "db_path": str(index.db_path),
    }
    if args.json:
        _print(payload, True)
    else:
        print(
            f"Indexed {payload['indexed']} new or changed, skipped {payload['skipped']} unchanged "
            f"({payload['total_photos']} total) from {args.source} using profile '{stats.profile}'."
        )
        print(f"Index: {index.db_path}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    db = Path(args.db).expanduser()
    if not db.is_file():
        print(f"Error: no index found at {db}. Run 'lens-local index' first.", file=sys.stderr)
        return 2
    index = LocalVectorIndex(db)
    recorded = index.get_recorded_profile()
    if recorded is None:
        print(f"Error: index at {db} is empty. Run 'lens-local index' first.", file=sys.stderr)
        return 2
    if args.profile is not None and args.profile != recorded:
        print(
            f"Error: profile mismatch. Index at {index.db_path} was built with profile '{recorded}', "
            f"but --profile {args.profile} was requested. Omit --profile, pass --profile {recorded}, "
            f"or rebuild the index with 'lens-local index --profile {args.profile} --rebuild'.",
            file=sys.stderr,
        )
        return 2
    profile = args.profile or recorded
    embedder = create_embedder(profile)
    results = index.search(args.query, embedder, top_k=args.top_k, source=args.source)
    if args.json:
        _print(
            {"query": args.query, "profile": profile, "results": [r.to_dict() for r in results]},
            True,
        )
        return 0
    if not results:
        print("No results.")
        return 0
    print(f"Top {len(results)} matches for \"{args.query}\" (profile: {profile}):")
    print(f"{'#':<3} {'SCORE':<8} {'SOURCE':<14} PATH")
    for rank, r in enumerate(results, start=1):
        print(f"{rank:<3} {r.score:<8.4f} {r.source:<14} {r.local_path}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    db = Path(args.db).expanduser()
    if not db.is_file():
        payload: dict[str, Any] = {"db_path": str(db), "exists": False, "total_photos": 0, "profile": None, "by_source": {}}
    else:
        payload = dict(LocalVectorIndex(db).status())
        payload["exists"] = True
    if args.json:
        _print(payload, True)
        return 0
    print(f"Index: {payload['db_path']} ({'found' if payload['exists'] else 'not created yet'})")
    print(f"Profile: {payload.get('profile') or 'none'}")
    if payload.get("model_id"):
        print(f"Model: {payload['model_id']}")
    print(f"Photos: {payload['total_photos']}")
    for source, count in (payload.get("by_source") or {}).items():
        print(f"  {source}: {count}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from lens_local.server import serve

    if args.port is not None:
        port = args.port
    else:
        raw_port = os.environ.get("PORT", "").strip()
        if raw_port:
            if not raw_port.isdigit():
                print("Error: PORT must be a number.", file=sys.stderr)
                return 2
            port = int(raw_port)
        else:
            port = 8080
    if not 0 <= port <= 65535:
        print("Error: port must be between 0 and 65535.", file=sys.stderr)
        return 2

    demo_dir = None
    if args.demo:
        demo_dir = Path(args.demo_dir).expanduser() if args.demo_dir else Path.cwd() / "demo_photos"
        db = Path(args.db).expanduser() if args.db else Path.cwd() / "demo.db"
    else:
        if args.demo_dir:
            print("Error: --demo-dir requires --demo.", file=sys.stderr)
            return 2
        db = Path(args.db).expanduser() if args.db else DEFAULT_DB
    if not db.is_file():
        hint = "Build it with 'python scripts/build_demo_index.py'." if args.demo else "Run 'lens-local index' first."
        print(f"Error: no index found at {db}. {hint}", file=sys.stderr)
        return 2
    serve(
        db,
        host=args.host,
        port=port,
        demo=args.demo,
        demo_dir=demo_dir,
        profile=args.profile,
        preload=False if args.no_preload else None,
    )
    return 0


COMMANDS = {
    "connectors": cmd_connectors,
    "auth": cmd_auth,
    "index": cmd_index,
    "search": cmd_search,
    "status": cmd_status,
    "serve": cmd_serve,
}


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except ProfileMismatchError as exc:
        print(f"Error: profile mismatch. {exc}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, FileNotFoundError, TimeoutError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
