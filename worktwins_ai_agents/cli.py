"""worktwins-ai-agents: sign in, inspect and run the company server's AI user WorkFootPrints."""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import signal
import sys
import threading

from . import directory, service
from .auth import Session, SignInRequired
from .settings import load


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def cmd_login(settings, args) -> int:
    session = Session(settings)
    if args.refresh_token_stdin:
        token = sys.stdin.readline().strip()
    else:
        code = args.code
        if not code:
            print("Open this link, sign in with any method, and copy the one-time code it shows:")
            print("  " + session.sign_in_url())
            code = getpass.getpass("One-time code: ")
        token = session.redeem_code(code)
    if not token:
        print("No token given.", file=sys.stderr)
        return 2
    who = session.sign_in(token)
    print(f"Signed in as {who['email'] or who['user_id']} for {settings.company_id}. "
          f"Stored at {settings.credentials_file} (mode 600).")
    return 0


def cmd_logout(settings, args) -> int:
    print("Signed out." if Session(settings).sign_out() else "Was not signed in.")
    return 0


def cmd_status(settings, args) -> int:
    session = Session(settings)
    users = []
    try:
        users = json.loads(settings.directory_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    per_user = []
    for user in users:
        home = settings.company_dir / user["user_id"]
        atoms = home / "atoms.jsonl"
        last = home / "work_foot_print" / "last_submitted.json"
        per_user.append({
            "user_id": user["user_id"], "display_name": user.get("display_name", ""),
            "atoms": sum(1 for _ in atoms.open(encoding="utf-8")) if atoms.exists() else 0,
            "last_submitted": json.loads(last.read_text(encoding="utf-8")) if last.exists() else None,
        })
    _print({"company_id": settings.company_id, "sign_in": session.describe(), "ai_users": len(users),
            "users": per_user if args.verbose else [u for u in per_user if u["atoms"] or u["last_submitted"]]})
    return 0


def cmd_users(settings, args) -> int:
    session = Session(settings)
    users, source = directory.load(settings, session.id_token())
    _print({"source": source, "count": len(users), "users": users})
    return 0 if source == "user_service" else 1


def _users_for(settings, session, wanted):
    users, _ = service.current_users(settings, session)
    if wanted:
        users = [u for u in users if u["user_id"] == wanted]
        if not users:
            raise SystemExit(f"{wanted} is not an active AI user of {settings.company_id}.")
    return users


def cmd_footprint(settings, args) -> int:
    service.prepare_environment(settings)
    session = Session(settings)
    users = _users_for(settings, session, args.user)
    overrides = {"semantizer_url": args.semantizer_url} if args.semantizer_url else {}
    if args.dev_auth:
        overrides["semantizer_auth"] = "dev"
    ds = service.make_datasource(settings, users, **overrides)
    request = {"action": "footprint"}
    if args.user:
        request["agent_id"] = args.user
    result = ds.run(request)
    _print(result.get("footprint"))
    return 0 if result.get("success") else 1


def cmd_replay(settings, args) -> int:
    service.prepare_environment(settings)
    session = Session(settings)
    users = _users_for(settings, session, args.user)
    ds = service.make_datasource(settings, users, footprint_enabled=False, include_transcript=args.transcript,
                                 agent_home_root=str(settings.company_dir / "replay"))
    result = ds.run({"agent_id": args.user, "replay_since": args.since, "replay_until": args.until or ""})
    transcript = result.pop("transcript", "")
    _print({k: result.get(k) for k in ("success", "status", "error", "agent_id", "written_by", "model",
                                       "message_count", "self_message_count", "window_start", "window_end")})
    _print(result.get("work_atom"))
    if args.transcript:
        print(transcript)
    return 0 if result.get("success") else 1


def cmd_run(settings, args) -> int:
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    service.run(settings, stop)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="worktwins-ai-agents", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    login = sub.add_parser("login", help="sign in once with a collaborator account of this company")
    login.add_argument("--code", help="the one-time code from the dashboard (else asked)")
    login.add_argument("--refresh-token-stdin", action="store_true",
                       help="read a Firebase refresh token from stdin instead of the dashboard flow")
    sub.add_parser("logout", help="forget the stored sign-in")
    status = sub.add_parser("status", help="sign-in and per AI user progress")
    status.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("users", help="refresh and print the company's AI users")
    footprint = sub.add_parser("footprint", help="build and submit WorkFootPrints now")
    footprint.add_argument("--user", help="one AI user id (default: all)")
    footprint.add_argument("--semantizer-url", help="for tests: a stand-in semantizer")
    footprint.add_argument("--dev-auth", action="store_true", help="for tests: dev tokens (stand-in only)")
    replay = sub.add_parser("replay", help="rebuild one closed window's WorkAtom (separate state)")
    replay.add_argument("user")
    replay.add_argument("since", help="ISO time of the window start")
    replay.add_argument("--until")
    replay.add_argument("--transcript", action="store_true", help="print the redacted transcript")
    sub.add_parser("run", help="the service (systemd runs this)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load()
    handlers = {"login": cmd_login, "logout": cmd_logout, "status": cmd_status, "users": cmd_users,
                "footprint": cmd_footprint, "replay": cmd_replay, "run": cmd_run}
    try:
        return handlers[args.command](settings, args)
    except SignInRequired as exc:
        print(str(exc), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
