"""worktwins-ai-agents: inspect and run the company server's AI user WorkFootPrints.

No sign-in command: WorkFootPrints are built all the time and submitted while a
collaborator's DevAgents session is alive (DevAgents hands the verified token to
<data>/session/session.json).
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading

from . import directory, service, submit
from .session import LiveSession, NoLiveSession
from .settings import load


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _user_status(settings, user: dict) -> dict:
    atoms = settings.user_dir(user["user_id"]) / "atoms.jsonl"
    return {
        "user_id": user["user_id"], "display_name": user.get("display_name", ""),
        "atoms": sum(1 for _ in atoms.open(encoding="utf-8")) if atoms.exists() else 0,
        "current_snapshot": submit.current_snapshot(settings, user["user_id"]).get("snapshot_id"),
        "last_submitted": submit.last_submitted(settings, user["user_id"]) or None,
        "pending": bool(submit.pending(settings, user["user_id"])),
    }


def cmd_status(settings, args) -> int:
    users, source = directory.load(settings, None)
    per_user = [_user_status(settings, u) for u in users]
    _print({"company_id": settings.company_id, "data": str(settings.state_root),
            "live_session": LiveSession(settings).describe(), "ai_users": len(users), "ai_user_list": source,
            "pending": sum(1 for u in per_user if u["pending"]),
            "submitted": sum(1 for u in per_user if (u["last_submitted"] or {}).get("status") == "submitted"),
            "users": per_user if args.verbose else [u for u in per_user
                                                     if u["atoms"] or u["current_snapshot"] or u["last_submitted"]]})
    return 0


def cmd_users(settings, args) -> int:
    users, source = directory.load(settings, LiveSession(settings).token_or_none())
    _print({"source": source, "count": len(users), "users": users})
    return 0 if users else 1


def _users_for(settings, wanted):
    users, _ = directory.load(settings, LiveSession(settings).token_or_none())
    if not users:
        raise SystemExit("No AI user list yet: it is fetched during the first live session.")
    if wanted:
        users = [u for u in users if u["user_id"] == wanted]
        if not users:
            raise SystemExit(f"{wanted} is not an active AI user of {settings.company_id}.")
    return users


def cmd_footprint(settings, args) -> int:
    """Build the WorkFootPrints now (no interval wait), then submit them if a session is live."""
    service.prepare_environment(settings)
    users = _users_for(settings, args.user)
    ds = service.make_datasource(settings, users)
    request = {"action": "footprint"}
    if args.user:
        request["agent_id"] = args.user
    result = ds.run(request)
    _print(result.get("footprint"))
    if not args.no_submit:
        return cmd_submit(settings, args, users)
    return 0 if result.get("success") else 1


def cmd_submit(settings, args, users=None) -> int:
    """Submit every pending WorkFootPrint now. Needs a live session (or --dev-auth with a stand-in)."""
    users = users or _users_for(settings, getattr(args, "user", None))
    submitter = submit.Submitter(settings, getattr(args, "semantizer_url", None))
    if getattr(args, "dev_auth", False):
        results = []
        for user in users:  # stand-in semantizer only: one dev token per AI user
            results += submitter.submit_pending([user], f"token:{user['user_id']}")
    else:
        session = LiveSession(settings)
        results = submitter.submit_pending(users, session.id_token(), on_unauthorized=session.forget)
    _print(results or "nothing pending")
    return 0 if all(r["status"] in ("submitted", "stale", "no_body") for r in results) else 1


def cmd_replay(settings, args) -> int:
    service.prepare_environment(settings)
    users = _users_for(settings, args.user)
    ds = service.make_datasource(settings, users, footprint_enabled=False, include_transcript=args.transcript,
                                 agent_home_root=str(settings.state_root / "replay"))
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
    parser = argparse.ArgumentParser(prog="worktwins-ai-agents", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status", help="live session, AI users, atoms, pending and submitted WorkFootPrints")
    status.add_argument("-v", "--verbose", action="store_true", help="every AI user, also those with no work yet")
    sub.add_parser("users", help="the company's AI users (refreshed during a live session)")
    footprint = sub.add_parser("footprint", help="build WorkFootPrints now, then submit them if a session is live")
    footprint.add_argument("--user", help="one AI user id (default: all)")
    footprint.add_argument("--no-submit", action="store_true", help="build and save only")
    footprint.add_argument("--semantizer-url", help="for tests: a stand-in semantizer")
    footprint.add_argument("--dev-auth", action="store_true", help="for tests: dev tokens (stand-in only)")
    submit_cmd = sub.add_parser("submit", help="submit pending WorkFootPrints now (needs a live session)")
    submit_cmd.add_argument("--user", help="one AI user id (default: all)")
    submit_cmd.add_argument("--semantizer-url", help="for tests: a stand-in semantizer")
    submit_cmd.add_argument("--dev-auth", action="store_true", help="for tests: dev tokens (stand-in only)")
    replay = sub.add_parser("replay", help="rebuild one closed window's WorkAtom (separate state)")
    replay.add_argument("user")
    replay.add_argument("since", help="ISO time of the window start")
    replay.add_argument("--until")
    replay.add_argument("--transcript", action="store_true", help="print the redacted transcript")
    sub.add_parser("run", help="the service (systemd runs this)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load()
    handlers = {"status": cmd_status, "users": cmd_users, "footprint": cmd_footprint, "submit": cmd_submit,
                "replay": cmd_replay, "run": cmd_run}
    try:
        return handlers[args.command](settings, args)
    except NoLiveSession as exc:
        print(str(exc), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
