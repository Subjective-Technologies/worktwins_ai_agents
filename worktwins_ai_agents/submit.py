"""Submit each AI user's newest unsent WorkFootPrint while a live session exists.

The datasource builds and saves footprints all the time (``semantizer_target``
"none"): ``<data>/<ai user>/work_foot_print/current.json`` points at the newest
snapshot, and ``last_submitted.json`` names the last one the semantizer took.
A snapshot is pending while those differ. Submitting builds the body with the
workfootprint package's own ``submission`` command (vectors and weights only,
``share_representative_text`` off), checks the semantizer's health, schema and
embedding space, and posts it to
``POST /companies/{company}/ai-users/{ai user}/workfootprints``.

Outcomes that retrying cannot change are recorded so the same snapshot is not
sent again: accepted (``submitted``), a newer snapshot already on the server
(``stale``) and a refused body (``rejected``). A 401 drops the session file; a
403 (not a collaborator, or the AI user is inactive) skips that session's token.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from .http import HttpError, request_json, write_private
from .settings import Settings

log = logging.getLogger("worktwins_ai_agents")
SCHEMA_VERSION = "workfootprint"


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def footprint_root(settings: Settings, user_id: str) -> Path:
    return settings.user_dir(user_id) / "work_foot_print"


def current_snapshot(settings: Settings, user_id: str) -> dict:
    root = footprint_root(settings, user_id)
    pointer = _read_json(root / "current.json")
    try:
        path = (root / pointer["path"]).resolve()
    except (KeyError, TypeError):
        return {}
    if root.resolve() not in path.parents:
        return {}
    data = _read_json(path)
    return {"snapshot_id": data.get("snapshot_id"), "generated_at": data.get("generated_at")} \
        if data.get("snapshot_id") else {}


def last_submitted(settings: Settings, user_id: str) -> dict:
    return _read_json(footprint_root(settings, user_id) / "last_submitted.json")


def pending(settings: Settings, user_id: str) -> dict:
    """The newest snapshot when it has not been sent yet, else {}."""
    current = current_snapshot(settings, user_id)
    if current and current["snapshot_id"] != last_submitted(settings, user_id).get("snapshot_id"):
        return current
    return {}


def _record(settings: Settings, user_id: str, snapshot: dict, status: str, extra: dict | None = None) -> None:
    write_private(footprint_root(settings, user_id) / "last_submitted.json", json.dumps({
        "snapshot_id": snapshot["snapshot_id"], "generated_at": snapshot.get("generated_at"),
        "status": status, "submitted_at": datetime.now(timezone.utc).isoformat(), **(extra or {})}))


def build_body(settings: Settings, user_id: str) -> dict:
    """The submission body for the current snapshot, made by the workfootprint package itself."""
    root = footprint_root(settings, user_id)
    env = dict(os.environ)
    env.update(WORK_FOOT_PRINT_PATH=str(root), HF_HOME=str(settings.hf_home), WORKFOOTPRINT_DIR=str(settings.workfootprint_dir))
    done = subprocess.run([sys.executable, "-m", "worktwins_ai_agents.footprint", "submission", "--exclude", ""],
                          cwd=str(settings.workfootprint_dir), env=env, capture_output=True, timeout=600)
    events = []
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    result = next((e for e in events if isinstance(e, dict) and e.get("event") == "done"), None)
    if not result:
        error = next((e for e in events if isinstance(e, dict) and e.get("event") == "error"), {})
        raise RuntimeError(error.get("code") or "submission_failed")
    path = Path(result.get("path") or "")
    try:
        if root.resolve() not in path.resolve().parents:
            raise RuntimeError("submission path outside the WorkFootPrint folder")
        return json.loads(path.read_text(encoding="utf-8"))
    finally:
        try:
            path.unlink()
        except OSError:
            pass


class Submitter:
    def __init__(self, settings: Settings, semantizer_url: str | None = None):
        self.settings = settings
        self.base = (semantizer_url or settings.semantizer_url).rstrip("/")
        self.refused_tokens: set[str] = set()

    def submit_pending(self, users: list[dict], token: str, on_unauthorized=None) -> list[dict]:
        """Try every AI user with a pending snapshot. Returns one summary per attempt."""
        if token in self.refused_tokens:
            return []
        due = [(u["user_id"], snap) for u in users if (snap := pending(self.settings, u["user_id"]))]
        if not due:
            return []
        try:
            health = request_json("GET", f"{self.base}/health", timeout=20)
        except (HttpError, OSError, ValueError) as exc:
            log.warning("semantizer unreachable: %s", exc)
            return []
        if not health.get("database") or health.get("schema_version") != SCHEMA_VERSION:
            log.warning("semantizer not ready (database=%s schema=%s)", health.get("database"), health.get("schema_version"))
            return []
        results = []
        for user_id, snapshot in due:
            result = self.submit_one(user_id, snapshot, token, health)
            results.append(result)
            log.info("footprint %s for %s: %s", snapshot["snapshot_id"], user_id, result["status"])
            if result["status"] == "unauthorized":
                if on_unauthorized:
                    on_unauthorized()
                break
            if result["status"] == "forbidden":
                self.refused_tokens.add(token)
                break
        return results

    def submit_one(self, user_id: str, snapshot: dict, token: str, health: dict) -> dict:
        summary = {"user_id": user_id, "snapshot_id": snapshot["snapshot_id"]}
        try:
            body = build_body(self.settings, user_id)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            code = str(exc)
            if code == "nothing_included":  # nothing matchable in this snapshot: nothing to send, ever
                _record(self.settings, user_id, snapshot, "nothing_to_submit")
            return {**summary, "status": "no_body" if code == "nothing_included" else "error", "error": code}
        if body.get("compatibility_id") not in (health.get("compatibility_ids") or []):
            return {**summary, "status": "error", "error": "incompatible_embedding_model"}
        company = urllib.parse.quote(self.settings.company_id, safe="")
        url = f"{self.base}/companies/{company}/ai-users/{urllib.parse.quote(user_id, safe='')}/workfootprints"
        try:
            reply = request_json("POST", url, body=body, token=token, timeout=120)
        except HttpError as exc:
            if exc.status == 401:
                return {**summary, "status": "unauthorized"}
            if exc.status == 403:
                return {**summary, "status": "forbidden"}
            if exc.status == 409:
                _record(self.settings, user_id, snapshot, "stale")
                return {**summary, "status": "stale"}
            if exc.status == 422:
                _record(self.settings, user_id, snapshot, "rejected", {"error": exc.body[:200]})
                return {**summary, "status": "rejected"}
            return {**summary, "status": "error", "error": f"http_{exc.status}"}
        except (OSError, ValueError) as exc:
            return {**summary, "status": "error", "error": type(exc).__name__}
        if not reply.get("accepted"):
            return {**summary, "status": "error", "error": reply.get("error_code") or "not_accepted"}
        counts = {k: reply.get(k, 0) for k in ("records_accepted", "records_retired", "affinity_rows_written",
                                               "humans_compared", "ai_peers_compared")}
        _record(self.settings, user_id, snapshot, "submitted", {**counts, "duplicate": bool(reply.get("duplicate"))})
        return {**summary, "status": "submitted", **counts}
