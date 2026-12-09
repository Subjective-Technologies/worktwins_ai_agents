"""The long-running service: every AI user of the company in one process.

Two independent parts:

- Processing, always: the AI agent snapshot datasource reads the local DevAgents
  store from its first chat, writes one WorkAtom per AI user, conversation and
  closed window (CLIProxy, MiniLM fallback) and, while idle, builds and saves each
  AI user's WorkFootPrint (``semantizer_target`` "none"). No sign-in is needed.
- Posting, only during a live session: when DevAgents has handed over a member's
  verified token (``session/session.json``), the AI user list is refreshed from
  the user service and every unsent WorkFootPrint is submitted
  (:mod:`worktwins_ai_agents.submit`).

The AI user list (which ``[agent:<role>]`` is which ``ai_`` id) comes from the
user service and is cached, so processing goes on between sessions. Before the
first session there is no list yet; the datasource then starts with the first
list, from the first chat, so nothing is lost.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone

from . import __version__, directory, submit
from .session import LiveSession
from .settings import Settings
from .submit import Submitter

log = logging.getLogger("worktwins_ai_agents")
DATASOURCE_CLASS = "SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource"
TICK_SECONDS = 60


def load_datasource_module(settings: Settings):
    if DATASOURCE_CLASS in sys.modules:
        return sys.modules[DATASOURCE_CLASS]
    path = settings.plugin_dir / f"{DATASOURCE_CLASS}.py"
    spec = importlib.util.spec_from_file_location(DATASOURCE_CLASS, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[DATASOURCE_CLASS] = module
    spec.loader.exec_module(module)
    return module


def first_chat_time(settings: Settings) -> str:
    """ISO time of the oldest turn in the DevAgents store (read-only), or "" when there is none."""
    path = os.path.join(settings.devagents_home, "language_models.sqlite3")
    if not os.path.exists(path):
        return ""
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10) as db:
            row = db.execute("SELECT MIN(created) FROM turns").fetchone()
    except sqlite3.Error:
        return ""
    if not row or not row[0]:
        return ""
    return datetime.fromtimestamp(float(row[0]), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connection(settings: Settings, users: list[dict], **overrides) -> dict:
    """The datasource's connection settings for this company server."""
    conn = {
        "source": "local_store",
        "devagents_home": settings.devagents_home,
        "company_id": settings.company_id,
        "ai_users": json.dumps(users),
        "agent_home_root": str(settings.state_root),
        "window_minutes": settings.window_minutes,
        "footprint_enabled": True,
        "footprint_interval_minutes": settings.footprint_interval_minutes,
        "footprint_generator_module": "worktwins_ai_agents.footprint",
        "workfootprint_dir": str(settings.workfootprint_dir),
        "semantizer_target": "none",  # this service submits, only during a live session
        "share_representative_text": False,
        "cliproxy_env_file": settings.cliproxy_env_file,
        "fallback_enabled": True,
        "include_transcript": False,
    }
    # Every chat counts: start at the first one unless a limit is configured.
    since = settings.backfill_since or first_chat_time(settings)
    if since:
        conn["backfill_since"] = since
    conn.update(overrides)
    return conn


def make_datasource(settings: Settings, users: list[dict], stop_event=None, **overrides):
    module = load_datasource_module(settings)
    runtime = {"ds_connection_tmp_space": str(settings.state_root / "tmp"), "connection_name": "worktwins_ai_agents"}
    if stop_event is not None:
        runtime["pipeline_stop_event"] = stop_event
    return getattr(module, DATASOURCE_CLASS)(connection=connection(settings, users, **overrides), config=runtime)


def prepare_environment(settings: Settings) -> None:
    settings.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(settings.hf_home))
    os.environ.setdefault("WORKFOOTPRINT_DIR", str(settings.workfootprint_dir))
    os.environ.setdefault("WORKTWINS_AI_AGENTS_PLUGIN", str(settings.plugin_dir))
    os.environ.setdefault("CLIPROXY_ENV_FILE", settings.cliproxy_env_file)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


class Service:
    """One tick a minute: keep the AI user list, keep the stream running, post during a live session."""

    def __init__(self, settings: Settings, stop: threading.Event):
        self.settings = settings
        self.stop = stop
        self.session = LiveSession(settings)
        self.submitter = Submitter(settings)
        self.users, self.source = directory.load(settings, None)
        self.list_refreshed_at = 0.0
        self.worker: threading.Thread | None = None
        self.stream_stop: threading.Event | None = None
        self.was_live: bool | None = None
        self.started_at = time.time()
        self.last_results: list[dict] = []

    def tick(self) -> None:
        token = self.session.token_or_none()
        live = token is not None
        if live != self.was_live:
            log.info("live session: %s", "yes, posting WorkFootPrints" if live else
                     "no; processing only (posting resumes when a collaborator uses DevAgents)")
            self.was_live = live
        if token and time.time() - self.list_refreshed_at >= self.settings.directory_refresh_minutes * 60:
            fresh, source = directory.load(self.settings, token)
            if source == "user_service":
                self.list_refreshed_at = time.time()
                if fresh != self.users:
                    log.info("AI user list: %d -> %d", len(self.users), len(fresh))
                    self.users, self.source = fresh, source
                    self._stop_stream()
        if self.users and (self.worker is None or not self.worker.is_alive()):
            self._start_stream()
        if token and self.users:
            results = self.submitter.submit_pending(self.users, token, on_unauthorized=self.session.forget)
            if results:
                self.last_results = results
        write_status(self)

    def _start_stream(self) -> None:
        log.info("processing %d AI users of %s", len(self.users), self.settings.company_id)
        self.stream_stop = threading.Event()
        self.worker = threading.Thread(target=_stream, args=(self.settings, list(self.users), self.stream_stop),
                                       daemon=True)
        self.worker.start()

    def _stop_stream(self) -> None:
        if self.stream_stop is not None:
            self.stream_stop.set()
        if self.worker is not None:
            self.worker.join(timeout=600)
        self.worker = None

    def close(self) -> None:
        self._stop_stream()


STATUS_FILE = "status.json"
HEARTBEAT_SECONDS = 180


def status_snapshot(svc: "Service") -> dict:
    """What the infrastructure page shows: no token, no user id, no chat text."""
    settings = svc.settings
    pending = submitted = 0
    last_at = ""
    for user in svc.users:
        if submit.pending(settings, user["user_id"]):
            pending += 1
        done = submit.last_submitted(settings, user["user_id"])
        if done.get("status") == "submitted":
            submitted += 1
            last_at = max(last_at, str(done.get("submitted_at") or ""))
    live = svc.session.describe()
    failures = [r for r in svc.last_results if r.get("status") not in ("submitted", "stale", "no_body")]
    now = time.time()
    return {
        "service": "worktwins-ai-agents", "version": __version__, "pid": os.getpid(),
        "started_at": datetime.fromtimestamp(svc.started_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "heartbeat_at": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "heartbeat_epoch": now, "company_id": settings.company_id,
        "live_session": {"live": bool(live.get("live")), "expires_at": live.get("expires_at", "")},
        "ai_users": len(svc.users), "ai_user_list": svc.source,
        "processing": bool(svc.worker is not None and svc.worker.is_alive()),
        "pending": pending, "submitted": submitted, "last_submission_at": last_at,
        "last_error": ({"user_id": failures[-1].get("user_id"), "status": failures[-1].get("status"),
                        "error": failures[-1].get("error", "")} if failures else None),
    }


def write_status(svc: "Service") -> None:
    """<data>/status.json, mode 644: DevAgents (the folder's owner) serves it at /api/ai-agents/status."""
    path = svc.settings.state_root / STATUS_FILE
    try:
        tmp = path.with_name(f".{STATUS_FILE}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(status_snapshot(svc)), encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("status file not written: %s", exc)


def run(settings: Settings, stop: threading.Event | None = None) -> None:
    """Run until stopped."""
    prepare_environment(settings)
    stop = stop or threading.Event()
    svc = Service(settings, stop)
    if not svc.users:
        log.info("no AI user list yet; it is fetched during the first live session")
    try:
        while not stop.is_set():
            try:
                svc.tick()
            except Exception:  # keep the service alive; the next tick retries
                log.exception("tick failed")
            stop.wait(TICK_SECONDS)
    finally:
        svc.close()


def _stream(settings: Settings, users: list[dict], stream_stop: threading.Event) -> None:
    try:
        ds = make_datasource(settings, users, stop_event=stream_stop)
        for result in ds.stream({}):
            if stream_stop.is_set():
                return
            status = result.get("status")
            if status == "error":
                log.warning("snapshot error for %s: %s", result.get("agent_id") or "-", result.get("error"))
            else:
                log.info("atom %s for %s written by %s", (result.get("work_atom") or {}).get("work_atom_id") or "-",
                         result.get("agent_id") or "-", result.get("written_by") or "-")
    except Exception:
        log.exception("datasource stream stopped")
        time.sleep(30)
