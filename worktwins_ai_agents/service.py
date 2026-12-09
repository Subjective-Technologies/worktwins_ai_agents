"""The long-running service: every AI user of the company in one process.

The AI agent snapshot datasource does the work: it reads the local devagents
store, writes one WorkAtom per AI user, conversation and closed window
(CLIProxy, MiniLM fallback), and while idle runs the WorkFootPrint generator
(``worktwins_ai_agents.footprint``) and submits each AI user's footprint to
``/companies/{company}/ai-users/{user}/workfootprints`` with the signed-in
collaborator's token. This module builds its configuration, keeps the AI user
list fresh and restarts the stream when that list changes.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time

from . import directory
from .auth import Session, SignInRequired
from .settings import Settings

log = logging.getLogger("worktwins_ai_agents")
DATASOURCE_CLASS = "SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource"


def load_datasource_module(settings: Settings):
    if DATASOURCE_CLASS in sys.modules:
        return sys.modules[DATASOURCE_CLASS]
    path = settings.plugin_dir / f"{DATASOURCE_CLASS}.py"
    spec = importlib.util.spec_from_file_location(DATASOURCE_CLASS, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[DATASOURCE_CLASS] = module
    spec.loader.exec_module(module)
    return module


def connection(settings: Settings, users: list[dict], **overrides) -> dict:
    """The datasource's connection settings for this company server."""
    conn = {
        "source": "local_store",
        "devagents_home": settings.devagents_home,
        "company_id": settings.company_id,
        "ai_users": json.dumps(users),
        "agent_home_root": str(settings.company_dir),
        "window_minutes": settings.window_minutes,
        "footprint_enabled": True,
        "footprint_interval_minutes": settings.footprint_interval_minutes,
        "footprint_generator_module": "worktwins_ai_agents.footprint",
        "workfootprint_dir": str(settings.workfootprint_dir),
        "semantizer_url": settings.semantizer_url,
        "semantizer_auth": "firebase",
        "semantizer_target": "company_ai_user",
        "firebase_api_key": settings.firebase_api_key,
        "firebase_credentials_file": str(settings.credentials_file),
        "share_representative_text": False,
        "cliproxy_env_file": settings.cliproxy_env_file,
        "fallback_enabled": True,
        "include_transcript": False,
    }
    if settings.backfill_since:
        conn["backfill_since"] = settings.backfill_since
    conn.update(overrides)
    return conn


def make_datasource(settings: Settings, users: list[dict], stop_event=None, **overrides):
    module = load_datasource_module(settings)
    runtime = {"ds_connection_tmp_space": str(settings.company_dir / "tmp"), "connection_name": "worktwins_ai_agents"}
    if stop_event is not None:
        runtime["pipeline_stop_event"] = stop_event
    return getattr(module, DATASOURCE_CLASS)(connection=connection(settings, users, **overrides), config=runtime)


def prepare_environment(settings: Settings) -> None:
    settings.company_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(settings.state_root / "hf"))
    os.environ.setdefault("WORKFOOTPRINT_DIR", str(settings.workfootprint_dir))
    os.environ.setdefault("WORKTWINS_AI_AGENTS_PLUGIN", str(settings.plugin_dir))
    os.environ.setdefault("CLIPROXY_ENV_FILE", settings.cliproxy_env_file)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def current_users(settings: Settings, session: Session) -> tuple[list[dict], str]:
    try:
        token = session.id_token()
    except SignInRequired as exc:
        log.warning("%s", exc)
        token = None
    except Exception as exc:  # network: keep going with the saved list
        log.warning("sign-in refresh failed: %s", type(exc).__name__)
        token = None
    return directory.load(settings, token)


NOT_SIGNED_IN_POLL_SECONDS = 60


def run(settings: Settings, stop: threading.Event | None = None) -> None:
    """Run until stopped. Restarts the datasource stream when the AI user list changes."""
    prepare_environment(settings)
    stop = stop or threading.Event()
    session = Session(settings)
    while not stop.is_set():
        users, source = current_users(settings, session)
        if not users:
            # Not signed in yet (no list, no cache): look again every minute, so a
            # `worktwins-ai-agents login` takes effect without a restart.
            delay = NOT_SIGNED_IN_POLL_SECONDS if source == "none" else settings.directory_refresh_minutes * 60
            log.warning("no AI users (list source: %s); retrying in %d s", source, delay)
            stop.wait(delay)
            continue
        log.info("serving %d AI users of %s (list from %s)", len(users), settings.company_id, source)
        stream_stop = threading.Event()
        worker = threading.Thread(target=_stream, args=(settings, users, stream_stop), daemon=True)
        worker.start()
        while not stop.is_set() and worker.is_alive():
            if stop.wait(settings.directory_refresh_minutes * 60):
                break
            fresh, fresh_source = current_users(settings, session)
            if fresh_source == "user_service" and fresh != users:
                log.info("AI user list changed (%d -> %d); restarting", len(users), len(fresh))
                break
        stream_stop.set()
        worker.join(timeout=600)
        if not stop.is_set() and not worker.is_alive():
            stop.wait(5)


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
