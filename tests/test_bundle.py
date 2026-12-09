"""Server bundle: generator wrapper, fallback stories, sign-in storage, AI user list, service config."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path

import pytest

from worktwins_ai_agents import directory, footprint, service, session, submit
from worktwins_ai_agents.http import HttpError
from worktwins_ai_agents.settings import load

workfootprint = pytest.importorskip("workfootprint")
from workfootprint import _text as T  # noqa: E402
from workfootprint.generator import WorkFootPrintGenerator as G  # noqa: E402

COMPANY = "company_acme1"


@pytest.fixture
def settings(tmp_path):
    return load({"WORKTWINS_COMPANY_ID": COMPANY, "WORKTWINS_AI_AGENTS_STATE": str(tmp_path / "state"),
                 "CLIPROXY_ENV_FILE": str(tmp_path / "no-devagents.env"),
                 "SUBJECTIVE_DEVAGENTS_HOME": str(tmp_path / "no-chat"),
                 "WORKTWINS_USERS_GATEWAY_URL": "https://gw.test/users"})


class FakeEmbedder:
    """Deterministic bag-of-words vectors: similar texts get similar vectors."""

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    revision = "fake-rev"
    dimensions = 384

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * 384
            for token in T.content_tokens(text):
                vec[int(hashlib.sha1(T.stem(token).encode()).hexdigest(), 16) % 384] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def episode(i, minute, task, summary):
    ts = f"2026-12-07T10:{minute:02d}:00+00:00"
    atom = {"id": f"atom_{i}", "ts_prefix": f"2026_12_07_10_{minute:02d}_00", "ts_iso": ts, "work_relevance": "work",
            "rankable": True, "primary_task": task, "dense_summary": summary, "workflow_stage": "",
            "user_intent": "", "screenshot_path": None, "is_placeholder": False, "is_low_signal": False}
    return {"id": f"ep_{i}", "ts_prefix": atom["ts_prefix"], "ts_iso": ts, "status": "complete", "rankable": True,
            "summary": summary, "primary_workflow": task, "goal": task, "work_relevance": "work",
            "is_placeholder": False, "evidence_quality": {"coherent_window": True}, "atoms": [atom]}


EPISODES = [
    episode(1, 0, "Deploying WebSSH2 terminal", "Deployed the WebSSH2 terminal behind the nginx proxy."),
    episode(2, 5, "Debugging nginx proxy errors", "Fixed the nginx proxy timeout errors for the WebSSH2 terminal."),
    episode(3, 10, "Testing the terminal login", "Ran the terminal login tests against the company server."),
]


# ------------------------------------------------------------------ fallback


def test_fallback_proposals_come_from_the_evidence():
    model = footprint.FallbackStoryModel(T)
    assert model.propose("Deploying WebSSH2 terminal") == ("deployed", "WebSSH2 terminal")
    action, subject = model.propose("Fixed the nginx proxy timeout errors for the WebSSH2 terminal")
    assert (action, subject) == ("debugged", "nginx proxy timeout errors")
    assert model.propose("ok") is None
    answer = json.loads(model.complete("sys", "x\nINPUT_JSON:\n" + json.dumps(
        {"units": [{"ref": "u1", "text": "Deploying WebSSH2 terminal | Deployed the terminal."}]}), 100))
    story = answer["stories"][0]
    assert story["refs"] == ["u1"] and story["narrative_segments"][0] == {"ref": "u1", "quote": "Deploying WebSSH2 terminal"}
    assert story["capabilities"][0]["action"] == "deployed"


def test_fallback_stories_pass_the_generators_own_checks(tmp_path):
    gen = G(llm=footprint.FallbackStoryModel(T), embedder=FakeEmbedder(), output_dir=tmp_path, use_lock=False)
    result = gen.generate(EPISODES, {"as_of": "2026-12-07T12:00:00Z"})
    caps = {(c["action_kind"], c["semantic_subject"]) for c in result["capabilities"]}
    assert result["status"] != "empty" and caps, result["warnings"]
    assert ("deployed", "WebSSH2 terminal") in caps, caps
    body = G.build_submission(G.apply_exclusions(result, []), share_representative_text=False)
    assert body["capability_records"] and body["consent"]["share_representative_text"] is False


class _DeclaringModel:
    """Claims "deployed deployment infrastructure" for every story, as a model reading a role file would."""

    def complete(self, system, user, max_new_tokens):
        units = json.loads(user.split("INPUT_JSON:\n", 1)[1])["units"]
        refs = [u["ref"] for u in units]
        return json.dumps({"stories": [{
            "refs": refs, "narrative_segments": [{"ref": refs[0], "quote": "Own infrastructure"}],
            "capabilities": [{"action": "deployed", "subject": "deployment infrastructure", "evidence_refs": refs},
                             {"action": "deployed", "subject": "kubernetes clusters", "evidence_refs": refs}]}]})


ROLE_TEXT = "Own infrastructure, deployment, runtime topology, containers, CI/CD and operational verification."


def test_a_role_definition_counts_as_declared_work_but_chats_stay_strict(tmp_path):
    gen_class = footprint.declared_role_generator(G, T)
    role = dict(episode(1, 0, "", ROLE_TEXT), id="ep-definition-abc123-00")
    chat = episode(2, 0, "", ROLE_TEXT)
    as_of = {"as_of": "2026-12-07T12:00:00Z"}
    declared = gen_class(llm=_DeclaringModel(), embedder=FakeEmbedder(), output_dir=tmp_path / "a",
                         use_lock=False).generate([role], as_of)
    assert [(c["action_kind"], c["semantic_subject"]) for c in declared["capabilities"]] == [
        ("deployed", "deployment infrastructure")]   # the subject must still be in the role text
    observed = gen_class(llm=_DeclaringModel(), embedder=FakeEmbedder(), output_dir=tmp_path / "b",
                         use_lock=False).generate([chat], as_of)
    assert observed["capabilities"] == []             # a chat must show the deploy happened
    assert T.action_supported("deployed", ROLE_TEXT) is False   # the module's own checks are restored


class _DownClient:
    def __init__(self):
        self.calls = 0

    def complete(self, system, user, max_new_tokens):
        self.calls += 1
        raise RuntimeError("CLIProxy did not answer")


class _JsonClient:
    def complete(self, system, user, max_new_tokens):
        return footprint.FallbackStoryModel(T).complete(system, user, max_new_tokens)


def _run_generate(tmp_path, monkeypatch, client):
    from workfootprint import _runtime as R

    monkeypatch.setattr(footprint.CLIProxyStoryModel, "from_env", classmethod(lambda cls: cls(client)))
    monkeypatch.setattr(R, "MiniLMEmbedder", FakeEmbedder)
    monkeypatch.setitem(R.MANIFEST["embedding"], "revision", "fake-rev")
    job = tmp_path / "jobs" / "job_1"
    job.mkdir(parents=True)
    (job / "input.json").write_text(json.dumps({"episodes": EPISODES}))
    (job / "options.json").write_text(json.dumps({"as_of": "2026-12-07T12:00:00Z", "capture_timezone": "UTC"}))
    sent = []
    args = type("A", (), {"input": str(job / "input.json"), "options": str(job / "options.json"),
                          "job_id": "job_1", "output_dir": str(tmp_path)})
    code = footprint._generate(args, sent.append)
    return code, sent


def test_generate_uses_cliproxy_when_it_answers(tmp_path, monkeypatch):
    code, sent = _run_generate(tmp_path, monkeypatch, _JsonClient())
    result = next(e for e in sent if e.get("event") == "result")
    assert code == 0 and result["written_by"] == "cliproxy" and result["llm_failures"] == 0
    assert (tmp_path / "current.json").exists()


def test_generate_falls_back_when_cliproxy_is_down(tmp_path, monkeypatch):
    client = _DownClient()
    code, sent = _run_generate(tmp_path, monkeypatch, client)
    result = next(e for e in sent if e.get("event") == "result")
    assert code == 0 and result["written_by"] == "fallback" and client.calls >= 1
    current = G.load_current(tmp_path)
    assert current and current["capabilities"], "the fallback run saved a snapshot with capabilities"


def test_non_generate_commands_are_the_packages_own(monkeypatch):
    seen = []
    import workfootprint.__main__ as package_main
    monkeypatch.setattr(package_main, "main", lambda argv: seen.append(argv) or 0)
    assert footprint.main(["submission", "--exclude", ""]) == 0
    assert seen == [["submission", "--exclude", ""]]


# -------------------------------------------------------------- live session


def _token(claims):
    import base64
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"h.{payload}.s"


def write_session(settings, user="uid-1", lifetime=3600, token=None):
    settings.session_file.parent.mkdir(parents=True, exist_ok=True)
    token = token or _token({"sub": user, "email": "a@b.c"})
    settings.session_file.write_text(json.dumps({"user_id": user, "company_name": "Acme", "id_token": token,
                                                 "expires_at": time.time() + lifetime}))
    return token


def test_live_session_is_the_devagents_hand_off_while_valid(settings):
    live = session.LiveSession(settings)
    assert live.token_or_none() is None and live.describe() == {"live": False}
    with pytest.raises(session.NoLiveSession):
        live.id_token()
    token = write_session(settings)
    assert live.id_token() == token
    assert live.describe()["live"] is True and live.describe()["email"] == "a@b.c"
    write_session(settings, lifetime=60)              # under two minutes left: not used
    assert live.token_or_none() is None and settings.session_file.exists()
    write_session(settings, lifetime=-1)              # expired: removed
    assert live.token_or_none() is None and not settings.session_file.exists()
    write_session(settings, token=_token({"sub": "someone-else"}))   # subject must be the user id
    assert live.token_or_none() is None


# ------------------------------------------------------------------ AI users


def test_ai_user_list_pages_filters_and_falls_back_to_the_saved_copy(settings, monkeypatch):
    pages = {0: [{"user_id": f"ai_{i:04d}", "display_name": "", "role_file": "", "status": "active"}
                 for i in range(1000)],
             1000: [{"user_id": "ai_z", "display_name": "Z", "role_file": "agents/roles/z.md", "status": "active",
                     "system_prompt": "never kept"},
                    {"user_id": "ai_off", "status": "disabled"}]}

    def fake(method, url, *, token=None, **kw):
        assert token == "id-1" and url.startswith(f"https://gw.test/users/companies/{COMPANY}/ai-users")
        return {"results": pages[int(url.split("offset=")[1])]}

    monkeypatch.setattr(directory, "request_json", fake)
    users, source = directory.load(settings, "id-1")
    assert source == "user_service" and len(users) == 1001 and "ai_off" not in {u["user_id"] for u in users}
    assert users[-1] == {"user_id": "ai_z", "display_name": "Z", "role_file": "agents/roles/z.md"}
    assert settings.directory_file.stat().st_mode & 0o777 == 0o600

    def down(*a, **kw):
        raise HttpError(503)

    monkeypatch.setattr(directory, "request_json", down)
    assert directory.load(settings, "id-1") == (users, "cache")
    assert directory.load(settings, None) == (users, "cache")


# ------------------------------------------------------------------- service


def test_settings_follow_the_company_server_layout(tmp_path):
    devagents_env = tmp_path / "devagents.env"
    devagents_env.write_text("COORDINATION_COMPANY_ID=company_fromenv1\nSUBJECTIVE_CHAT_HOME=/home/x/.chat\n")
    state = tmp_path / "data"
    state.mkdir()
    (state / "config.env").write_text("# overrides\nWORKTWINS_FOOTPRINT_INTERVAL_MINUTES=15\nSEMANTIZER_URL='https://s.test'\n")
    s = load({"WORKTWINS_AI_AGENTS_STATE": str(state), "CLIPROXY_ENV_FILE": str(devagents_env)})
    assert s.company_id == "company_fromenv1" and s.devagents_home == "/home/x/.chat"
    assert s.footprint_interval_minutes == 15 and s.semantizer_url == "https://s.test"
    assert s.session_file == state / "session" / "session.json" and s.user_dir("ai_1") == state / "ai_1"
    assert s.hf_home == state / "hf"
    # The process environment wins over config.env.
    assert load({"WORKTWINS_AI_AGENTS_STATE": str(state), "CLIPROXY_ENV_FILE": str(devagents_env),
                 "WORKTWINS_FOOTPRINT_INTERVAL_MINUTES": "5"}).footprint_interval_minutes == 5
    assert str(load.__globals__["DEFAULT_STATE"]) == "/subjective/data/worktwins_ai_agents"


def test_settings_need_a_company(tmp_path):
    with pytest.raises(SystemExit):
        load({"WORKTWINS_COMPANY_ID": "acme", "CLIPROXY_ENV_FILE": str(tmp_path / "none"),
              "WORKTWINS_AI_AGENTS_STATE": str(tmp_path)})


def test_service_generates_only_and_starts_from_the_first_chat(settings, tmp_path):
    import sqlite3
    users = [{"user_id": "ai_1", "display_name": "Coder Agent", "role_file": "agents/roles/coder_agent.md"}]
    home = tmp_path / "chat"
    home.mkdir()
    with sqlite3.connect(home / "language_models.sqlite3") as db:
        db.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, created REAL)")
        db.executemany("INSERT INTO turns (created) VALUES (?)", [(1764596444.9,), (1765000000.0,)])
    s = settings.__class__(**{**settings.__dict__, "devagents_home": str(home)})
    conn = service.connection(s, users)
    assert conn["semantizer_target"] == "none" and conn["company_id"] == COMPANY
    assert conn["footprint_generator_module"] == "worktwins_ai_agents.footprint"
    assert conn["agent_home_root"] == str(s.state_root)
    assert conn["share_representative_text"] is False and conn["include_transcript"] is False
    assert "firebase_credentials_file" not in conn
    assert conn["backfill_since"] == "2025-12-01T13:40:44Z"         # the oldest turn
    assert json.loads(conn["ai_users"]) == users
    limited = s.__class__(**{**s.__dict__, "backfill_since": "2026-12-05T00:00:00Z"})
    assert service.connection(limited, users)["backfill_since"] == "2026-12-05T00:00:00Z"
    assert "backfill_since" not in service.connection(settings, users)   # no store: nothing to read


def put_snapshot(settings, user_id, snapshot_id):
    root = settings.user_dir(user_id) / "work_foot_print"
    (root / "snapshots").mkdir(parents=True, exist_ok=True)
    (root / "snapshots" / f"{snapshot_id}.json").write_text(json.dumps({"snapshot_id": snapshot_id,
                                                                         "generated_at": "2026-12-09T10:00:00Z"}))
    (root / "current.json").write_text(json.dumps({"path": f"snapshots/{snapshot_id}.json"}))


class FakeSemantizer:
    def __init__(self, status=None):
        self.status = status
        self.posts = []

    def __call__(self, method, url, *, body=None, token=None, timeout=30, **kw):
        if url.endswith("/health"):
            return {"database": True, "schema_version": "workfootprint", "compatibility_ids": ["minilm"]}
        self.posts.append((url, token, body))
        if self.status:
            raise HttpError(self.status, "nope")
        return {"accepted": True, "records_accepted": 3, "affinity_rows_written": 12, "humans_compared": 2,
                "ai_peers_compared": 1}


def test_pending_footprints_are_submitted_once_per_snapshot(settings, monkeypatch):
    users = [{"user_id": "ai_1"}, {"user_id": "ai_2"}]
    put_snapshot(settings, "ai_1", "snap_a")
    fake = FakeSemantizer()
    monkeypatch.setattr(submit, "request_json", fake)
    monkeypatch.setattr(submit, "build_body", lambda s, u: {"snapshot_id": "snap_a", "compatibility_id": "minilm"})
    sub = submit.Submitter(settings)
    results = sub.submit_pending(users, "tok")
    assert [r["status"] for r in results] == ["submitted"]               # ai_2 has nothing yet
    url, token, _ = fake.posts[0]
    assert url == f"https://semantizer.worktwins.com/companies/{COMPANY}/ai-users/ai_1/workfootprints"
    assert token == "tok"
    done = submit.last_submitted(settings, "ai_1")
    assert done["snapshot_id"] == "snap_a" and done["status"] == "submitted" and done["humans_compared"] == 2
    assert sub.submit_pending(users, "tok") == [] and len(fake.posts) == 1   # not sent again
    put_snapshot(settings, "ai_1", "snap_b")
    assert submit.pending(settings, "ai_1")["snapshot_id"] == "snap_b"


def test_refusals_are_handled_without_retry_loops(settings, monkeypatch):
    users = [{"user_id": "ai_1"}, {"user_id": "ai_2"}]
    put_snapshot(settings, "ai_1", "snap_a")
    put_snapshot(settings, "ai_2", "snap_c")
    monkeypatch.setattr(submit, "build_body", lambda s, u: {"compatibility_id": "minilm"})
    forbidden = FakeSemantizer(403)
    monkeypatch.setattr(submit, "request_json", forbidden)
    sub = submit.Submitter(settings)
    assert [r["status"] for r in sub.submit_pending(users, "tok-x")] == ["forbidden"]
    assert sub.submit_pending(users, "tok-x") == []                       # that token is not tried again
    assert submit.pending(settings, "ai_1")                               # the footprint keeps waiting
    gone = []
    monkeypatch.setattr(submit, "request_json", FakeSemantizer(401))
    assert [r["status"] for r in sub.submit_pending(users, "tok-y", on_unauthorized=lambda: gone.append(1))] \
        == ["unauthorized"]
    assert gone == [1]
    monkeypatch.setattr(submit, "request_json", FakeSemantizer(409))
    assert [r["status"] for r in sub.submit_pending(users, "tok-z")] == ["stale", "stale"]
    assert submit.pending(settings, "ai_1") == {} and submit.pending(settings, "ai_2") == {}


def test_service_processes_without_a_session_and_posts_with_one(settings, monkeypatch):
    users = [{"user_id": "ai_1", "display_name": "", "role_file": ""}]
    settings.state_root.mkdir(parents=True, exist_ok=True)
    settings.directory_file.write_text(json.dumps(users))                # list cached from an earlier session
    started, posted = [], []
    monkeypatch.setattr(service, "_stream", lambda s, u, stop: started.append(u) or stop.wait(5))
    monkeypatch.setattr(service.directory, "load",
                        lambda s, token: (users, "user_service" if token else "cache"))
    svc = service.Service(settings, threading.Event())
    monkeypatch.setattr(svc.submitter, "submit_pending", lambda u, token, on_unauthorized=None: posted.append(token))
    svc.tick()
    assert started == [users] and posted == []                            # processing, no posting
    token = write_session(settings)
    svc.tick()
    assert posted == [token] and len(started) == 1                        # same list: stream kept
    svc.close()


def test_status_file_shows_the_service_without_secrets(settings, monkeypatch):
    import stat
    users = [{"user_id": "ai_1"}, {"user_id": "ai_2"}]
    settings.state_root.mkdir(parents=True, exist_ok=True)
    settings.directory_file.write_text(json.dumps(users))
    put_snapshot(settings, "ai_1", "snap_a")
    put_snapshot(settings, "ai_2", "snap_b")
    submit._record(settings, "ai_2", {"snapshot_id": "snap_b"}, "submitted")
    monkeypatch.setattr(service, "_stream", lambda s, u, stop: stop.wait(5))
    monkeypatch.setattr(service.directory, "load", lambda s, token: (users, "cache"))
    svc = service.Service(settings, threading.Event())
    token = write_session(settings)
    monkeypatch.setattr(svc.submitter, "submit_pending",
                        lambda u, t, on_unauthorized=None: [{"user_id": "ai_1", "status": "forbidden"}])
    svc.tick()
    path = settings.state_root / "status.json"
    data = json.loads(path.read_text())
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert data["company_id"] == COMPANY and data["ai_users"] == 2 and data["processing"] is True
    assert data["pending"] == 1 and data["submitted"] == 1 and data["last_submission_at"]
    assert data["live_session"]["live"] is True and data["live_session"]["expires_at"]
    assert data["last_error"] == {"user_id": "ai_1", "status": "forbidden", "error": ""}
    assert time.time() - data["heartbeat_epoch"] < 5
    assert token not in path.read_text() and "uid-1" not in path.read_text() and "a@b.c" not in path.read_text()
    svc.close()


def test_service_without_any_list_waits_for_the_first_session(settings, monkeypatch):
    started = []
    monkeypatch.setattr(service, "_stream", lambda s, u, stop: started.append(u) or stop.wait(5))
    monkeypatch.setattr(service.directory, "load",
                        lambda s, token: ([{"user_id": "ai_1"}], "user_service") if token else ([], "none"))
    svc = service.Service(settings, threading.Event())
    svc.tick()
    assert started == []
    write_session(settings)
    svc.tick()
    assert started == [[{"user_id": "ai_1"}]]
    svc.close()


def test_run_stops(settings, monkeypatch):
    monkeypatch.setattr(service, "prepare_environment", lambda s: None)
    stop = threading.Event()
    thread = threading.Thread(target=service.run, args=(settings, stop))
    thread.start()
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_generator_commands_find_the_workfootprint_submodule_from_any_folder(tmp_path):
    # company_setup.sh and company_verify.sh run these from their own folder, with no PYTHONPATH.
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WORKFOOTPRINT_DIR")}
    env["WORKFOOTPRINT_DIR"] = str(Path(workfootprint.__file__).resolve().parent.parent)
    env["HF_HOME"] = str(tmp_path / "hf")
    env["HF_HUB_OFFLINE"] = "1"
    root = Path(__file__).resolve().parent.parent
    env["PYTHONPATH"] = str(root)  # this package only, as the editable install provides it
    proc = subprocess.run([sys.executable, "-m", "worktwins_ai_agents.footprint", "status"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert events and "embedding" in json.dumps(events)
